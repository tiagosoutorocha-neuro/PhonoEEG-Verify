"""Software validation using known event origins and simulated EEG. No human data."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .acquire import OUT, digest
from .decoding import cov, predict, project, spectral
from .events import check_marks, duplicates, locate
from .runtime import dump

SIM = OUT / "simulation"


def event_grid(fs, rng):
    n = 100
    width = fs // 10
    x = rng.standard_normal((n, 3, fs), dtype=np.float32)
    at = fs // 2
    rows = []
    for dt in [
        0,
        -1,
        1,
        *[
            sign * round(ms * fs / 1000)
            for sign in [-1, 1]
            for ms in (10, 50, 100, 250)
        ],
    ]:
        for count in [0] if not dt else [5, 10, 25, 50]:
            shifts = np.zeros(n, dtype=int)
            shifts[rng.choice(n, count, replace=False)] = dt
            measured = np.array(
                [
                    locate(src, src[:, at + d : at + d + width]) - at
                    for src, d in zip(x, shifts)
                ]
            )
            recovered = sum(
                np.array_equal(
                    src[:, at + d - m : at + d - m + width], src[:, at : at + width]
                )
                for src, d, m in zip(x, shifts, measured)
            )
            rows.append(
                (
                    "shift_samples",
                    dt,
                    count,
                    int(((measured != 0) & (shifts != 0)).sum()),
                    int(((measured != 0) & (shifts == 0)).sum()),
                    recovered,
                    float(abs(measured - shifts).mean()),
                )
            )
    for sd in (0, 5, 10, 25, 50):
        shifts = np.clip(
            np.rint(rng.normal(0, sd * fs / 1000, n)).astype(int), -fs // 4, fs // 4
        )
        measured = np.array(
            [
                locate(src, src[:, at + d : at + d + width]) - at
                for src, d in zip(x, shifts)
            ]
        )
        count = np.count_nonzero(shifts)
        rows.append(
            (
                "jitter_ms",
                sd,
                count,
                np.count_nonzero(measured),
                0,
                int((shifts == measured).sum()),
                float(abs(shifts - measured).mean()),
            )
        )
        rows.append(
            (
                "joint_shift_no_external_clock",
                sd,
                count,
                0,
                0,
                n - count,
                float(abs(shifts).mean()),
            )
        )
    for kind in ("missing", "extra", "stress_shift25_missing10"):
        for count in [10] if kind.startswith("stress") else [0, 1, 5, 10]:
            events = [list(range(5)) for _ in range(n)]
            bad = set(rng.choice(n, count, replace=False))
            for j in bad:
                if kind == "extra":
                    events[j].insert(2, 2)
                else:
                    events[j].pop(2)
            flagged = {j for j, e in enumerate(events) if not check_marks(e)}
            if kind.startswith("stress"):
                shifted = set(rng.choice(n, 25, replace=False))
                bad |= shifted
                for j in set(range(n)) - flagged:
                    d = fs // 10 if j in shifted else 0
                    if locate(x[j], x[j, :, at + d : at + d + width]) != at:
                        flagged.add(j)
            rows.append(
                (
                    kind,
                    count,
                    len(bad),
                    len(flagged & bad),
                    len(flagged - bad),
                    None,
                    None,
                )
            )
    for count in (0, 5, 10, 25):
        z = x[:, :, :width].copy()
        z[50 : 50 + count] = z[:count]
        found = {max(g) for g in duplicates(z)}
        rows.append(("duplicate", count, count, len(found), 0, None, None))
        z[50 : 50 + count] += rng.normal(0, 0.001, z[:count].shape)
        z = z.reshape(n, -1)
        z -= z.mean(1, keepdims=True)
        z /= np.linalg.norm(z, axis=1)[:, None]
        near = np.flatnonzero(np.tril(z @ z.T, -1).max(1) > 0.999)
        bad = set(range(50, 50 + count))
        rows.append(
            (
                "near_duplicate",
                count,
                count,
                len(set(near) & bad),
                len(set(near) - bad),
                None,
                None,
            )
        )
    return rows


def classify(C, y, folds, testC=None):
    lc = spectral(C)
    scores = []
    for tr, te in folds:
        if min(len(tr), len(te)) == 0 or len(np.unique(y[tr])) < 2:
            continue
        a, b = project(C, lc, tr, te, testC)
        pred, _, _ = predict(a, b, y[tr])
        scores.extend(zip(y[te], pred))
    if not scores:
        return np.nan
    u, v = np.asarray(scores).T
    return (
        np.mean([(u[u == c] == v[u == c]).mean() for c in (0, 1)])
        if len(set(u)) == 2
        else np.nan
    )


def signal_grid(fs, seed, save=False):
    """5 blocks x 2 vowels x 4 tones x 2 classes, 400 ms. Evaluate 32 channels."""
    rng = np.random.default_rng([seed, fs, 2])
    b, v, t, y = np.indices((5, 2, 4, 2)).reshape(4, -1)
    n = len(b)
    c = 62 if fs == 500 else 32
    length = int(0.4 * fs)

    def ar(shape):
        return lfilter([1], [1, -0.65], rng.standard_normal(shape), axis=-1)

    noise = ar((n, c, length))
    mixing = np.eye(c) + 0.12 * rng.standard_normal((c, c)) / np.sqrt(c)
    noise = (mixing @ noise)[:, :32]
    noise -= noise.mean(1, keepdims=True)
    maps = rng.standard_normal((10, 32))
    maps -= maps.mean(1, keepdims=True)
    maps /= maps.std(1, keepdims=True)
    wave = ar((n, 1, length))

    def comp(key, db):
        a = maps[key, :, None] * wave
        return a * (10 ** (db / 20) * noise.std() / a.std())

    folds = [
        (np.where((b != k) & (v != i))[0], np.where((b == k) & (v == i))[0])
        for k in range(5)
        for i in (0, 1)
    ]
    mixed = [(np.where(b != k)[0], np.where(b == k)[0]) for k in range(5)]
    rnd = np.array_split(rng.permutation(n), 5)
    random = [(np.setdiff1d(np.arange(n), te), te) for te in rnd]
    order = rng.permutation(n)
    if save:
        pd.DataFrame(dict(block=b, vowel=v, tone=t, label=y, position=order)).to_csv(
            SIM / f"truth_{fs}_{seed}.csv", index=False
        )
        np.savez(SIM / f"parameters_{fs}_{seed}.npz", mixing=mixing, maps=maps)
    out = []

    def test(name, X, labels=y, parts=folds, mode="cross"):
        out.append((name, mode, len(X), len(parts), classify(cov(X), labels, parts)))

    test("null", noise)
    test("shared_-20", noise + comp(y, -20))
    test("shared_-10", noise + comp(y, -10))
    test("shared_0", noise + comp(y, 0))
    test("shared_10", noise + comp(y, 10))
    test("vowel_specific", noise + comp(y, 0) * (v == 0)[:, None, None])
    test("tone_specific", noise + comp(y ^ (t % 2), 0))
    cue = ar(noise.shape)
    cue -= cue.mean(1, keepdims=True)
    cue += comp(y, 0)
    out.append(
        (
            "cue_only",
            "listen_to_null",
            n,
            len(folds),
            classify(cov(cue), y, folds, cov(noise)),
        )
    )
    test("cue_only", cue, mode="listen")
    # Imbalanced block diagnostic deliberately breaks pair balance.
    bias = np.where(t == 0, y, b % 2)
    block = comp(2 + b, -3)
    test("block_only", noise + block, bias, random, "random")
    test("block_only", noise + block, bias, mixed, "block")
    pos_label = (order >= 40).astype(int)
    test("order_only", noise + comp(pos_label, -3), pos_label, mixed, "pre_cue")
    test(
        "block_cue_no_BF_source", noise + block + comp(bias, -10), bias, mixed, "block"
    )
    # Paired CV under three missingness mechanisms. Same signal across fractions.
    C = cov(noise + comp(y, -10))
    for kind, key in [
        ("uniform", rng.random(n)),
        ("class", rng.random(n) + y),
        ("block", rng.random(n) + b),
    ]:
        for frac in (0, 10, 25, 50):
            good = np.ones(n, bool)
            good[np.argsort(key)[: int(n * frac / 100)]] = False
            keep = np.repeat(good.reshape(-1, 2).all(1), 2)
            part = [
                (tr[keep[tr]], te[keep[te]])
                for tr, te in folds
                if keep[tr].any() and keep[te].any()
            ]
            if any(len(set(b[keep & (v == i)])) < 2 for i in (0, 1)):
                part = []
            out.append(
                (
                    f"loss_{kind}_{frac}",
                    "cross_-10dB",
                    int(keep.sum()),
                    len(part),
                    classify(C, y, part) if part else np.nan,
                )
            )
    return out


def sim_task(task):
    fs, first, num = task
    SIM.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(
        (
            "".join(
                digest(p)
                for p in sorted(SIM_SOURCE.glob("*.py"))
                if p.name in ["simulation.py", "events.py", "decoding.py"]
            )
            + str(task)
            + np.__version__
        ).encode()
    ).hexdigest()
    p = SIM / f"{fs}_{first}_{num}"
    ok = p.with_suffix(".json")
    files = [p.with_suffix(s) for s in (".events.csv", ".signals.csv")]
    if (
        ok.exists()
        and all(
            (SIM / f"{prefix}_{fs}_{i}.{ext}").exists()
            for prefix, ext in [("truth", "csv"), ("parameters", "npz")]
            for i in range(first, first + num)
        )
        and all(f.exists() for f in files)
        and json.loads(ok.read_text()) == [key, *map(digest, files)]
    ):
        return
    events = []
    signals = []
    for seed in range(first, first + num):
        events.extend(
            (fs, seed, *row)
            for row in event_grid(fs, np.random.default_rng([seed, fs, 1]))
        )
        signals.extend((fs, seed, *row) for row in signal_grid(fs, seed, True))
    for f, data, cols in zip(
        files,
        [events, signals],
        [
            "fs seed family level affected tp fp recovered mae_samples",
            "fs seed scenario regime n trials_folds BA",
        ],
    ):
        tmp = f.with_suffix(".tmp")
        pd.DataFrame(data, columns=cols.split()).to_csv(tmp, index=False)
        os.replace(tmp, f)
    dump(ok, [key, *map(digest, files)])


SIM_SOURCE = Path(__file__).parent


def simulation(jobs, n=100):
    from .runtime import batch

    tasks = [
        (fs, 31031 + i, min(5, n - i)) for fs in (500, 1000) for i in range(0, n, 5)
    ]
    batch(sim_task, tasks, jobs, "simulation")
    aggregate(tasks)


def aggregate(tasks):
    def table(what):
        return pd.concat(
            [
                pd.read_csv(
                    SIM / f"{fs}_{i}_{m}.{what}.csv",
                    keep_default_na=False,
                    na_values=[""],
                )
                for fs, i, m in tasks
            ],
            ignore_index=True,
        )

    d = table("signals")
    if (
        len(d) != sum(k[2] for k in tasks) * 25
        or d.duplicated(["fs", "seed", "scenario", "regime"]).any()
        or "null" not in d.scenario.values
    ):
        raise ValueError("Incomplete simulations")
    d.groupby(["fs", "scenario", "regime"]).BA.agg(
        [
            "size",
            "count",
            "mean",
            "std",
            lambda x: x.quantile(0.025),
            lambda x: x.quantile(0.975),
        ]
    ).rename(columns={"<lambda_0>": "q025", "<lambda_1>": "q975"}).to_csv(
        OUT / "sim_signals.csv"
    )
    e = table("events")
    g = (
        e.groupby(["fs", "family", "level", "affected"])
        .agg(
            runs=("seed", "size"),
            tp=("tp", "sum"),
            fp=("fp", "sum"),
            mae=("mae_samples", "mean"),
            recovery=("recovered", "mean"),
        )
        .reset_index()
    )
    g["sensitivity"] = g.tp / (g.runs * g.affected).replace(0, np.nan)
    g["specificity"] = 1 - g.fp / (g.runs * (100 - g.affected)).replace(0, np.nan)
    g.to_csv(OUT / "sim_events.csv", index=False)
