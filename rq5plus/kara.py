"""Kara One member inventory, independent interval checks and leakage probe."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from rq5.archives import kara_signal
from rq5.events import digest
from rq5.fetch import sha
from rq5.followup import audit_intervals
from rq5.controls import write
from phono_verify import intervals
from .fetch import SIZES
from .impact import features, model

PREVIOUS = ("MM05", "MM08", "MM11", "MM12", "MM15", "MM21")
KEYS = ("clearing_inds", "thinking_inds", "speaking_inds")


def read_manifest(folder):
    meta = json.loads((folder / "source.json").read_text())
    if meta["subject"] != folder.name or meta["bytes"] != SIZES[folder.name]:
        raise ValueError(folder)
    for m in meta["members"]:
        if m["local"] is None:
            continue
        p = folder / m["local"]
        if (
            p.resolve().parent != folder.resolve()
            or not p.is_file()
            or p.stat().st_size != m["size"]
            or sha(p) != m["sha256"]
        ):
            raise ValueError("Member hash mismatch " + str(p))
    return meta


def choose_signal(folder, meta):
    items = [m for m in meta["members"] if m["local"]]

    def members(suffix):
        return [m for m in items if m["name"].lower().endswith(suffix)]

    headers = []
    for m in members(".set"):
        h = loadmat(folder / m["local"], simplify_cells=True)["EEG"]
        headers.append((m, int(h["nbchan"]), int(h["srate"]), int(h["pnts"])))
    s = folder.name
    for item in (members(".fdt") if s != "MM21" else []) + members(".cnt"):
        p = folder / item["local"]
        with p.open("rb") as f:
            b = f.read(3400000)
        if p.suffix == ".fdt":
            compatible = [
                v for v in headers if v[1] * v[3] * 4 == item["size"] and v[2] == 1000
            ]
            same = [
                v
                for v in compatible
                if Path(v[0]["name"]).with_suffix(".fdt") == Path(item["name"])
            ]
            if compatible:
                header, nc, fs, ns = (same or compatible)[0]
                layout = "SET same path" if same else "SET compatible"
            else:
                x, fs = kara_signal(item["name"], item["size"], b)
                nc = len(x)
                ns = item["size"] // (nc * 4)
                layout = "stride only"
            off = 0
            dtype = "<f4"
        else:
            x, fs = kara_signal(item["name"], item["size"], b)
            nc = len(x)
            dtype = x.dtype
            off = 900 + 75 * nc
            ns = int.from_bytes(b[864:868], "little")
            layout = "CNT header"
        data = np.memmap(p, dtype=dtype, offset=off, mode="r", shape=(ns, nc))
        return item, layout, data, fs
    raise ValueError("No continuous EEG " + s)


def flat_ranges(v):
    a = np.array(list(v), dtype=float).reshape(-1, 2)
    if not np.isfinite(a).all() or not np.array_equal(a, np.floor(a)):
        raise ValueError("Invalid index")
    return a.astype("int64")


def inspect(folder):
    s = folder.name
    meta = read_manifest(folder)
    item, layout, x, fs = choose_signal(folder, meta)
    prefix = x[: 8 * fs].T.copy()
    if prefix.shape[1] != 8 * fs or not np.isfinite(prefix).all():
        raise ValueError("Prefix")
    files = [m for m in meta["members"] if m["name"].lower().endswith("epoch_inds.mat")]
    if not files or len(set(m["sha256"] for m in files)) != 1:
        raise ValueError("Missing or conflicting index sets " + s)
    d = loadmat(folder / files[0]["local"], simplify_cells=True)
    rows = []
    for key in KEYS:
        seen = {}
        for r in audit_intervals(flat_ranges(d[key])):
            start = int(r["left"]) - 1
            stop = int(r["right"])
            row = dict(participant=s, index=key, start=start, stop=stop, **r)
            if 0 <= start < stop <= len(x):
                y = x[start:stop]
                h = digest(y.tobytes())
                row.update(
                    signal_sha256=h,
                    previous_same_signal=seen.get(h),
                    constant=int(y.max() == y.min()),
                    finite=int(np.isfinite(y).all()),
                )
                seen.setdefault(h, r["position"])
            rows.append(row)
    df = intervals(rows, len(x))
    # Compare intervals against all other lists in the same recording.
    longest = []
    for a in df.itertuples():
        mask = (df["index"] != a.index) & df.in_bounds
        lengths = np.minimum(df.stop[mask], a.stop) - np.maximum(
            df.start[mask], a.start
        )
        longest.append(
            max(0, int(lengths.max())) if len(lengths) and a.in_bounds else 0
        )
    df["max_cross_list_samples"] = longest
    fdt = [m for m in meta["members"] if m["name"].lower().endswith(".fdt")]
    summary = dict(
        participant=s,
        cohort="repeat" if s in PREVIOUS else "extension",
        archive_bytes=meta["bytes"],
        archive_sha256=meta["sha256"],
        signal=item["local"],
        signal_sha256=item["sha256"],
        indices_sha256=files[0]["sha256"],
        format=Path(item["local"]).suffix,
        layout=layout,
        fs=fs,
        channels=x.shape[1],
        samples=len(x),
        fdt_count=len(fdt),
        fdt_digests=len(set(m["sha256"] for m in fdt)),
        rows=len(df),
        invalid=(~df.in_bounds).sum(),
        reversed=df.backwards.sum(),
        repeated=df.previous_identical.count(),
        identical_content=df.previous_same_signal.count(),
        nonfinite=(df.finite == 0).sum(),
        constant=df.constant.sum(),
        cross_list=(df.max_cross_list_samples > 0).sum(),
    )
    print("Audited", s, layout, len(df), flush=True)
    return summary, df, x, fs, prefix, meta


def exposure_probe(df, x, fs, repeat=0):
    """Same test observations, training class counts and folds on both sides."""
    from sklearn.model_selection import GroupKFold

    d = (
        df[
            (df["index"] == "speaking_inds")
            & df.in_bounds
            & (df.length >= fs // 2)
            & df.finite.eq(1)
        ]
        .copy()
        .reset_index(drop=True)
    )
    if not d.previous_identical.notna().any():
        return [], []
    y = (d.position.to_numpy() - 1) % 2
    trial = (d.position.to_numpy() - 1) // 2
    starts = d.start.to_numpy()
    stops = starts + fs // 2
    X = features(np.stack([x[i : i + fs // 2].T for i in starts]).astype(float), fs)
    rows = []
    ledger = []
    for k, (train, test) in enumerate(
        GroupKFold(n_splits=5, shuffle=True, random_state=6387 + repeat).split(
            X, y, groups=trial
        )
    ):
        overlap = (starts[train, None] < stops[test]) & (
            stops[train, None] > starts[test]
        )
        exposed = train[overlap.any(axis=1)]
        keep = train[~overlap.any(axis=1)]
        # Use equal counts by replacing, within class, the overlapping windows
        # with clean windows in the purged condition. Test labels are never fit.
        rng = np.random.default_rng(4088 + k + 5 * repeat)
        counts = np.bincount(y[exposed], minlength=2)
        if np.any(counts > np.bincount(y[keep], minlength=2)):
            raise ValueError("Insufficient clean rows for matching")
        remove = np.hstack(
            [
                rng.choice(keep[y[keep] == c], n, replace=False)
                for c, n in enumerate(counts)
            ]
        )
        naive = np.setdiff1d(train, remove)
        if not np.array_equal(np.bincount(y[keep]), np.bincount(y[naive])):
            raise ValueError("Training set mismatch")
        for i in range(len(y)):
            ledger.append(
                dict(
                    participant=d.participant.iloc[0],
                    fold=k + 1,
                    position=d.position[i],
                    start=starts[i],
                    stop=stops[i],
                    test=i in test,
                    train_unpurged=i in naive,
                    train_purged=i in keep,
                )
            )
        for knn in [True, False]:
            a = model(X, y, naive, test, knn)
            b = model(X, y, keep, test, knn)
            for i, j in enumerate(test):
                rows.append(
                    dict(
                        participant=d.participant[j],
                        model="1-NN" if knn else "Logistic",
                        fold=k + 1,
                        position=d.position[j],
                        slot=int(y[j]),
                        n_train=len(keep),
                        exposed=bool(overlap[:, i].any()),
                        unpurged=int(a[i]),
                        purged=int(b[i]),
                    )
                )
    return rows, ledger


def probe_summary(data):
    from sklearn.metrics import balanced_accuracy_score as ba

    rows = []
    for (s, m), g in data.groupby(["participant", "model"]):
        before = 100 * ba(g.slot, g.unpurged)
        after = 100 * ba(g.slot, g.purged)
        rows.append(
            dict(
                participant=s,
                model=m,
                tested=len(g),
                exposed=g.exposed.sum(),
                unpurged=before,
                purged=after,
                delta=before - after,
            )
        )
    return pd.DataFrame(rows)


def native(base, out, ids=None):
    subjects = []
    tables = []
    signals = []
    pred = []
    ledger = []
    members = []
    for s in sorted(ids or SIZES):
        report, df, x, fs, prefix, meta = inspect(base / s)
        subjects.append(report)
        tables.append(df)
        signals.append(("Kara One", s, prefix, fs))
        r, l = exposure_probe(df, x, fs)
        pred.extend(r)
        ledger.extend(l)
        for i, m in enumerate(meta["members"]):
            if Path(m["name"]).suffix.lower() in {".fdt", ".set", ".cnt"} or m[
                "name"
            ].endswith("epoch_inds.mat"):
                members.append(
                    dict(
                        participant=s,
                        ordinal=i,
                        basename=Path(m["name"]).name,
                        bytes=m["size"],
                        sha256=m["sha256"],
                        selected=m["local"] == report["signal"],
                    )
                )
    intervals_table = pd.concat(tables, ignore_index=True)
    summary = (
        intervals_table.groupby(["participant", "index"])
        .agg(
            n=("start", "size"),
            valid=("in_bounds", "sum"),
            backwards=("backwards", "sum"),
            duplicates=("previous_identical", "count"),
            repeated_signal=("previous_same_signal", "count"),
            overlap_rows=("previous_overlaps", lambda x: (x > 0).sum()),
            max_overlap=("previous_overlaps", "max"),
            max_duration_samples=("length", "max"),
            max_other_list=("max_cross_list_samples", "max"),
        )
        .reset_index()
    )
    for k, frame in [
        ("subjects", subjects),
        ("indices", intervals_table),
        ("lists", summary),
        ("members", members),
    ]:
        write(frame, out / ("kara_" + k + ".csv"))
    if pred:
        write(pred, out / "probe_predictions.csv")
        write(ledger, out / "probe_splits.csv")
        write(probe_summary(pd.DataFrame(pred)), out / "probe_summary.csv")
    return signals


def repeat_stats(repetitions):
    rows = []
    for name, g in repetitions.groupby("model"):
        rows.append(
            dict(
                model=name,
                divisions=len(g),
                exposed_median=g.exposed.median(),
                unpurged_median=g.unpurged.median(),
                purged_median=g.purged.median(),
                median_delta=g.delta.median(),
                min_delta=g.delta.min(),
                max_delta=g.delta.max(),
                positive=int((g.delta > 1e-10).sum()),
            )
        )
    return pd.DataFrame(rows)


def split_sensitivity(folder, out):
    """Post hoc stability over split choices for the same single recording."""
    summary, df, x, fs, _, meta = inspect(folder)
    if summary["participant"] != "MM20":
        raise ValueError("MM20 only")
    n = 50
    rows = []
    for j in range(n):
        pred, _ = exposure_probe(df, x, fs, repeat=j)
        rows.extend(dict(repeat=j, split_seed=6387 + j, **r) for r in pred)
    dfpred = pd.DataFrame(rows)
    repeats = pd.concat(
        [probe_summary(g).assign(repeat=i) for i, g in dfpred.groupby("repeat")],
        ignore_index=True,
    )
    write(dfpred, out / "probe_repeat_predictions.csv")
    write(repeats, out / "probe_repetitions.csv")
    write(repeat_stats(repeats), out / "probe_stability.csv")
    # Plausibility check of the ordinal mapping, with no claim of verified pairing.
    (m,) = [k for k in meta["members"] if k["name"].endswith("/MM20_p.txt")]
    labels = (folder / m["local"]).read_text().splitlines()
    if len(labels) != 132:
        raise ValueError("Unexpected row count")
    pairs = []
    for i in range(41, 81):
        pairs.append(
            dict(
                first_pair=i + 1,
                repeated_pair=i + 41,
                identical_prompt=labels[i].strip() == labels[i + 40].strip(),
                prompt_file_sha256=m["sha256"],
            )
        )
    write(pairs, out / "probe_prompt_check.csv")


def order_diagnostics(df):
    """Post hoc check of the provisional four-interval order, no reindexing."""
    slots = []
    for s, g in df.groupby("participant"):
        by_list = [
            g.loc[g["index"] == key].sort_values("position").reset_index(drop=True)
            for key in KEYS
        ]
        clear, think, pair = by_list
        if not len(clear) == len(think) == len(pair) / 2:
            raise ValueError("Non-paired lists in " + str(s))
        for i in range(len(think)):
            for k in [0, 1]:
                ix = 2 * i + k
                p = pair.iloc[ix]
                a = int(clear.stop.iloc[i] if k == 0 else think.stop.iloc[i])
                b = (
                    int(think.start.iloc[i])
                    if k == 0
                    else (int(clear.start.iloc[i + 1]) if i + 1 < len(clear) else None)
                )
                candidates = (
                    pair[(pair.start >= a) & (pair.stop <= b)]
                    if b is not None
                    else None
                )
                fits = (p.start >= a and p.stop <= b) if b is not None else None
                lag = (
                    int(candidates.position.iloc[0]) - ix - 1
                    if b is not None and len(candidates) == 1
                    else None
                )
                slots.append(
                    dict(
                        participant=s,
                        trial=i + 1,
                        position=ix + 1,
                        slot=k + 1,
                        length=int(p.length),
                        long_window=int(p.length > 10000),
                        gap_start=a,
                        gap_stop=b,
                        fits=None if fits is None else int(fits),
                        candidates=None if b is None else len(candidates),
                        unique_row_difference=lag,
                    )
                )
    d = pd.DataFrame(slots)
    rows = []
    for s, g in d.groupby("participant"):
        z = g.dropna(subset=["fits"])
        v = z.unique_row_difference
        mismatched = v[v.notna() & (v != 0)]
        rows.append(
            dict(
                participant=s,
                checked=len(z),
                outside=int((z.fits == 0).sum()),
                empty=int((z.candidates == 0).sum()),
                multiple=int((z.candidates > 1).sum()),
                shifted_unique=len(mismatched),
                long_windows=g.long_window.sum(),
                max_seconds=g.length.max() / 1000,
            )
        )
    return d, pd.DataFrame(rows)


def slot_transfer(folder, out):
    """Exploratory MM16 label diagnostic using fixed, non-overlapping EEG rows."""
    _, df, x, fs, _, _ = inspect(folder)
    gap, _ = order_diagnostics(df)
    pair = df[df["index"] == "speaking_inds"].set_index("position")
    # Restrict to demonstrably complete pairs. Leave the first reversal trial
    # and the last unbounded trial out of both arms.
    g = gap.loc[gap.trial.ne(14) & gap.trial.lt(132)].copy()
    if not g.candidates.eq(1).all():
        raise ValueError("No unique mapping")
    g["original_position"] = (g.position + g.unique_row_difference).astype(int)
    g["ordinal_slot"] = (g.original_position - 1) % 2
    g["gap_slot"] = g.slot - 1
    g["start"] = g.original_position.map(pair.start)
    g["stop"] = g.start + fs // 2
    g["split"] = np.where(g.trial < 14, "train", "test")
    if (g.stop > g.original_position.map(pair.stop)).any() or intervals(
        g, len(x)
    ).split_conflict.any():
        raise ValueError("Invalid slots or leakage")
    train = np.flatnonzero(g.split.eq("train"))
    test = np.flatnonzero(g.split.eq("test"))
    features_mat = features(
        np.stack([x[i : i + fs // 2].T for i in g.start]).astype(float), fs
    )
    if not g.iloc[train].ordinal_slot.eq(g.iloc[train].gap_slot).all():
        raise ValueError("Different training labels")
    g["prediction"] = -1
    g.loc[g.split.eq("test"), "prediction"] = model(
        features_mat, g.ordinal_slot.to_numpy(), train, test
    )
    write(
        g[
            [
                "trial",
                "original_position",
                "start",
                "stop",
                "split",
                "ordinal_slot",
                "gap_slot",
                "prediction",
            ]
        ],
        out / "mm16_predictions.csv",
    )
    write(transfer_scores(g), out / "mm16_scores.csv")


def transfer_scores(g):
    from sklearn.metrics import balanced_accuracy_score

    te = g[g.split.eq("test")]
    return pd.DataFrame(
        [
            dict(
                train=g.split.eq("train").sum(),
                test=len(te),
                relabeled=te.ordinal_slot.ne(te.gap_slot).sum(),
                ordinal=100 * balanced_accuracy_score(te.ordinal_slot, te.prediction),
                temporal=100 * balanced_accuracy_score(te.gap_slot, te.prediction),
            )
        ]
    )


def cross_pairs(index):
    """One row per intersecting pair of intervals from different named lists."""
    from itertools import combinations

    rows = []
    for s, g in index.loc[index.in_bounds].groupby("participant"):
        for key1, key2 in combinations(KEYS, 2):
            a = g.loc[g["index"] == key1].reset_index(drop=True)
            b = g.loc[g["index"] == key2].reset_index(drop=True)
            overlap = np.minimum(
                a.stop.to_numpy()[:, None], b.stop.to_numpy()
            ) - np.maximum(a.start.to_numpy()[:, None], b.start.to_numpy())
            for i, j in zip(*np.nonzero(overlap > 0)):
                u, v = a.iloc[i], b.iloc[j]
                same = u.start == v.start and u.stop == v.stop
                if same and u.signal_sha256 != v.signal_sha256:
                    raise ValueError("Different arrays for a single interval")
                rows.append(
                    dict(
                        participant=s,
                        list_a=key1,
                        entry_a=u.position,
                        list_b=key2,
                        entry_b=v.position,
                        overlap_samples=overlap[i, j],
                        fraction_a=overlap[i, j] / u.length,
                        fraction_b=overlap[i, j] / v.length,
                        exact=same,
                    )
                )
    return pd.DataFrame(rows)


def check_export(x, mat_file, expected):
    """MM08 post hoc. Count exact channel traces at the indexed coordinates."""
    z = loadmat(mat_file, simplify_cells=True)["epoch_data"]
    rows = []
    for r in expected.itertuples():
        u = z[r.phase + "_mats"][r.trial - 1]
        v = x[r.start : r.stop].T
        if (
            u.shape != (r.channels, r.stored_length)
            or v.shape != (r.fdt_channels, r.expected_length)
            or u.dtype != v.dtype
        ):
            raise ValueError("Export layout differs from the recorded MM08 inventory")
        # Screen on one sample, then require equality on every stored value.
        candidates = np.nonzero(v[:, 0, None] == u[None, :, 0])
        hits = [
            (int(i), int(j)) for i, j in zip(*candidates) if np.array_equal(v[i], u[j])
        ]
        rows.append(
            dict(
                phase=r.phase,
                trial=r.trial,
                start=r.start,
                stop=r.stop,
                export_channels=len(u),
                source_channels=len(v),
                same_duration=v.shape[1] == u.shape[1],
                exact_source_channels=len({i for i, j in hits}),
                exact_export_channels=len({j for i, j in hits}),
                source_sha256=digest(v.T.tobytes()),
                export_sha256=digest(u.tobytes()),
            )
        )
    return pd.DataFrame(rows)


def mm08_checks(folder, out):
    meta = read_manifest(folder)
    (m,) = [
        a
        for a in meta["members"]
        if Path(a["name"]).name.lower() == "epoch_data.mat" and a["local"]
    ]
    _, _, x, _ = choose_signal(folder, meta)
    expected = pd.read_csv(
        Path(__file__).resolve().parents[1] / "results/rq5/mm08_lengths.csv"
    )
    write(check_export(x, folder / m["local"], expected), out / "mm08_traces.csv")
