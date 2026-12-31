"""Signal analyses. Run only with validated inputs or explicitly marked synthetic fixtures."""

import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.svm import SVC

from .acquire import DATA, OUT, PILOT, SUBS, digest, path, unpack
from .reference import annotation_path
from .analysis import metadata, stats
from .continuous import audit, isolated, temporal
from .decoding import (
    CH19,
    CH32,
    CH62,
    INNER,
    NAMES,
    cov,
    model,
    predict,
    prep,
    project,
    psd,
    scale,
    spectral,
)
from .runtime import batch, dump, environment
from .splits import paired, splits


def match_baseline(d, controls, keys):
    """Per-participant contrasts on common held-out IDs, first average repeated tests."""
    u = (
        d.groupby(["s", "regime", "feature", "model", "idx_mat", "v", "real"])
        .hit.mean()
        .unstack(["regime", "feature", "model"])
    )
    out = []
    for name, left, right in controls:
        if left not in u or right not in u:
            continue
        xy = u[[left, right]].dropna()
        if xy.empty:
            continue
        for s, z in xy.groupby(level="s"):
            v = z.groupby(level=["v", "real"]).mean()
            if len(v) != 4:
                continue
            a, b = v.mean(0).values
            out.append((s, name, len(z), a, b, a - b))
    result = pd.DataFrame(
        out, columns="s contrast common_targets left right difference".split()
    )
    result.to_csv(keys / "contrasts.csv", index=False)
    if len(result):
        pd.DataFrame(
            {k: stats(g.difference) for k, g in result.groupby("contrast")}
        ).T.to_csv(keys / "differences.csv")


def permutation(r, folds, C, lc):
    """Shared eight-bit item flips across blocks. Same permutation row across people."""
    flips = np.array(list(itertools.product([0, 1], repeat=8)))
    Y = flips[:, 4 * (r.v.values == 3) + r.tom.values - 1] ^ r.target.values
    sums = {1: [], 3: []}
    for name, _, tr, te in folds:
        if name != "cross":
            continue
        a, b = scale(*project(C, lc, tr, te))
        kernel = a @ a.T
        u, inverse = np.unique(Y[:, tr], axis=0, return_inverse=True)
        guess = np.stack(
            [
                SVC(kernel="precomputed", C=1).fit(kernel, row).predict(b @ a.T)
                for row in u
            ]
        )
        sums[r.v.values[te[0]]].append(guess[inverse.ravel()] == Y[:, te])
    if all(sums.values()):
        return np.mean([np.hstack(val).mean(1) for val in sums.values()], 0)


def run_subject(
    r,
    x,
    out,
    version,
    original=None,
    continuous=None,
    extensive=True,
    smoke=False,
    unit_uv=False,
):
    """x follows the row order of r. idx_mat remains the external trial identifier."""
    out.mkdir(parents=True, exist_ok=True)
    r = r.reset_index(drop=True)
    if not len(r) or r.bloco.nunique() < 2:
        dump(out / "insufficient.json", dict(version=version, paired=len(r)))
        return
    folds = list(
        splits(
            r,
            repeats=1 if smoke else (100 if extensive else 0),
            curves=extensive and not smoke,
        )
    )
    logs = []
    rows = []
    unavailable = []

    def write_fold(label, F, df):
        for j, (tag, rep, tr, te) in enumerate(F):
            logs.append(
                (
                    label,
                    j,
                    tag,
                    rep,
                    " ".join(map(str, df.idx_mat.values[tr])),
                    " ".join(map(str, df.idx_mat.values[te])),
                )
            )
        pd.DataFrame(
            logs, columns=["set", "fold", "regime", "rep", "train_idx", "test_idx"]
        ).to_csv(out / "splits.csv.gz", index=False)

    write_fold("base", folds, r)

    def score(g, label, regime, j, tr, te, A, B, models=("linear",), group="base"):
        y = g.target.values
        for name in models:
            if name == "lda" and len(y[tr]) <= 2:
                unavailable.append((group, j, label, name, "only one sample per class"))
                continue
            start = time.perf_counter()
            pred, decision, gamma = predict(A, B, y[tr], name)
            sec = time.perf_counter() - start
            for k, guess, margin in zip(te, pred, decision):
                rows.append(
                    (
                        g.s.values[k],
                        version,
                        group,
                        j,
                        regime,
                        label,
                        name,
                        g.idx_mat.values[k],
                        g.bloco.values[k],
                        g.v.values[k],
                        g.tom.values[k],
                        len(tr),
                        y[k],
                        guess,
                        margin,
                        sec,
                        gamma,
                    )
                )

    sig = prep(x)
    C = cov(sig)
    lc = spectral(C)
    P = psd(sig)
    meta = metadata(r)
    for j, (name, rep, tr, te) in enumerate(folds):
        a, b = project(C, lc, tr, te)
        use_bench = name in (
            "block",
            "cross",
            "cross_equal",
            "same_equal",
            "random",
            "mixed",
            "independent",
        )
        models = NAMES if use_bench and (not smoke or j == 0) else ("linear",)
        score(r, "OAS", name, j, tr, te, a, b, models)
        if use_bench:
            score(r, "PSD", name, j, tr, te, P[tr], P[te], models)
        if name == "cross":
            for key, X in meta.items():
                score(r, key, name, j, tr, te, X[tr], X[te])
            X = meta["metadata"]
            score(r, "OAS+metadata", name, j, tr, te, np.c_[a, X[tr]], np.c_[b, X[te]])

    def focal(label, Y, g=r, F=folds, group="base", transfer=None, regimes=("cross",)):
        c = cov(Y)
        l = spectral(c)
        ct = cov(transfer) if transfer is not None else None
        for j, (name, rep, tr, te) in enumerate(F):
            if name in regimes:
                score(
                    g, label, name, j, tr, te, *project(c, l, tr, te, ct), group=group
                )

    if original is not None:
        focal("V0_common", prep(original))
    if extensive:
        for key, kw in [
            ("historical", dict(start=150)),
            ("19ch", dict(ch=CH19)),
            ("62ch", dict(ch=CH62)),
            ("inner", dict(ch=INNER)),
            ("outer", dict(ch=[c for c in CH32 if c not in INNER])),
            ("400ms", dict(length=200)),
            ("750ms", dict(length=375)),
            ("late", dict(start=399)),
            *[
                (f"{lo}-{hi}Hz", dict(band=(lo, hi)))
                for lo, hi in [(4, 30), (4, 8), (8, 13), (13, 30)]
            ],
        ]:
            focal(key, prep(x, **kw))
        qc = r[["idx_mat", "bloco", "inicial", "tom", "v"]].copy()
        qc["ptp"] = np.ptp(sig, axis=-1).max(1)
        qc["std_min"] = sig.std(-1).min(1)
        qc["unit_confirmed_uv"] = unit_uv
        qc.to_csv(out / "qc.csv", index=False)
        for thresh in [100, 150, 200] if unit_uv else []:
            mask = (qc.ptp <= thresh) & (qc.std_min >= 0.1)
            g = paired(r[mask])
            z = r.idx_mat.isin(g.idx_mat)
            F = list(splits(g, repeats=0, curves=False, tones=False)) if len(g) else []
            key = "QC" + str(thresh)
            write_fold(key, F, g)
            focal(key, sig[z.values], g, F, key)
        null = permutation(r, folds, C, lc)
        if null is not None:
            pd.DataFrame({"BA": null}).to_csv(out / "permutation.csv", index=False)
    if continuous is not None:
        d, bounds = continuous
        for causal in (False, True):
            good, windows = temporal(d, r, bounds, causal)
            if not len(good):
                continue
            subset = r.iloc[good]
            g = paired(subset)
            if not len(g):
                continue
            win = windows[subset.idx_mat.isin(g.idx_mat).values]
            F = list(splits(g, repeats=0, curves=False, tones=False))
            tag = "causal" if causal else "unfiltered"
            write_fold(tag, F, g)
            for h, label in enumerate(["precue", "listen", "prepare", "imagine"]):
                focal(
                    tag + "_" + label, win[:, h], g, F, tag, regimes=("block", "cross")
                )
            focal(
                tag + "_listen_to_imagine",
                win[:, 1],
                g,
                F,
                tag,
                win[:, 3],
                ("block", "cross"),
            )
    pd.DataFrame(unavailable, columns="set fold feature model reason".split()).to_csv(
        out / "unavailable.csv", index=False
    )
    if not rows:
        return
    df = pd.DataFrame(
        rows,
        columns="s version fold_set fold regime feature model idx_mat block v tone ntrain real pred score fit_predict_s gamma".split(),
    )
    df["hit"] = df.real == df.pred
    dst = out / "predictions.csv.gz"
    tmp = out / "temp.csv.gz"
    df.to_csv(tmp, index=False)
    os.replace(tmp, dst)
    return df


def subject(args):
    s, basedir, kind, unit, token = args
    out = Path(basedir) / f"S{s}"
    out.mkdir(parents=True, exist_ok=True)
    ok = out / "done.json"
    if ok.exists():
        files = json.loads(ok.read_text())["files"]
        if files and all(
            (out / k).exists() and digest(out / k) == v for k, v in files.items()
        ):
            return
        raise ValueError(f"{out}: invalid checkpoint, move aside for audit")
    q = pd.read_csv(annotation_path())
    q = q[q.s == s].copy()
    q["elapsed"] = (q.escuta - q.groupby("bloco").escuta.transform("min")) / 500
    data = np.load(DATA / f"S{s}.npy", mmap_mode="r")
    if kind == "continuous":
        z, d, bounds = audit(s, q, out)
        q = z[z.state.isin(["agree", "recoverable"])].copy()
        if len(q):
            r = paired(q)
            if len(r):
                raw = np.array(
                    [d[:, int(row.start0) : int(row.end0)] for row in r.itertuples()]
                )
                run_subject(
                    r, raw, out / "V1", "V1", continuous=(d, bounds), unit_uv=unit
                )
                keep = isolated(r)
                r.assign(isolated=keep)[["idx_mat", "isolated"]].to_csv(
                    out / "overlap.csv", index=False
                )
                safe = paired(r[keep])
                if len(safe):
                    run_subject(
                        safe,
                        raw[r.idx_mat.isin(safe.idx_mat)],
                        out / "V1paired",
                        "V1paired",
                        original=data[safe.idx_mat.values],
                        extensive=False,
                        unit_uv=unit,
                    )
            q = q[q.state == "agree"]
    else:
        q = q[q.direto & (q.desvio_amostras == 0)]
    r = paired(q)
    if kind == "focal":
        focal_only(r, data[r.idx_mat.values], out / "V2")
    else:
        run_subject(
            r,
            data[r.idx_mat.values],
            out / "V2",
            "V2",
            extensive=kind == "epochs",
            unit_uv=unit,
        )
    dump(
        ok,
        dict(
            files={
                p.relative_to(out).as_posix(): digest(p)
                for p in out.rglob("*")
                if p.is_file() and p != ok
            }
        ),
    )


def focal_only(r, x, out):
    # Short run to check bit-for-bit historical predictions before fitting the benchmark.
    out.mkdir(exist_ok=True, parents=True)
    saved = pd.read_csv(PILOT / "consoantes_pred.csv")
    z = cov(prep(x, start=150))
    lc = spectral(z)
    results = []
    for name, rep, tr, te in splits(r, repeats=0, curves=False, tones=False):
        if name not in ["cross", "block"]:
            continue
        a, b = project(z, lc, tr, te)
        y, score, _ = predict(a, b, r.target.values[tr])
        for k, p, d in zip(te, y, score):
            test = (
                "bf_mesmas"
                if name == "block"
                else ("bf_a_u" if r.v.iat[k] == 3 else "bf_u_a")
            )
            results.append((r.s.iat[k], test, r.idx_mat.iat[k], p, d))
    df = pd.DataFrame(results, columns="s teste idx_mat new_pred margin".split())
    old = saved[saved.s.isin(r.s.unique())]
    merged = df.merge(
        old, on=["s", "teste", "idx_mat"], validate="one_to_one", how="outer"
    )
    merged.to_csv(out / "recomputed.csv", index=False)
    if not merged.pred.eq(merged.new_pred).all():
        raise ValueError("Historical predictions differ. Inspect recomputed.csv")
    null = permutation(r, list(splits(r, 0, False, False)), z, lc)
    if null is not None:
        pd.DataFrame({"BA": null}).to_csv(out / "permutation.csv", index=False)
        archive = pd.read_csv(PILOT / "permutacoes_consoantes.csv")[
            "S" + str(r.s.iat[0])
        ]
        np.testing.assert_allclose(archive, null, atol=1e-10, rtol=1e-9)


def summarize(base, version):
    files = sorted(base.glob("S*/" + version + "/predictions.csv.gz"))
    if not files:
        return
    out = base / version
    out.mkdir(exist_ok=True)
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # Do not score an incomplete LDA regime after a small-fold failure.
    for p in files:
        failed = pd.read_csv(p.parent / "unavailable.csv")
        if not failed.empty:
            sid = pd.read_csv(p, nrows=1).s.iat[0]
            missing = d[
                (d.s == sid) & d.fold.isin(failed.fold) & (d.fold_set == "base")
            ].regime.unique()
            d = d[~((d.s == sid) & d.regime.isin(missing) & (d.model == "lda"))]
    d.drop_duplicates(["s", "fold_set", "fold", "feature", "model"]).groupby(
        ["regime", "feature", "model"]
    ).fit_predict_s.agg(["sum", "count", "mean"]).to_csv(out / "timing.csv")
    keys = ["s", "regime", "feature", "model"]
    hit = d.groupby(keys + ["idx_mat", "v", "real"]).hit.mean().reset_index()
    scores = []
    for name, g in hit.groupby(keys):
        if name[1] in ("block", "random", "independent", "mixed"):
            val = g.groupby("real").hit.mean().mean()
        else:
            h = g.groupby(["v", "real"]).hit.mean()
            if len(h) != 4:
                continue
            val = h.mean()
        scores.append((*name, len(g), val))
    z = pd.DataFrame(scores, columns=keys + ["n_test", "BA"])
    z.to_csv(out / "by_subject.csv", index=False)
    results = [(*k, *stats(g.BA).values()) for k, g in z.groupby(keys[1:])]
    pd.DataFrame(results, columns=keys[1:] + list(stats([0]))).to_csv(
        out / "summary.csv", index=False
    )
    main = lambda reg, feat="OAS", m="linear": (reg, feat, m)
    contrasts = []
    for reg in [
        "block",
        "cross",
        "cross_equal",
        "same_equal",
        "random",
        "mixed",
        "independent",
    ]:
        for f in ["OAS", "PSD"]:
            contrasts.append(
                (f"{reg}_{f}_rbf-linear", main(reg, f, "rbf"), main(reg, f))
            )
    for f in ["OAS", "PSD"]:
        for m in NAMES:
            contrasts.extend(
                [
                    (
                        f"{f}_{m}_vowel_cost",
                        main("same_equal", f, m),
                        main("cross_equal", f, m),
                    ),
                    (f"{f}_{m}_mixing", main("mixed", f, m), main("independent", f, m)),
                ]
            )
    for a, b in [("G1", "G3"), ("G2", "G4"), ("G1", "G4"), ("G3", "G4")]:
        contrasts.append((a + "-" + b, main(a), main(b)))
    for f in d.feature.unique():
        if f != "OAS":
            contrasts.append(("cross_" + f + "-OAS", main("cross", f), main("cross")))
    for a, b in [
        ("OAS", "V0_common"),
        ("OAS+metadata", "metadata"),
        ("OAS", "position"),
        ("causal_imagine", "causal_prepare"),
        ("unfiltered_imagine", "unfiltered_prepare"),
    ]:
        contrasts.append((a + " minus " + b, main("cross", a), main("cross", b)))
    match_baseline(d, contrasts, out)
    null = {
        p.parent.parent.name: pd.read_csv(p).BA
        for p in base.glob("S*/" + version + "/permutation.csv")
    }
    if null:
        v = pd.DataFrame(null)
        v.to_csv(out / "permutations.csv", index=False)
        obs = v.mean(axis=1)
        dump(
            out / "tail.json",
            dict(
                observed=obs.iloc[0],
                p=float((obs >= obs.iloc[0] - 1e-12).mean()),
                n=len(null),
            ),
        )


def real_data(jobs, kind="epochs", unit=False):
    a = pd.read_csv(annotation_path())
    if kind == "focal" and not (PILOT / "consoantes_pred.csv").exists():
        raise FileNotFoundError("The historical comparison requires private/pilot")
    if (
        a.duplicated(["s", "idx_mat"]).any()
        or a.hash_mat.nunique() != len(a)
        or len(a) != 3393
    ):
        raise ValueError("Invalid v1 index")
    unpack(a)
    subs = (
        [
            s
            for s in SUBS
            if all(
                path(n).exists()
                for n in [f"S{s}.set", f"S{s}.fdt", "code.zip", "stimuli_encoder.xlsx"]
            )
        ]
        if kind == "continuous"
        else sorted(a[a.direto].s.unique().tolist())
    )
    if not subs:
        raise FileNotFoundError(
            "No complete SET/FDT + dictionary. Run fetch or use the epochs command."
        )
    cfg = environment()
    cfg = {k: cfg[k] for k in ("source", "versions", "python")}
    cfg.update(
        kind=kind,
        subjects=subs,
        audit_hash=digest(annotation_path()),
        md5_hash=digest(Path(__file__).with_name("md5.txt")),
        unit=unit,
        parameters={k: model(k).get_params() for k in NAMES},
    )
    token = hashlib.sha256(
        json.dumps(cfg, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]
    base = OUT / kind / token
    dump(base / "config.json", cfg)
    batch(
        subject,
        [(s, str(base), kind, unit, token) for s in subs],
        jobs,
        kind,
        margin=1.25,
    )
    for version in ("V1", "V2", "V1paired"):
        summarize(base, version)
    if kind == "focal":
        z = pd.concat([pd.read_csv(p) for p in base.glob("S*/V2/recomputed.csv")])
        z["hit"] = z.new_pred == z.real
        z.groupby(["s", "teste"]).hit.mean().to_csv(base / "by_direction.csv")
        print("Recomputed predictions matching archive:", len(z))
    if kind == "continuous":
        matches = []
        for f in base.glob("S*/V1/predictions.csv.gz"):
            other = f.parents[1] / "V2" / "predictions.csv.gz"
            if not other.exists():
                continue

            def load_data(p):
                t = pd.read_csv(p)
                return t[
                    (t.feature == "OAS") & (t.model == "linear") & (t.regime == "cross")
                ]

            a, b = load_data(f), load_data(other)
            if a.empty or b.empty:
                continue
            m = a.merge(b, on=["s", "idx_mat", "v", "real"], validate="one_to_one")
            if len(m):
                matches.append(m)
        if matches:
            m = pd.concat(matches)
            m.to_csv(base / "recovery_common_tests.csv", index=False)
            m.groupby(["s", "v", "real"])[["hit_x", "hit_y"]].mean().groupby(
                level=0
            ).mean().to_csv(base / "recovery_common_subject.csv")
    print("Signal outputs:", base)
