"""Reproduce archived human predictions, audit metadata, and export design tables."""

import itertools
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from .acquire import OUT, PILOT, digest
from .decoding import predict
from .runtime import dump
from .splits import paired, splits


def stats(x):
    x = np.asarray(x, float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Missing statistic")
    boot = np.random.default_rng(31031).choice(x, (20000, len(x))).mean(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        n=len(x),
        mean=x.mean(),
        lo=lo,
        hi=hi,
        median=np.median(x),
        minimum=x.min(),
        maximum=x.max(),
    )


def signs(x):
    a = np.asarray(x)
    patterns = np.array(list(itertools.product([-1, 1], repeat=len(a))))
    return np.mean(abs(patterns @ a) >= abs(a.sum()) - 1e-12)


def metadata(r):
    # Predictors observable before the target. Never feed idx_mat or code.
    pos = r.pos.to_numpy()[:, None].astype(float)
    one = np.eye(70)[r.pos.to_numpy() - 1]
    expanded = [pos, one, np.eye(5)[r.bloco.to_numpy() - 1]]
    if "elapsed" in r and np.isfinite(r.elapsed).all():
        expanded.append(r[["elapsed"]].to_numpy())
    return {"position": pos, "categorical": one, "metadata": np.hstack(expanded)}


def history():
    out = OUT / "pilot"
    out.mkdir(parents=True, exist_ok=True)
    if not PILOT.is_dir():
        raise FileNotFoundError("Restore private/pilot from the historical package")
    # Re-run only the original, reviewed validation program, in a disposable working copy.
    from .original_hash import VALIDATION_HASH

    if digest(PILOT.parent / "validacao.py") != VALIDATION_HASH:
        raise ValueError("Changed validation script")
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(PILOT, Path(tmp) / "resultados")
        result = subprocess.run(
            [sys.executable, "-I", str(PILOT.parent / "validacao.py")],
            cwd=tmp,
            capture_output=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace"))
        (out / "historical.log").write_bytes(result.stdout)

    def read(n):
        return pd.read_csv(PILOT / (n + ".csv"))

    a = read("auditoria")
    a["state"] = np.select(
        [a.direto & a.desvio_amostras.eq(0), a.direto, a.desvio_amostras.ne(0)],
        ["agree", "disagree", "suspected"],
        default="unverified",
    )
    a["offset_ms"] = a.desvio_amostras.mul(2).where(a.imagina.notna())
    a["bf"] = a.inicial.isin(["b", "f"]) & a.v.isin([1, 3])
    a["elapsed"] = (a.escuta - a.groupby(["s", "bloco"]).escuta.transform("min")) / 500
    a.to_csv(out / "trials.csv.gz", index=False)
    a.groupby(["s", "bloco", "state", "bf", "inicial", "v", "tom"]).size().rename(
        "n"
    ).to_csv(out / "losses.csv")
    a.groupby(["s", "state", "bf"], as_index=False).size().to_csv(
        out / "coverage.csv", index=False
    )
    a.groupby(["s", "direto", "offset_ms"], dropna=False).size().rename("n").to_csv(
        out / "offsets.csv"
    )
    r = paired(a[a.state == "agree"])
    b = read("consoantes_pred").merge(
        r[["s", "idx_mat", "bloco", "v", "tom", "target"]],
        on=["s", "idx_mat", "bloco"],
        validate="many_to_one",
    )
    if not b.real.eq(b.target).all():
        raise ValueError("Wrong target")
    b["correct"] = b.real.eq(b.pred).astype(int)
    block = b[b.teste == "bf_mesmas"]
    p = b[b.teste != "bf_mesmas"]
    if p.duplicated(["s", "idx_mat"]).any():
        raise ValueError("Duplicate outcome")
    focal = (
        p.groupby(["s", "teste", "real"])
        .correct.mean()
        .groupby(level=[0, 1])
        .mean()
        .unstack()
    )
    if focal.isna().any().any():
        raise ValueError("Missing direction")
    focal["cross"] = focal.mean(axis=1)
    focal["n_trials"] = p.groupby("s").size()
    focal["loo"] = [focal.cross.drop(s).mean() for s in focal.index]
    focal["BA_block"] = block.groupby("s").correct.mean()
    focal["sensitivity_F"] = (
        p.query("real==1").groupby(["s", "teste"]).correct.mean().groupby("s").mean()
    )
    focal["specificity_B"] = (
        p.query("real==0").groupby(["s", "teste"]).correct.mean().groupby("s").mean()
    )
    focal["F1_F"] = [
        2 * ((z.real == 1) & (z.pred == 1)).sum() / (z.real.sum() + z.pred.sum())
        for s, z in p.groupby("s")
    ]
    pd.crosstab([p.s, p.real], p.pred).to_csv(out / "confusion.csv")
    controls = read("bf_controles_pred")
    controls = controls[controls.s.isin(focal.index)].merge(
        p[["s", "idx_mat", "real"]], on=["s", "idx_mat", "real"], validate="many_to_one"
    )
    controls["hit"] = controls.pred.eq(controls.real)
    m = (
        controls.groupby(["s", "metodo", "direcao", "real"])
        .hit.mean()
        .groupby(level=[0, 1])
        .mean()
        .unstack()
    )
    focal = focal.join(m)
    focal.to_csv(out / "subject.csv")
    metrics = {
        "cross": stats(focal.cross),
        "block": stats(block.groupby("s").correct.mean()),
        "cross_minus_position": stats(focal.cross - focal.posicao_linear),
        "after_minus_before": stats(focal.OAS32_200ms_depois - focal.OAS32_200ms_antes),
        "cross_complete": stats(focal.loc[[1, 3, 7], "cross"]),
    }
    metrics.update({k: stats(m[k]) for k in m})
    pd.DataFrame(metrics).T.to_csv(out / "estimates.csv")
    vals = read("permutacoes_consoantes")[[f"S{i}" for i in focal.index]].mean(axis=1)
    if not np.isclose(vals.iloc[0], focal.cross.mean()):
        raise ValueError("Identity mismatch")
    vals.to_csv(out / "null_archived.csv", index=False)
    detail = []
    manifest = []
    for s, g in r.groupby("s"):
        g = g.reset_index(drop=True)
        features = metadata(g)
        for i, (name, rep, tr, te) in enumerate(splits(g)):
            manifest.append(
                (
                    s,
                    i,
                    name,
                    rep,
                    int(g.bloco.iloc[te[0]]) if name != "random" else None,
                    len(tr),
                    len(te),
                    " ".join(map(str, g.idx_mat.values[tr])),
                    " ".join(map(str, g.idx_mat.values[te])),
                )
            )
            if name == "cross":
                for key, x in features.items():
                    pr, _, _ = predict(x[tr], x[te], g.target.values[tr])
                    detail.extend(
                        (s, g.idx_mat.values[j], key, int(y)) for j, y in zip(te, pr)
                    )
    folds = pd.DataFrame(
        manifest,
        columns="s fold regime repeat held_block ntrain ntest train_idx test_idx".split(),
    )
    folds.to_csv(out / "splits.csv.gz", index=False)
    folds.groupby(["regime", "s"]).agg(
        folds=("fold", "size"),
        min_train=("ntrain", "min"),
        max_train=("ntrain", "max"),
        n_test_predictions=("ntest", "sum"),
    ).to_csv(out / "support.csv")
    pred = pd.DataFrame(detail, columns=["s", "idx_mat", "model", "guess"]).merge(
        p, on=["s", "idx_mat"], validate="many_to_one"
    )
    if len(pred) != 3 * len(p):
        raise ValueError("Prediction coverage mismatch")
    pred["hit"] = pred.guess.eq(pred.real)
    meta = (
        pred.groupby(["s", "model", "teste", "real"])
        .hit.mean()
        .groupby(level=[0, 1])
        .mean()
        .unstack()
    )
    np.testing.assert_allclose(meta.position, focal.posicao_linear)
    np.testing.assert_allclose(meta.categorical, focal.posicao_discreta)
    meta.to_csv(out / "new_metadata.csv")
    pred.to_csv(out / "metadata_predictions.csv", index=False)
    # Between-subject diagnostic, historical vocalic label. S8 order is inferred.
    full = a.groupby("s").size()
    z = a[a.s.isin(full.index[full == 350])]
    order = {}
    for s, h in z.groupby("s"):
        lut = z[z.s != s].groupby(["bloco", "pos"]).y.mean()
        guess = lut.reindex(pd.MultiIndex.from_frame(h[["bloco", "pos"]])).values >= 0.5
        order[int(s)] = float(balanced_accuracy_score(h.y, guess))
    v = read("permutacoes_vogais")[[f"S{i}" for i in focal.index]].mean(axis=1)
    summary = dict(
        source="archived predictions; no EEG refit",
        total=len(a),
        direct=int(a.direto.sum()),
        mismatch=int((a.state == "disagree").sum()),
        bf_total=int(a.bf.sum()),
        bf_direct=int((a.bf & a.direto).sum()),
        bf_mismatch=int((a.bf & (a.state == "disagree")).sum()),
        paired=len(r),
        eligible=len(p),
        above_chance=int((focal.cross > 0.5).sum()),
        block=metrics["block"],
        focal=metrics["cross"],
        loo_range=[focal.loo.min(), focal.loo.max()],
        permutation_tail=int((vals >= vals.iloc[0] - 1e-12).sum()),
        permutation_total=len(vals),
        exploratory_item_p=float((vals >= vals.iloc[0] - 1e-12).mean()),
        vowel_transfer=v.iloc[0],
        vowel_order=np.mean(list(order.values())),
        EEG_minus_position=metrics["cross_minus_position"],
        EEG_minus_position_p_sign_two_sided=signs(focal.cross - focal.posicao_linear),
        post_minus_pre=metrics["after_minus_before"],
        metadata_new=stats(meta.metadata),
        folds=len(folds),
    )
    dump(out / "summary.json", summary)
    print("Archived B/F", summary["focal"], "| folds", len(folds))
    return summary
