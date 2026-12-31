"""Exploratory external sensitivity analysis. Run from the repository root."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, periodogram
from sklearn.covariance import oas
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    balanced_accuracy_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
from threadpoolctl import threadpool_limits
from rq5plus.kara import choose_signal, read_manifest
from rq5.fetch import sha
from phono_verify import intervals, check_epoch
from rq5.events import digest

REF = Path("results/rq5_extended")
SEED = 9167


def kara(base, ledger):
    index = pd.read_csv(REF / "kara_indices.csv")
    for r in pd.read_csv(REF / "kara_subjects.csv").itertuples():
        s = r.participant
        folder = base / s
        if not (folder / "source.json").exists():
            raise FileNotFoundError(folder)
        meta = read_manifest(folder)
        if meta["sha256"] != r.archive_sha256:
            raise ValueError(s)
        d = index[(index.participant == s) & (index["index"] == "thinking_inds")]

        def labels(end):
            return [
                (folder / m["local"]).read_text().strip().splitlines()
                for m in meta["members"]
                if m["local"] and m["name"].lower().endswith(end)
            ]

        prompts = labels("_p.txt")
        keys = labels("labels.txt")
        reason = "included"
        if (
            not prompts
            or not keys
            or any(v != prompts[0] for v in prompts + keys)
            or len(prompts[0]) != len(d)
        ):
            reason = "unresolved prompt order or count"
        elif r.channels != 62:
            reason = "different channel layout"
        ledger.append(
            dict(
                dataset="Kara One",
                participant=s,
                reason=reason,
                epochs=len(d),
                prompts=len(prompts[0]) if prompts else 0,
            )
        )
        if reason != "included":
            continue
        item, _, x, fs = choose_signal(folder, meta)
        if item["sha256"] != r.signal_sha256 or fs != 1000:
            raise ValueError(s)
        a = []
        y = []
        ids = []
        for row, token in zip(d.itertuples(), prompts[0]):
            if token not in ("/piy/", "/tiy/"):
                continue
            if (
                row.stop - row.start < 2000
                or digest(x[row.start : row.stop].tobytes()) != row.signal_sha256
            ):
                raise ValueError("source")
            a.append(x[row.start : row.start + 2000].T)
            y.append(int(token == "/tiy/"))
            ids.append(row.position)
        if intervals(d[["start", "stop"]]).overlap.any():
            raise ValueError("overlap")
        yield "Kara One", s, np.stack(a), np.array(y), ids, None


def ugr(base, ledger):
    pinned = Path("results/final/ugr/ranges.csv")
    if pinned.exists():
        current = pd.concat(
            [pd.read_csv(p) for p in sorted(base.glob("sub-*.csv"))], ignore_index=True
        )
        pd.testing.assert_frame_equal(current, pd.read_csv(pinned))
    for p in sorted(base.glob("sub-*.csv")):
        d = pd.read_csv(p)
        s = p.stem
        if len(d) != 20 or d.participant.ne(s).any() or d.trial.duplicated().any():
            raise ValueError(s)
        samples = []
        for r in d.itertuples():
            f = base / f"{s}_{r.trial}.bin"
            if sha(f) != r.sha256:
                raise ValueError(f.name)
            v = np.frombuffer(f.read_bytes(), dtype="<i2").reshape(-1, r.stride)[
                :, :64000
            ]
            samples.append(
                v.reshape(-1, 64, 1000)
                .transpose(1, 0, 2)
                .reshape(64, -1)[:, r.offset : r.offset + 2000]
            )
        if np.min(np.diff(np.sort(d.onset))) < 2000:
            raise ValueError(s)
        ledger.append(
            dict(
                dataset="UGR-MINDVOICE",
                participant=s,
                reason="included",
                epochs=len(d),
                prompts=len(d),
            )
        )
        yield (
            "UGR-MINDVOICE",
            s,
            np.stack(samples),
            d.token.str.startswith("T").to_numpy(int),
            d.trial.tolist(),
            d.token.str[-1].to_numpy(),
        )


def features(z):
    x = z.astype(float)
    f, p = periodogram(x, 1000, window="hann")
    yield (
        "log power",
        np.hstack(
            [
                np.log(p[:, :, (f >= lo) & (f < hi)].sum(2) + 1e-15)
                for lo, hi in [(4, 8), (8, 13), (13, 30)]
            ]
        ),
    )

    def cov(a, b):
        v = sosfiltfilt(butter(3, [a, b], fs=1000, btype="bandpass", output="sos"), x)
        tri = np.triu_indices(x.shape[1])
        return np.array([oas(t.T)[0][tri] for t in v])

    yield "OAS", cov(1, 30)
    yield "alpha+beta", np.hstack([cov(8, 13), cov(13, 30)])


def test_person(dataset, s, x, y, ids, groups):
    folds = list(
        StratifiedKFold(4, shuffle=True, random_state=SEED).split(x, y)
        if groups is None
        else LeaveOneGroupOut().split(x, y, groups)
    )
    if sorted(np.concatenate([j for i, j in folds])) != list(range(len(y))):
        raise ValueError("coverage")
    rows = []

    def predict(name, z, condition, swap=0, leak=0):
        for fold, (tr, te) in enumerate(folds):
            rng = np.random.default_rng(SEED + fold)
            i = tr.copy()
            labels = y[tr].copy()
            if leak:
                for c in [0, 1]:
                    pool = te[y[te] == c]
                    positions = np.flatnonzero(labels == c)
                    k = min(len(pool), max(1, round(len(positions) * leak / 100)))
                    i[rng.choice(positions, k, replace=False)] = rng.choice(
                        pool, k, replace=False
                    )
            if swap:
                positions = rng.choice(
                    len(i), max(1, round(len(i) * swap / 100)), replace=False
                )
                labels[positions] = 1 - labels[positions]
            exposed = np.isin(te, i)
            if not leak and exposed.any():
                raise ValueError("leak")
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1, class_weight="balanced", max_iter=1000)
                if name == "log power"
                else SVC(kernel="linear", C=1, class_weight="balanced"),
            )
            model.fit(z[i], labels)
            for j, a, b, e in zip(
                te, model.predict(z[te]), model.decision_function(z[te]), exposed
            ):
                rows.append(
                    dict(
                        dataset=dataset,
                        participant=s,
                        model=name,
                        condition=condition,
                        trial=ids[j],
                        fold=fold,
                        truth=y[j],
                        prediction=a,
                        score=b,
                        exposed=e,
                        train_n=len(i),
                        copies=len(set(i) & set(te)),
                        flips=int((labels != y[i]).sum()),
                    )
                )

    ref = x[:, :, 500:1500]
    for name, z in features(ref):
        predict(name, z, "reference")
        for rate in [5, 10, 20]:
            predict(name, z, "copies_" + str(rate), leak=rate)
            predict(name, z, "flips_" + str(rate), swap=rate)
    for shift in [-500, -250, -100, -50, 50, 100, 250, 500, None]:
        delta = (
            np.repeat(shift, len(y))
            if shift is not None
            else np.random.default_rng(SEED).integers(-250, 251, len(y))
        )
        corrupted = np.stack([a[:, 500 + b : 1500 + b] for a, b in zip(x, delta)])
        for a, b, t in zip(x, corrupted, delta):
            evidence = check_epoch(a, b, 500)
            if evidence["offset_samples"] != t:
                raise ValueError("unresolved shift")
        for name, z in features(corrupted):
            predict(name, z, "jitter" if shift is None else f"shift_{shift:+d}")
            if shift is None:
                predict(name, z, "combined", swap=10, leak=10)
    return pd.DataFrame(rows)


def metrics(d):
    z = []
    keys = ["dataset", "participant", "model", "condition"]
    for key, g in d.groupby(keys):
        tn, fp, fn, tp = confusion_matrix(g.truth, g.prediction, labels=[0, 1]).ravel()
        z.append(
            dict(
                zip(keys, key),
                n=len(g),
                ba=100 * balanced_accuracy_score(g.truth, g.prediction),
                sensitivity=tp / (tp + fn),
                specificity=tn / (tn + fp),
                auc=roc_auc_score(g.truth, g.score),
                mcc=matthews_corrcoef(g.truth, g.prediction),
                tn=tn,
                tp=tp,
                fn=fn,
                fp=fp,
                exposed=g.exposed.sum(),
            )
        )
    m = pd.DataFrame(z)
    m = m.merge(
        m[m.condition == "reference"][keys[:-1] + ["ba"]].rename(columns={"ba": "ref"}),
        on=keys[:-1],
        validate="many_to_one",
    )
    m["delta"] = m.ba - m.ref
    return m


def effects(m):
    rows = []
    for (dataset, model, condition), g in m.groupby(["dataset", "model", "condition"]):
        v = g.delta.to_numpy()
        lo, hi = np.percentile(
            np.random.default_rng(SEED).choice(v, size=(10000, len(v))).mean(1),
            [2.5, 97.5],
        )
        rows.append(
            dict(
                dataset=dataset,
                model=model,
                condition=condition,
                participants=len(g),
                trials=g.n.sum(),
                ref=g.ref.mean(),
                ba=g.ba.mean(),
                delta=v.mean(),
                lo=lo,
                hi=hi,
            )
        )
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["kara", "ugr"])
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    ledger = []
    frames = []
    with threadpool_limits(1):
        for args in (kara if a.dataset == "kara" else ugr)(a.base, ledger):
            print(args[1], len(args[3]), flush=True)
            frames.append(test_person(*args))
    predictions = pd.concat(frames, ignore_index=True)
    scores = metrics(predictions)
    for name, d in [
        ("predictions", predictions),
        ("participant_metrics", scores),
        ("paired_effects", effects(scores)),
        ("coverage", pd.DataFrame(ledger)),
    ]:
        d.to_csv(a.out / (name + ".csv"), index=False)
    if a.dataset == "ugr":
        pd.concat([pd.read_csv(p) for p in sorted(a.base.glob("sub-*.csv"))]).to_csv(
            a.out / "ranges.csv", index=False
        )


if __name__ == "__main__":
    main()
