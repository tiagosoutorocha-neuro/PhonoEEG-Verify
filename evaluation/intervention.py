"""Rebuild the paired training sets after detecting injected copies."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    matthews_corrcoef,
    precision_score,
    confusion_matrix,
)
from phono_verify import intervals
from .decoding import REF, SEED


def recover(train, test, truth, fold, rate):
    rng = np.random.default_rng(SEED + fold)
    mixed = train.copy()
    for c in [0, 1]:
        pool = test[truth[test] == c]
        pos = np.flatnonzero(truth[train] == c)
        k = min(len(pool), max(1, round(len(pos) * rate / 100)))
        mixed[rng.choice(pos, k, replace=False)] = rng.choice(pool, k, replace=False)
    # Disjoint surrogate coordinates encode distinct, verified source windows.
    origins = np.r_[mixed, test] * 1000
    audit = intervals(
        dict(
            start=origins,
            stop=origins + 1000,
            split=["train"] * len(train) + ["test"] * len(test),
        )
    )
    retained = mixed[~audit.split_conflict.to_numpy()[: len(train)]]
    restored = np.union1d(retained, np.setdiff1d(train, retained))
    if (
        not np.array_equal(restored, np.sort(train))
        or np.intersect1d(restored, test).size
    ):
        raise ValueError("Repair failed")
    return audit.split_conflict.to_numpy()[len(train) :], len(retained)


def run(folder):
    d = pd.read_csv(folder / "predictions.csv")
    rows = []
    for (person, model), z in d.groupby(["participant", "model"]):
        a = z[z.condition == "reference"].sort_values("trial").reset_index(drop=True)
        for rate in [5, 10, 20]:
            b = (
                z[z.condition == f"copies_{rate}"]
                .sort_values("trial")
                .reset_index(drop=True)
            )
            if not a[["trial", "fold", "truth"]].equals(b[["trial", "fold", "truth"]]):
                raise ValueError("Pairing")
            # Within each fold, reproduce the original trial order before injection.
            for fold in a.fold.unique():
                test = np.flatnonzero(a.fold == fold)
                train = np.flatnonzero(a.fold != fold)
                flag, left = recover(train, test, a.truth.to_numpy(), fold, rate)
                if not np.array_equal(flag, b.exposed.to_numpy()[test]):
                    raise ValueError("Exposure mismatch")
                rows.append(
                    dict(
                        participant=person,
                        model=model,
                        nominal=rate,
                        fold=fold,
                        n_train=len(train),
                        n_test=len(test),
                        copied=len(train) - left,
                        flagged_test=int(flag.sum()),
                        repaired_conflicts=0,
                    )
                )
    pd.DataFrame(rows).to_csv(folder / "intervention.csv", index=False)
    key = ["participant", "model", "trial", "fold", "truth"]
    m = d.merge(
        d[d.condition == "reference"][key + ["prediction"]].rename(
            columns={"prediction": "clean"}
        ),
        on=key,
        validate="many_to_one",
    )
    m["changed"] = m.prediction != m.clean
    m.groupby(["participant", "model", "condition"]).agg(
        n=("trial", "size"), changed=("changed", "sum"), exposed=("exposed", "sum")
    ).reset_index().to_csv(folder / "disagreement.csv", index=False)


def cp(out):
    d = pd.read_csv(REF / "cp_predictions.csv")
    rows = []
    for (fs, split, p), g in d.groupby(["fs", "split", "participant"]):
        for clock in ["onset", "sample"]:
            y = g.truth
            a = g[clock + "_pred"]
            cm = confusion_matrix(y, a, labels=list(range(1, 11)))
            tp = cm.diagonal()
            neg = len(g) - cm.sum(1)
            fp = cm.sum(0) - tp
            rows.append(
                dict(
                    fs=fs,
                    split=split,
                    participant=p,
                    clock=clock,
                    n=len(g),
                    ba=100 * balanced_accuracy_score(y, a),
                    macro_precision=precision_score(
                        y, a, average="macro", zero_division=0
                    ),
                    macro_specificity=np.mean(1 - fp / neg),
                    mcc=matthews_corrcoef(y, a),
                )
            )
    pd.DataFrame(rows).to_csv(out / "cp_metrics.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    run(a.folder)
    cp(a.folder.parent)
