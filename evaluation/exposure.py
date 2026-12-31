"""Post hoc matched sensitivity to 5, 10 and 20 percent TEST exposure."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
from .decoding import features, kara, ugr
from phono_verify import intervals


def evaluate(records, folder, out):
    pred = pd.read_csv(folder / "predictions.csv").query(
        "model=='log power' and condition=='reference'"
    )
    rows = []
    total = len(pred)
    for name, person, x, y, ids, _ in records:
        print(person, flush=True)
        z = next(features(x[:, :, 500:1500]))[1]
        g = pred[pred.participant == person].set_index("trial").loc[ids]
        pos = (
            pred.reset_index(drop=True)
            .query("participant==@person")
            .set_index("trial")
            .loc[ids]
            .index
        )
        assert list(pos) == ids and np.array_equal(y, g.truth)
        global_ids = (
            pred.reset_index(drop=True)
            .reset_index()
            .query("participant==@person")
            .set_index("trial")
            .loc[ids]["index"]
            .to_numpy()
        )

        def predict(i, j):
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1, max_iter=1000, class_weight="balanced"),
            )
            return clf.fit(z[i], y[i]).predict(z[j])

        for rep in range(10):
            ranking = np.random.default_rng(7070 + rep).permutation(total)
            for rate in [5, 10, 20]:
                exposed = np.isin(global_ids, ranking[: round(total * rate / 100)])
                result = np.full(len(y), -1)
                fixed = result.copy()
                for fold in np.unique(g.fold):
                    train = np.flatnonzero(g.fold != fold)
                    test = np.flatnonzero(g.fold == fold)
                    copies = test[exposed[test]]
                    if not len(copies):
                        result[test] = fixed[test] = g.prediction.to_numpy()[test]
                        continue
                    mix = train.copy()
                    rng = np.random.default_rng(8800 + rep * 13 + int(fold))
                    for c in [0, 1]:
                        items = copies[y[copies] == c]
                        replace = rng.choice(
                            np.flatnonzero(y[train] == c), len(items), replace=False
                        )
                        mix[replace] = items
                    result[test] = predict(mix, test)
                    a = np.r_[mix, test] * 1000
                    flags = intervals(
                        dict(
                            start=a,
                            stop=a + 1000,
                            split=["train"] * len(train) + ["test"] * len(test),
                        )
                    ).split_conflict.to_numpy()
                    if not np.array_equal(flags[len(train) :], exposed[test]):
                        raise ValueError("Exposure")
                    retained = mix[~flags[: len(mix)]]
                    restored = np.union1d(retained, np.setdiff1d(train, retained))
                    if np.intersect1d(restored, test).size:
                        raise ValueError("Residual leakage")
                    fixed[test] = predict(restored, test)
                if not np.array_equal(fixed, g.prediction) or (result < 0).any():
                    raise ValueError("Replay mismatch")
                rows.append(
                    dict(
                        dataset=name,
                        participant=person,
                        repeat=rep,
                        rate=rate,
                        n=len(y),
                        exposed=exposed.sum(),
                        before=100 * balanced_accuracy_score(y, result),
                        after=100 * balanced_accuracy_score(y, fixed),
                        repaired_differences=int((fixed != g.prediction).sum()),
                    )
                )
    d = pd.DataFrame(rows)
    d["inflation"] = d.before - d.after
    d.to_csv(out / "exposure.csv", index=False)
    a = d.groupby(["participant", "rate"]).inflation.mean()
    for rate in [5, 10, 20]:
        z = a.xs(rate, level="rate").values
        print(
            rate,
            z.mean(),
            np.quantile(
                np.random.default_rng(7070).choice(z, (10000, len(z))).mean(1),
                [0.025, 0.975],
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["kara", "ugr"])
    p.add_argument("base", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with threadpool_limits(1):
        evaluate((kara if a.dataset == "kara" else ugr)(a.base, []), a.results, a.out)


def summary(base):
    rows = []
    for ds in ["kara", "ugr"]:
        d = pd.read_csv(base / ds / "exposure.csv")
        for rate, g in d.groupby("rate"):
            grouped = g.groupby("participant")[["before", "after", "inflation"]].mean()
            v = grouped.inflation.to_numpy()
            lo, hi = np.quantile(
                np.random.default_rng(7070).choice(v, (10000, len(v))).mean(1),
                [0.025, 0.975],
            )
            per = g.groupby("repeat")[["exposed", "n"]].sum()
            if (
                not (per.exposed == np.rint(per.n * rate / 100)).all()
                or len(per) != 10
                or g.repaired_differences.any()
            ):
                raise ValueError("Replay")
            rows.append(
                dict(
                    dataset=g.dataset.iloc[0],
                    participants=len(v),
                    rate=rate,
                    exposed=int(per.exposed.iloc[0]),
                    trials=int(per.n.iloc[0]),
                    contaminated=grouped.before.mean(),
                    protected=grouped.after.mean(),
                    delta=v.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    return pd.DataFrame(rows)
