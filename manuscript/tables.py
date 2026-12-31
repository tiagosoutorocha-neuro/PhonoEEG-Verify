"""Recreate the twelve estimates reported in the MSEEG analysis."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from .figures import Data
from .snapshot import REFERENCE, ROOT, SUBJECTS, require


def listening_difference(data):
    rows = data.by.query("regime == 'block' and model == 'linear'")
    wide = rows.pivot(index="s", columns="feature", values="BA")
    values = (wide.causal_listen - wide.causal_precue).to_numpy()
    require(len(values) == 10 and np.isfinite(values).all(), "Missing phase comparisons")
    means = np.random.default_rng(31031).choice(values, (20000, len(values))).mean(1)
    return dict(n=len(values), mean=values.mean(), lo=np.quantile(means, .025), hi=np.quantile(means, .975))


def summarize(data):
    results = []

    def add(rq, label, row, unit="pp", p=None):
        results.append(dict(question=rq, estimate=label, unit=unit, participants=int(row["n"]),
                            value=100 * row["mean"], ci_low=100 * row["lo"], ci_high=100 * row["hi"], p=p))

    add("RQ1", "Reconstructed minus original, 714 common epochs", data.contrast("OAS minus V0_common", True))
    add("RQ1", "Random split minus held-out block", data.random_block())
    add("RQ1", "Mixed minus independent evaluation", data.contrast("OAS_linear_mixing"))
    add("RQ2", "Held-out block", data.get("block"), "%")
    add("RQ2", "Held-out block and vowel", data.get("cross"), "%", data.tail["p"])
    add("RQ2", "Seen minus unseen vowel, equal training size", data.contrast("OAS_linear_vowel_cost"))
    add("RQ3", "EEG and metadata minus metadata alone", data.contrast("OAS+metadata minus metadata"))
    add("RQ3", "Listening minus pre-cue, causal filter, held-out block", listening_difference(data))
    add("RQ3", "Listening to imagery, held-out block and vowel", data.get("cross", "causal_listen_to_imagine"), "%")
    add("RQ4", "Held-out block and tone", data.get("G3"), "%")
    add("RQ4", "Held-out block, vowel and tone", data.get("G4"), "%")
    add("RQ4", "G2 minus G4", data.contrast("G2-G4"))
    return pd.DataFrame(results)


def check(data):
    primary = data.by.query("regime=='cross' and feature=='OAS' and model=='linear'")
    counts = data.subject
    require(tuple(counts.s) == tuple(sorted(primary.s)) == tuple(data.paired.s) == SUBJECTS,
            "Participant sets differ")
    require((counts.total == counts.concordant + counts.shifted).all() and
            (counts.total.sum(), counts.concordant.sum(), counts.shifted.sum()) == (3393, 2449, 944),
            "Audit totals differ")
    require(primary.n_test.sum() == 764 and data.paired.common_targets.sum() == 714,
            "Unexpected sample sizes")
    np.testing.assert_allclose([data.paired.difference.mean(), primary.BA.mean(), data.tail["p"]],
                               [data.contrast("OAS minus V0_common", True)["mean"],
                                data.get("cross")["mean"], .203125], atol=1e-12)
    results = summarize(data)
    require(len(results) == 12 and results.participants.eq(10).all(), "Incomplete estimates")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=REFERENCE)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/manuscript/estimates.csv")
    parser.add_argument("--check", action="store_true", help="Verify the snapshot without exporting files")
    args = parser.parse_args()
    table = check(Data(args.inputs))
    if args.check:
        if args.inputs.resolve() == REFERENCE.resolve():
            expected = pd.read_csv(ROOT / "results/estimates.csv")
            pd.testing.assert_frame_equal(table, expected, rtol=1e-12, atol=1e-12)
        print("Verified 3,393 epochs, 764 focal epochs, 714 matched epochs and 12 estimates.")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
        print(args.out)
