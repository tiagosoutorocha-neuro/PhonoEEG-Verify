"""Offline release checks with no external data or network calls."""

from pathlib import Path
import hashlib, json
import pandas as pd
from .decoding import metrics, effects

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/final"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify():
    manifest = json.loads((BASE / "checksums.json").read_text())
    for path, digest in manifest.items():
        require(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path)
    a = pd.read_csv(ROOT / "annotations/epochs.csv.gz")
    require(
        len(a) == a.hash_mat.nunique() == 3393 and a.desvio_amostras.ne(0).sum() == 944,
        "epoch map",
    )
    for name, n, people in [("kara", 156, 6), ("ugr", 300, 15)]:
        p = BASE / name
        d = pd.read_csv(p / "predictions.csv")
        require(len(d) == n * 17 * 3 and d.participant.nunique() == people, "cohort")
        require(
            not d.duplicated(["participant", "trial", "condition", "model"]).any(),
            "duplicate",
        )
        require(
            d.groupby(["participant", "trial"]).fold.nunique().eq(1).all(), "pairing"
        )
        require(
            d.groupby(["participant", "trial"]).truth.nunique().eq(1).all(),
            "held-out labels",
        )
        require(
            not d.loc[
                ~d.condition.str.startswith(("copies", "combined")), "exposed"
            ].any(),
            "unexpected leakage",
        )
        scores = metrics(d)
        for label, expected in [
            ("participant_metrics", scores),
            ("paired_effects", effects(scores)),
        ]:
            pd.testing.assert_frame_equal(
                pd.read_csv(p / (label + ".csv")),
                expected,
                check_dtype=False,
                atol=1e-8,
            )
        audit = pd.read_csv(p / "intervention.csv")
        require(
            audit.copied.eq(audit.flagged_test).all()
            and audit.repaired_conflicts.eq(0).all(),
            "repair",
        )
        print(name, people, "eligible participants,", n, "distinct test trials")
    from .exposure import summary

    pd.testing.assert_frame_equal(
        summary(BASE), pd.read_csv(BASE / "exposure_summary.csv"), atol=1e-8
    )
    ranges = pd.read_csv(BASE / "ugr/ranges.csv")
    require(
        ranges.sha256.nunique() == 300
        and ranges.groupby("participant").size().eq(20).all(),
        "UGR windows",
    )
    b = pd.read_csv(BASE / "cost/benchmark_runs.csv")
    require(len(b) == 108 and b.equivalent.all() and b.seconds.gt(0).all(), "benchmark")
    require(
        b.groupby(["workload", "tier", "method", "workers"]).size().eq(3).all(),
        "benchmark repeats",
    )
    print("Extended decoding, benchmark and epoch map verified.")


if __name__ == "__main__":
    verify()
