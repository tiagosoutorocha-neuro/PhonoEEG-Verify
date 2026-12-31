"""Freeze the RQ2.3 comparison after verifying both completed prediction archives."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phono.analysis import stats
from . import robustness as historical
from .refit import EXTRA, LOCAL, read_local
from .snapshot import ROOT, REFERENCE, SUBJECTS, digest, require

FINAL = ROOT / "results" / "rq23_final"
LOCAL_RUN = "20261230-192354-285304"
BASE = historical.BASE
METHODS = tuple(historical.METHODS.values()) + tuple(m for m in EXTRA if m != BASE)
FILES = ("by_subject.csv", "summary.csv", "contrasts.csv")


def compare(a, b):
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True),
                                  rtol=1e-10, atol=1e-12)


def compare_sorted(a, b):
    compare(a.sort_values(["s", "method"]), b.sort_values(["s", "method"]))


def contrasts(by):
    """Paired comparisons used in the interpretation. All intervals are unadjusted."""
    rows = []
    for method, comparator, metric in [
        ("Alpha + beta", BASE, "BA"),
        ("Alpha + beta", "8-13 Hz / linear SVM", "BA"),
        ("Alpha + beta", "13-30 Hz / linear SVM", "BA"),
        ("Power + coherency", "Regional power", "BA"),
        ("Log-Euclidean MDM", BASE, "AUC"),
    ]:
        x = by.pivot(index="s", columns="method", values=metric)
        delta = (x[method] - x[comparator]).to_numpy()
        r = stats(delta)
        rows.append(dict(method=method, comparator=comparator, metric=metric,
                         mean=r["mean"], lo=r["lo"], hi=r["hi"],
                         improved=int((delta > 1e-12).sum()),
                         tied=int((abs(delta) <= 1e-12).sum()),
                         worsened=int((delta < -1e-12).sum())))
    return pd.DataFrame(rows)


def validate(by):
    """Check the frozen comparison and retain the exact original reference."""
    old, _ = historical.load()
    require(len(METHODS) == len(set(METHODS)) == 22, "Unexpected method inventory")
    require(len(by) == 220 and set(by.method) == set(METHODS), "Incomplete RQ2.3")
    require(not by.duplicated(["s", "method"]).any(), "Repeated participant/method")
    require((by[historical.COUNTS].sum(axis=1) == by.epochs).all(), "Invalid confusion counts")
    require((by[historical.COUNTS] >= 0).all().all(), "Negative counts")
    require(((by.TP + by.FN) * 2 == by.epochs).all(), "Unbalanced test labels")
    require(np.isfinite(by[historical.METRICS]).all().all(), "Nonfinite metric")
    for k in ["BA", "sensitivity", "specificity", "AUC"]:
        require(by[k].between(0, 1).all(), f"Invalid {k}")
    require(by.MCC.between(-1, 1).all(), "Invalid MCC")
    np.testing.assert_allclose(by.BA, (by.sensitivity + by.specificity)/2, atol=1e-12)
    compare_sorted(by[by.method.isin(old.method)], old)
    for method, g in by.groupby("method"):
        g = g.sort_values("s")
        ref = old[old.method == BASE].sort_values("s")
        np.testing.assert_array_equal(g.s, ref.s)
        np.testing.assert_array_equal(g.epochs, ref.epochs)
        np.testing.assert_allclose(g.delta_BA, g.BA.to_numpy()-ref.BA.to_numpy(), atol=1e-12)
    return historical.summarize(by), contrasts(by)


def load_final(folder=FINAL):
    folder = Path(folder)
    info = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    require(info["continuous_run"] == historical.RUN.name and info["refit_run"] == LOCAL_RUN,
            "Unexpected run identity")
    require(set(info["files"]) == set(FILES), "Missing consolidated files")
    require(info["archived_manifest"] == digest(historical.ARCHIVE/"manifest.json"),
            "Archived manifest differs")
    require(info["reference_manifest"] == digest(REFERENCE/"manifest.json"),
            "MSEEG manifest differs")
    for name in FILES:
        require(digest(folder/name) == info["files"][name], f"Checksum mismatch: {name}")
    by, summary, paired = (pd.read_csv(folder/name) for name in FILES)
    s, p = validate(by)
    compare(s, summary)
    compare(p, paired)
    return by, summary, paired


def rebuild(continuous, local, out):
    """Rebuild the frozen comparison from the two actual prediction sets."""
    continuous, local, out = map(Path, (continuous, local, out))
    require(not out.exists(), "Choose a new output directory")
    require(continuous.name == historical.RUN.name and local.name == LOCAL_RUN,
            "Use the two runs recorded for this release")
    read_local(local)
    checked = json.loads((local/"complete.json").read_text(encoding="utf-8"))["files"]
    for name, value in checked.items():
        p = local/name
        require(p.resolve().is_relative_to(local.resolve()) and p.is_file() and digest(p) == value,
                f"Local checkpoint mismatch: {name}")
    old, _ = historical.load()
    # Re-evaluate the archived trial predictions and verify the recorded splits.
    rebuilt_old = pd.concat([historical.archived(continuous, s) for s in SUBJECTS],
                            ignore_index=True)
    compare_sorted(rebuilt_old, old)
    local_rows = []
    max_score_difference = 0.0
    for s in SUBJECTS:
        r = historical.trials(continuous, s)
        pred = pd.read_csv(local/f"S{s}_predictions.csv.gz")
        require(set(pred.method) == set(EXTRA), "Missing local methods")
        result = historical.evaluate(pred, r)
        compare_sorted(result, pd.read_csv(local/f"S{s}_metrics.csv"))
        local_rows.append(result)
        a = pred[pred.method == BASE]
        b = historical.read_file(continuous, s, "V1/predictions.csv.gz").query(
            "version=='V1' and fold_set=='base' and regime=='cross' and feature=='OAS' and model=='linear'")
        j = a.merge(b, on=historical.KEYS, how="outer", validate="one_to_one")
        require(len(j) == len(r) and j.pred_x.eq(j.pred_y).all(), f"Reference labels differ S{s}")
        np.testing.assert_array_equal(j.score_x, j.score_y)
        max_score_difference = max(max_score_difference, float(abs(j.score_x-j.score_y).max()))
    new = pd.concat(local_rows, ignore_index=True)
    compare_sorted(new, pd.read_csv(local/"by_subject.csv"))
    compare_sorted(new[new.method == BASE], old[old.method == BASE])
    by = pd.concat([old, new[new.method != BASE]], ignore_index=True)
    sm, paired = validate(by)
    out.mkdir(parents=True)
    for name, df in zip(FILES, (by, sm, paired)):
        df.to_csv(out/name, index=False, lineterminator="\n")
    meta = dict(continuous_run=continuous.name, refit_run=local.name,
                archived_manifest=digest(historical.ARCHIVE/"manifest.json"),
                reference_manifest=digest(REFERENCE/"manifest.json"),
                local_manifest=digest(local/"complete.json"),
                checked_local_files=checked, baseline_label_matches=764,
                baseline_max_score_difference=max_score_difference,
                participants=10, epochs_per_method=764, configurations=22,
                files={name:digest(out/name) for name in FILES})
    (out/"manifest.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    load_final(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continuous", type=Path, default=historical.RUN)
    parser.add_argument("--local", type=Path, default=LOCAL/LOCAL_RUN)
    parser.add_argument("--rebuild", type=Path)
    args = parser.parse_args()
    if args.rebuild:
        rebuild(args.continuous, args.local, args.rebuild)
    by, sm, paired = load_final(args.rebuild or FINAL)
    print(sm.pivot(index="method", columns="metric", values="mean").sort_values("BA", ascending=False).round(5))
    delta = sm.query("metric == 'delta_BA' and method != @BASE")
    print(f"Verified {len(by)} participant-method rows; {len(delta)} contrasts; "
          f"{((delta.lo <= 0) & (delta.hi >= 0)).sum()} intervals include zero.")


if __name__ == "__main__":
    main()
