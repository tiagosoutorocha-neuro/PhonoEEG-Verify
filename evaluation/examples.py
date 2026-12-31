"""Run offline examples with published derived coordinates or a synthetic reference."""

import argparse, subprocess, sys
from pathlib import Path
from phono_verify import intervals, check_clocks
from phono_review.__main__ import run
import pandas as pd


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    p = out / "synthetic"
    subprocess.run([sys.executable, "-m", "phono_review.demo", str(p)], check=True)
    reference = p / "reference.csv"
    reference.write_text(
        "id,verified_start,source,approved\nT02,300,synthetic acquisition log,yes\n"
    )
    run(
        p / "signal.npy",
        p / "epochs.npy",
        p / "events.csv",
        p / "audit",
        p / "boundaries.csv",
        500,
        reference,
        True,
    )
    idx = pd.read_csv("results/rq5_extended/kara_indices.csv")
    g = idx[(idx.participant == "MM20") & (idx["index"] == "speaking_inds")]
    checked = intervals(g[["position", "start", "stop"]])
    if checked.repeat.sum() != 80:
        raise ValueError("Repeat mismatch")
    checked.to_csv(out / "mm20_groups.csv", index=False)
    c = pd.read_csv("results/rq5_extended/cp_trials.csv").query(
        "session=='sub-01_ses-1'"
    )
    clocks = check_clocks(
        pd.DataFrame(dict(onset=c.onset_start / 500, sample=c.sample_start)), 500
    )
    clocks.to_csv(out / "cp_grid_comparison.csv", index=False)
    d = pd.read_csv("annotations/epochs.csv.gz")
    d.groupby("s").desvio_amostras.agg(
        epochs="size", shifted=lambda s: s.ne(0).sum(), maximum="max"
    ).to_csv(out / "mseeg_offsets.csv")
    print(p / "audit/report.html")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    main(ap.parse_args().out)
