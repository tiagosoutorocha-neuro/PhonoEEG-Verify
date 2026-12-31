"""Offline verification by default. Explicit replay downloads the listed research inputs."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from .analysis import collect
from .controls import score
from .fetch import prepare, sha
from .followup import followup

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results" / "rq5"


def verify(folder=REFERENCE):
    folder = Path(folder)
    manifest = json.loads((folder / "checksums.json").read_text())
    for name, expected in manifest["files"].items():
        if sha(folder / name) != expected:
            raise ValueError("Changed RQ5 result " + name)
    for name, expected in manifest["rules"].items():
        b = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(b).hexdigest() != expected:
            raise ValueError("Changed protocol or audit core " + name)
    sm, by = score(folder)
    for data, name in [(sm, "summary.csv"), (by, "by_fault.csv")]:
        pd.testing.assert_frame_equal(
            data, pd.read_csv(folder / name), check_dtype=False, rtol=1e-10
        )
    return sm


def replay(cache, workers):
    verify()
    meta = json.loads((REFERENCE / "sources.json").read_text())
    print(
        "Verifying inputs and retrieving missing byte ranges. Cache:", cache, flush=True
    )
    prepare(cache, meta, workers)
    out = ROOT / "outputs" / "rq5" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    collect(cache, out, meta["osf_edf"])
    followup(cache, out)
    for p in sorted(REFERENCE.glob("*.csv")):
        pd.testing.assert_frame_equal(
            pd.read_csv(p), pd.read_csv(out / p.name), check_dtype=False, rtol=1e-10
        )
    print("All released tables reproduced.", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", nargs="?", choices=["check", "replay"], default="check")
    ap.add_argument("--workers", type=int, default=4, choices=[1, 2, 3, 4])
    ap.add_argument("--cache", type=Path, default=ROOT / "data_external" / "rq5_v1")
    ap.add_argument(
        "--academic-use",
        action="store_true",
        help="Confirm academic non-profit use under the Kara One terms",
    )
    a = ap.parse_args()
    if a.action == "check":
        s = verify()
        print(
            s[
                [
                    "dataset",
                    "participants",
                    "detected",
                    "faults",
                    "intact",
                    "false_alarms",
                    "abstained",
                    "exact",
                ]
            ].to_string(index=False)
        )
        print("RQ5 snapshot verified. No downloads or model fitting.")
    else:
        if not a.academic_use:
            ap.error(
                "Read docs/validation.md and confirm eligible use with --academic-use."
            )
        replay(a.cache.resolve(), a.workers)


if __name__ == "__main__":
    main()
