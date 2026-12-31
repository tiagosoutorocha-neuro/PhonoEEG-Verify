"""Rebuild the MSEEG paper inputs from a completed run and independent audit."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results" / "mseeg"
SUBJECTS = (1, 2, 3, 4, 5, 7, 8, 9, 10, 11)
COPIES = {
    "continuous_V1_summary.csv": "V1/summary.csv",
    "continuous_V1_by_subject.csv": "V1/by_subject.csv",
    "continuous_V1_differences.csv": "V1/differences.csv",
    "continuous_V1paired_differences.csv": "V1paired/differences.csv",
    "continuous_V1_tail.json": "V1/tail.json",
}
FILES = set(COPIES) | {"audit_subjects.csv", "matched_correction.csv", "study_info.json"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_snapshot(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    require(set(manifest["files"]) == FILES, "Incomplete input manifest")
    for name in FILES:
        require(digest(root / name) == manifest["files"][name], f"Input hash mismatch for {name}")


def prepare(run, audit, out):
    run, audit, out = map(Path, (run, audit, out))
    require(not out.exists(), "Choose a new destination. Existing snapshots are preserved.")
    inputs = {}

    def read_csv(file, key, checksum=None):
        inputs[key] = digest(file)
        if checksum is not None:
            require(inputs[key] == checksum, f"Checkpoint mismatch for {key}")
        return pd.read_csv(file)

    alignments, quality = [], []
    for subject in SUBJECTS:
        folder = run / f"S{subject}"
        files = json.loads((folder / "done.json").read_text(encoding="utf-8"))["files"]
        for name, rows in [("alignment.csv", alignments), ("V1/qc.csv", quality)]:
            df = read_csv(folder / name, f"S{subject}/{name}", files[name])
            if "s" in df:
                require(df.s.eq(subject).all(), f"Subject mismatch in {folder / name}")
            rows.append(df.assign(s=subject))
    alignment = pd.concat(alignments, ignore_index=True)
    qc = pd.concat(quality, ignore_index=True)
    raw = read_csv(audit / "mseeg_independent_raw.csv", "audit/mseeg_independent_raw.csv")
    cols = ["s", "idx_mat"]
    both = raw.merge(alignment, on=cols, validate="one_to_one", suffixes=("_raw", "_run"))
    require(len(both) == len(raw) == len(alignment) == 3393, "Incomplete epoch inventory")
    require(both.original_hash_verified.eq(True).all() and both.corrected_hash_verified.eq(True).all(),
            "One or more content checks failed")
    shifted = both.offset.ne(0)
    require(both.event_latency.eq(both.go0 + 1).all() and
            both.urevent_latency.eq(both.original0 + 100).all() and
            both.offset.eq(both.delta).all() and
            both.offset.eq(both.event_latency - both.urevent_latency).all() and
            both.boundaries_before_raw.eq(both.boundaries_before_run).all() and
            shifted.eq(both.boundaries_before_raw.gt(0)).all() and
            both.loc[shifted, "offset_minus_floor_boundary"].eq(0).all() and
            both.loc[shifted, "offset"].eq(np.floor(both.loc[shifted, "last_boundary_latency"])).all()
            and both.state.eq("recoverable").eq(shifted).all(), "Timing evidence is inconsistent")
    by = both.groupby("s").agg(total=("idx_mat", "size"),
                               shifted=("offset", lambda x: x.ne(0).sum()),
                               offset_samples=("offset", "max"),
                               boundary_sample=("last_boundary_latency", "max")).reset_index()
    by["concordant"] = by.total - by.shifted
    by["offset_minutes"] = by.offset_samples / 500 / 60
    matched = read_csv(run / "V1paired/contrasts.csv", "V1paired/contrasts.csv")
    matched = matched.query("contrast == 'OAS minus V0_common'").sort_values("s")
    matched = matched.rename(columns={"left": "reconstructed", "right": "original"}).drop(columns="contrast")
    require(tuple(matched.s) == SUBJECTS and matched.common_targets.sum() == 714 and
            np.allclose(matched.reconstructed - matched.original, matched.difference),
            "The matched comparison does not cover the expected targets")
    bf = alignment[alignment.inicial.isin(["b", "f"]) & alignment.v.isin([1, 3])]
    tested = qc[cols].merge(bf, on=cols, validate="one_to_one")
    require(len(tested) == len(qc) == 764 and shifted.sum() == 944, "Unexpected analysis sample")
    info = dict(continuous_run=run.name, participants=len(by), audited=len(raw),
                concordant=int(by.concordant.sum()), divergent=int(shifted.sum()),
                candidate_bf=len(bf), candidate_bf_divergent=int(bf.delta.ne(0).sum()),
                paired_bf=len(tested), paired_bf_reconstructed=int(tested.delta.ne(0).sum()),
                matched_bf=int(matched.common_targets.sum()), raw_verified=len(raw),
                corrected_verified=len(raw), sentinels=int(raw.whole_record_sentinel.isin(["agree", "shifted"]).sum()),
                unit_confirmed=bool(qc.unit_confirmed_uv.eq(True).all()), sampling_rate=500,
                eeg_channels=62, analysis_channels=32)
    require(not info["unit_confirmed"] and info["sentinels"] == 35,
            "This report requires the documented reference audit")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir()
        for name, source in COPIES.items():
            shutil.copyfile(run / source, stage / name)
            inputs[source] = digest(run / source)
        by.to_csv(stage / "audit_subjects.csv", index=False, lineterminator="\n")
        matched.to_csv(stage / "matched_correction.csv", index=False, lineterminator="\n")
        (stage / "study_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8", newline="\n")
        manifest = dict(dataset="MSEEG v1", doi="10.5281/zenodo.10797879",
                        inputs=inputs, files={n: digest(stage / n) for n in sorted(FILES)})
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")
        verify_snapshot(stage)
        stage.rename(out)
    print(f"Checked {len(raw):,} epochs and saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continuous", type=Path, default=ROOT / "outputs/continuous/0e52350bbf8d5025")
    parser.add_argument("--audit", type=Path, default=ROOT / "outputs/temporal_audit")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.continuous, args.audit, args.out)
