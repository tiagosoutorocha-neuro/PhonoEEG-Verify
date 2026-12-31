"""Reusable, read-only analysis primitives. All sample ranges are [start, stop)."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from temporal_audit.core import audit_epoch, evidence_dict
from temporal_audit.checksums import hash_file

ADVICE = {
    "agree": "Unique match at the requested start. Independently verify the event clock.",
    "shifted": "Review the signed offset against acquisition logs and concatenation boundaries.",
    "ambiguous": "Keep all copies in one split. Do not choose an origin without independent evidence.",
    "unmatched": "Compare preprocessing, missing values, units, channel order and representation.",
    "boundary_crossing": "Quarantine this window and check concatenation boundaries.",
    "out_of_range": "Check index base, sampling rate and recording length.",
    "length_mismatch": "Inspect the export length and inclusive endpoints before localizing.",
    "nonfinite": "Inspect missing samples. Do not infer an offset from a damaged window.",
}


def _integer(v):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise ValueError("Integer sample coordinate required")
    return int(v)


def check_epoch(signal, epoch, start, boundaries=(), expected_length=None):
    """Require shape and scale compatibility. An offset is observed minus requested."""
    x = np.asarray(signal)
    z = np.asarray(epoch)
    start = _integer(start)
    if (
        x.ndim != 2
        or z.ndim != 2
        or x.shape[0] != z.shape[0]
        or min(*x.shape, *z.shape) < 1
    ):
        raise ValueError("Expected matching, nonempty channels x samples arrays")
    if x.dtype != z.dtype or x.dtype.kind not in "fiu":
        raise ValueError("Use the same numeric dtype, units and channel order")
    b = tuple(_integer(k) for k in boundaries)
    if any(k < 0 or k > x.shape[1] for k in b):
        raise ValueError("Invalid boundary")
    if expected_length is not None and _integer(expected_length) <= 0:
        raise ValueError("Invalid expected length")
    status = (
        "length_mismatch"
        if expected_length is not None and z.shape[1] != expected_length
        else ("nonfinite" if not np.isfinite(z).all() else None)
    )
    if status:
        d = dict(
            status=status,
            expected_start=start,
            observed_start=None,
            offset_samples=None,
            reference_hash=None,
            candidate_hash=None,
        )
    else:
        d = evidence_dict(audit_epoch(x, z, start, b))
    return {**d, "next_check": ADVICE[d["status"]]}


def _coords(a):
    x = pd.to_numeric(a, errors="raise").to_numpy()
    if (
        x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
        or np.any(x != np.floor(x))
        or np.any(np.abs(x.astype(float)) > 2**53)
    ):
        raise ValueError("Invalid sample coordinate")
    return x.astype("int64")


def intervals(data, n_samples=None):
    """One recording per call. Assign transitive overlap groups in O(n log n)."""
    a = pd.DataFrame(data).copy().reset_index(drop=True)
    if not {"start", "stop"} <= set(a) or not len(a):
        raise ValueError("Need start, stop rows")
    if n_samples is not None and _integer(n_samples) < 1:
        raise ValueError("Invalid recording length")
    start = _coords(a.start)
    stop = _coords(a.stop)
    a["start"] = start
    a["stop"] = stop
    valid = (start >= 0) & (start < stop)
    if n_samples is not None:
        valid &= stop <= n_samples
    groups = np.full(len(start), -1)
    high = -1
    gid = -1
    for i in np.argsort(start, kind="stable"):
        if not valid[i]:
            continue
        if start[i] >= high:
            gid += 1
        groups[i] = gid
        high = max(high, stop[i])
    a["in_bounds"] = valid
    a["repeat"] = a.duplicated(["start", "stop"])
    a["reversal"] = a.start.diff().lt(0)
    a["source_group"] = groups
    a["overlap"] = valid & a.source_group.duplicated(keep=False)
    if "split" in a:
        if a.split.isna().any():
            raise ValueError("Missing split")
        a["split_conflict"] = valid & (
            a.groupby("source_group").split.transform("nunique") > 1
        )
    return a


def check_clocks(events, fs, n_samples=None):
    """Compare event seconds and zero-based samples on the acquisition grid."""
    d = pd.DataFrame(events).copy()
    if (
        not np.isfinite(fs)
        or fs <= 0
        or not {"onset", "sample"} <= set(d)
        or not len(d)
    ):
        raise ValueError("Need onset, sample and a valid sampling rate")
    x = d.onset.to_numpy(float) * fs
    y = _coords(d["sample"])
    if not np.isfinite(x).all():
        raise ValueError("Invalid onset")
    d["error_samples"] = y - x
    d["conflict"] = np.abs(y - x) > 0.5 + 1e-8
    if n_samples is not None:
        if _integer(n_samples) < 1:
            raise ValueError("Invalid length")
        d["onset_outside"] = (x < 0) | (x >= n_samples)
        d["sample_outside"] = (y < 0) | (y >= n_samples)
    return d


def audit_files(signal, epochs, events, out, boundaries=None, fs=None):
    """Write a fresh evidence directory. Never overwrite an earlier run."""
    x = np.load(signal, mmap_mode="r", allow_pickle=False)
    z = np.load(epochs, mmap_mode="r", allow_pickle=False)
    d = pd.read_csv(events, dtype={"id": str})
    if (
        z.ndim != 3
        or x.ndim != 2
        or not len(d)
        or not {"id", "epoch_index", "expected_start"} <= set(d)
    ):
        raise ValueError("See docs/tool.md for data layout")
    if d.id.isna().any() or d.id.duplicated().any() or d.id.str.strip().eq("").any():
        raise ValueError("Invalid trial ID")
    for key in ["epoch_index", "expected_start", "expected_length"]:
        if key in d:
            d[key] = _coords(d[key])
    if sorted(d.epoch_index.tolist()) != list(range(len(z))):
        raise ValueError("One row per epoch required")
    b = (
        []
        if boundaries is None
        else _coords(pd.read_csv(boundaries).boundary_sample).tolist()
    )
    if "onset" in d and fs is None:
        raise ValueError("Supply --fs to check onsets")
    if "onset" in d:
        d = check_clocks(d.assign(sample=d.expected_start), fs, x.shape[1])
    checks = [
        check_epoch(
            x,
            z[r.epoch_index],
            r.expected_start,
            b,
            getattr(r, "expected_length", None),
        )
        for r in d.itertuples()
    ]
    table = pd.DataFrame(checks)
    d["start"] = table.observed_start.fillna(d.expected_start).astype("int64")
    d["stop"] = d.start + z.shape[-1]
    d["origin_basis"] = np.where(
        table.observed_start.isna(), "declared_only", "verified"
    )
    d = intervals(d, x.shape[1])
    response = d.join(table.drop(columns="expected_start"))
    summary = dict(
        epochs=len(d),
        states=table.status.value_counts().to_dict(),
        provisional_origins=int(table.observed_start.isna().sum()),
        fs=fs,
        split_conflict_rows=int(d.split_conflict.sum()) if "split" in d else None,
        clock_conflicts=int(d.conflict.sum()) if "onset" in d else None,
        inputs={
            k: hash_file(Path(p))
            for k, p in dict(
                signal=signal, epochs=epochs, events=events, boundaries=boundaries
            ).items()
            if p is not None
        },
    )
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    response.to_csv(out / "evidence.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
