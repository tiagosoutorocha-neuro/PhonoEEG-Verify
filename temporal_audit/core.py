"""All coordinates are integer zero-based samples; intervals are half-open.
An exact epoch is provenance evidence, not proof of the physiological event time.
"""
from dataclasses import dataclass, asdict
import hashlib
import numpy as np


def digest_array(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def extract(signal, start, length, boundaries=()):
    if not isinstance(start, (int, np.integer)) or not isinstance(length, (int, np.integer)):
        raise ValueError("nonintegral sample coordinate")
    end = start + length
    if signal.ndim != 2 or length <= 0 or start < 0 or end > signal.shape[1]:
        raise ValueError("out_of_range")
    if any(start < b < end for b in boundaries):
        raise ValueError("boundary_crossing")
    return signal[:, start:end]


def locate_exact(signal, epoch, boundaries=()):
    """Scan one channel to shortlist possible origins; verify every sample/channel.
    Stop after two verified matches because a nonunique epoch is not identifiable.
    """
    if signal.ndim != 2 or epoch.ndim != 2 or signal.shape[0] != epoch.shape[0]:
        raise ValueError("shape_mismatch")
    if signal.dtype != epoch.dtype:
        raise ValueError("dtype_mismatch")
    n = epoch.shape[1]
    if n < 1 or n > signal.shape[1] or not np.isfinite(epoch).all():
        return []
    # Chunk to bound temporary allocation on long recordings.
    stop = signal.shape[1] - n + 1
    hits = []
    for lo in range(0, stop, 262144):
        hi = min(lo + 262144, stop)
        cand = lo + np.flatnonzero(signal[0, lo:hi] == epoch[0, 0])
        for i in cand:
            j = int(i)
            if any(j < b < j+n for b in boundaries):
                continue
            if np.array_equal(signal[:, j:j+n], epoch):
                hits.append(j)
                if len(hits) > 1:
                    return hits
    return hits


@dataclass(frozen=True)
class Evidence:
    status: str
    expected_start: int
    observed_start: int | None
    offset_samples: int | None
    reference_hash: str | None
    candidate_hash: str


def audit_epoch(signal, epoch, expected_start, boundaries=()):
    """Only a unique whole-signal match supports an inferred sample offset."""
    epoch = np.asarray(epoch)
    if epoch.ndim != 2:
        raise ValueError("shape_mismatch")
    candidate_hash = digest_array(epoch)
    try:
        ref = extract(signal, expected_start, epoch.shape[1], boundaries)
    except ValueError as exc:
        return Evidence(str(exc), expected_start, None, None, None, candidate_hash)
    matches = locate_exact(signal, epoch, boundaries)
    if not matches:
        return Evidence("unmatched", expected_start, None, None, digest_array(ref), candidate_hash)
    if len(matches) != 1:
        return Evidence("ambiguous", expected_start, None, None, digest_array(ref), candidate_hash)
    j = matches[0]
    return Evidence("agree" if j == expected_start else "shifted", expected_start, j,
                    j - expected_start, digest_array(ref), candidate_hash)


def evidence_dict(e):
    return asdict(e)
