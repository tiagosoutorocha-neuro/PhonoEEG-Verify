"""Coordinates here are zero-based, half-open. Convert EEGLAB indices on input."""

import hashlib
from collections import defaultdict

import numpy as np


def cut(x, start, end, boundaries=()):
    if start < 0 or end > x.shape[-1] or end <= start:
        raise ValueError("Out of range")
    if any(start < b < end for b in boundaries):
        raise ValueError("Boundary crossing")
    return x[..., start:end]


def check_marks(events):
    return (
        len(events) == 5 and np.isfinite(events).all() and np.all(np.diff(events) > 0)
    )


def locate(x, epoch):
    """Only one exact candidate can identify the origin of an observed epoch."""
    candidates = np.flatnonzero(x[0] == epoch[0, 0])
    hits = [
        int(i)
        for i in candidates
        if np.array_equal(x[:, i : i + epoch.shape[-1]], epoch)
    ]
    return hits[0] if len(hits) == 1 else None


def duplicates(x):
    groups = defaultdict(list)
    for j, a in enumerate(x):
        groups[hashlib.sha256(a.tobytes()).hexdigest()].append(j)
    return [u for u in groups.values() if len(u) > 1]
