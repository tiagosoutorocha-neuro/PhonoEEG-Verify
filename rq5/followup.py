"""Exploratory checks triggered by nonmonotonic Kara One speaking indices."""

import numpy as np
from scipy.io import loadmat

from .controls import write
from .events import digest


def audit_intervals(values):
    # Input uses the original MATLAB convention, with both ends included.
    v = np.asarray(list(values), dtype=np.int64).reshape(-1, 2)
    rows = []
    for i, (l, r) in enumerate(v):
        prev = v[:i]
        same = np.flatnonzero((prev == [l, r]).all(axis=1))
        overlaps = np.flatnonzero((prev[:, 0] <= r) & (prev[:, 1] >= l))
        rows.append(
            dict(
                position=i + 1,
                left=l,
                right=r,
                length=r - l + 1,
                previous_identical=same[0] + 1 if len(same) else None,
                previous_overlaps=len(overlaps),
                backwards=int(i > 0 and l < v[i - 1, 0]),
            )
        )
    return rows


def followup(base, out):
    rows = []
    for s in ["MM15", "MM20"]:
        folder = base / (s + "full")
        m = loadmat(folder / "epoch_inds.mat", simplify_cells=True)

        h = loadmat(next(folder.glob("*.set")), simplify_cells=True)["EEG"]
        sig = np.memmap(
            next(folder.glob("*.fdt")),
            mode="r",
            dtype="<f4",
            shape=(h["pnts"], h["nbchan"]),
        )
        z = (
            loadmat(folder / "epoch_data.mat", simplify_cells=True)["epoch_data"]
            if (folder / "epoch_data.mat").is_file()
            else {}
        )
        for key, label in [
            ("speaking_inds", "paired"),
            ("thinking_inds", "thinking"),
            ("clearing_inds", "clearing"),
        ]:
            seen = {}
            slices = {}
            for i, row in enumerate(audit_intervals(m[key])):
                phase = ["stimuli", "speaking"][i % 2] if label == "paired" else label
                trial = i // 2 if label == "paired" else i
                if 1 <= row["left"] <= row["right"] <= len(sig):
                    y = sig[int(row["left"]) - 1 : int(row["right"])]
                    code = (y.shape, digest(y.tobytes()))
                    row.update(
                        prior_same_fdt=slices.get(code),
                        fdt_constant=int(y.min() == y.max()),
                        in_bounds=1,
                    )
                    slices.setdefault(code, i + 1)
                else:
                    row.update(in_bounds=0)
                values = z.get(phase + "_mats", [])
                x = values[trial] if trial < len(values) else None
                if x is not None and x.ndim == 2:
                    code = (x.shape, x.dtype.str, digest(x.tobytes()))
                    row.update(
                        export_samples=x.shape[1],
                        length_agreement=int(x.shape[1] == row["length"]),
                        prior_same_export=seen.get(code),
                        constant=int(x.min() == x.max()),
                    )
                    seen.setdefault(code, i + 1)
                rows.append(
                    dict(participant=s, index=key, trial=trial + 1, phase=phase, **row)
                )
    write(rows, out / "kara_followup.csv")
