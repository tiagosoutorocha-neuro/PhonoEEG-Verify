"""EEGLAB adapter for MSEEG v1. No subject supplies another person's timing."""

import hashlib
import itertools
import re
import zipfile
from collections import defaultdict

import numpy as np
import openpyxl
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfilt

from .acquire import DATA, check
from .decoding import CH32, CH62
from .events import check_marks, cut


def labels():
    with zipfile.ZipFile(check("code.zip")) as z:
        text = z.read("preprocessing code/label_raw_data.m").decode("latin1")

    def read(kind):
        return {
            int(code): int(num)
            for num, row in re.findall(
                r"mark_list_" + kind + r"_(\d) = \[(.*?)\];", text
            )
            for code in row.split()
        }

    v, t = read("vowel"), read("tone")
    w = openpyxl.load_workbook(check("stimuli_encoder.xlsx"), data_only=True)
    l = {
        k: str(n).lower()
        for n, *keys in w["Sheet1"].values
        if n and n != "Tone"
        for k in keys
        if k
    }
    if (
        set(l) - set(v) != {191}
        or len(v) != 70
        or set(v) != set(t)
        or set(t) != {k for _, k, _ in w["Sheet2"].values}
    ):
        raise ValueError("Stimulus dictionary differs from MSEEG v1")
    return {k: (v[k], t[k], l[k]) for k in v}


def header(s):
    f = loadmat(check(f"S{s}.set"), simplify_cells=True, uint16_codec="latin1")
    f = f.get("EEG", f)
    names = [str(c["labels"]).upper() for c in f["chanlocs"]]
    if f["srate"] != 500 or f["nbchan"] != 62 or names != CH62:
        raise ValueError(f"S{s}: verify channel order or rate")
    return f


def signal(s, f):
    d = np.memmap(check(f"S{s}.fdt"), mode="r", dtype="<f4").reshape(-1, 62).T
    if d.shape[1] != f["pnts"]:
        raise ValueError("Header vs FDT length")
    return d


def groups(f, lab):
    marks = []
    bounds = []
    for j, e in enumerate(f["event"]):
        k = str(e["type"]).strip()
        if k.lower() == "boundary":
            bounds.append(int(np.floor(float(e["latency"]))))
            marks.append((None, j, e))
        elif k.isnumeric() and int(k) in lab:
            marks.append((int(k), j, e))
    return sorted(bounds), [
        (k, list(g))
        for k, g in itertools.groupby(marks, lambda w: w[0])
        if k is not None
    ]


def phase_values(group, f):
    e = [x[2] for x in group]
    if len(e) != 5:
        raise ValueError("phase count")
    pointers = [float(z["urevent"]) for z in e]
    if not all(u.is_integer() and 1 <= u <= len(f["urevent"]) for u in pointers):
        raise ValueError("pointer")
    old = [f["urevent"][int(u) - 1] for u in pointers]
    if any(str(z["type"]) != str(u["type"]) for z, u in zip(e, old)):
        raise ValueError("code conflict")
    a, b = [np.array([float(z["latency"]) for z in seq]) for seq in (e, old)]
    if (
        not check_marks(a)
        or not check_marks(b)
        or not np.array_equal(a, a.round())
        or not np.array_equal(b, b.round())
    ):
        raise ValueError("ambiguous time")
    if len(set(a - b)) != 1 or not (a[2] - a[1] > 700 and min(np.diff(a)[2:]) > 1250):
        raise ValueError("phase intervals")
    return a.astype(int), b.astype(int)


def audit(s, q, out):
    """Link by exact MAT hash, reject ambiguity and never infer block from row number."""
    lab = labels()
    f = header(s)
    x = signal(s, f)
    bounds, groups0 = groups(f, lab)
    data = np.load(DATA / f"S{s}.npy", mmap_mode="r")
    match = {r.hash_mat: r for r in q.itertuples()}
    rows = []
    seen = defaultdict(list)
    events = []
    for code, g in groups0:
        item = dict(code=code, event_index0=g[0][1], count=len(g), status="unmatched")
        events.append(item)
        try:
            a, b = phase_values(g, f)
            if any(a[0] - 1 < z < a[-1] - 1 for z in bounds):
                raise ValueError("boundary in phases")
            u, go = int(b[2]), int(a[2])
            orig = cut(x, u - 100, u + 1000, bounds)
            curr = cut(x, go - 100, go + 1000, bounds)
            k = hashlib.sha256(orig.tobytes()).hexdigest()
            if k not in match:
                continue
            r = match[k]
            item["idx_mat"] = r.idx_mat
            if (r.v, r.tom, str(r.silaba).lower()) != lab[code] or code != r.codigo:
                raise ValueError("label conflict")
            if not np.array_equal(orig, data[r.idx_mat]):
                raise ValueError("source mismatch")
            if not np.isfinite(curr).all():
                raise ValueError("nonfinite")
            if not np.array_equal(curr, x[:, np.arange(go - 100, go + 1000)]):
                raise ValueError("cross-check failed")
            same = np.array_equal(orig, curr)
            if same != (go == u):
                raise ValueError("ambiguous identity")
            row = dict(
                idx_mat=r.idx_mat,
                event0=g[2][1],
                urevent1=int(g[2][2]["urevent"]),
                code=code,
                start0=go - 100,
                end0=go + 1000,
                original0=u - 100,
                delta=go - u,
                ms=2 * (go - u),
                cue0=int(a[1] - 1),
                go0=go - 1,
                rest0=int(a[0] - 1),
                next0=int(a[3] - 1),
                state="agree" if same else "recoverable",
                error=float(abs(orig - curr).max()),
                corrected_sha=hashlib.sha256(curr.tobytes()).hexdigest(),
                boundaries_before=int(np.searchsorted(bounds, go - 1)),
            )
            seen[r.idx_mat].append(row)
            item["status"] = row["state"]
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            item["status"] = str(exc)
    for k in q.idx_mat:
        rows.append(
            seen[k][0]
            if len(seen[k]) == 1
            else dict(idx_mat=k, state="ambiguous_or_unmatched")
        )
    z = q.merge(pd.DataFrame(rows), on="idx_mat", validate="one_to_one").sort_values(
        ["bloco", "pos"]
    )
    ok = z.state.isin(["agree", "recoverable"])
    if ok.any():
        if (
            not z.loc[ok, "go0"].is_monotonic_increasing
            or z.loc[ok, "corrected_sha"].duplicated().any()
        ):
            raise ValueError("Review order or duplicate epochs")
        z["elapsed"] = (z.cue0 - z.groupby("bloco").cue0.transform("min")) / 500
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(events).to_csv(out / "event_inventory.csv", index=False)
    z.to_csv(out / "alignment.csv", index=False)
    return z, x, bounds


def temporal(x, r, bounds, causal):
    """400 ms windows from an unbroken 3 s pre-cue warm-up. No look-ahead."""
    idx = [CH62.index(c) for c in CH32]
    sos = butter(4, [1, 30], btype="bandpass", fs=500, output="sos")
    raw = []
    good = []
    for j, row in enumerate(r.itertuples()):
        c, g = int(row.cue0), int(row.go0)
        spans = [
            (c - 225, c - 25),
            (c + 50, c + 250),
            (g - 250, g - 50),
            (g + 50, g + 250),
        ]
        start = c - 1725
        if c - 225 < row.rest0 or c + 250 > g or g + 250 > row.next0:
            continue
        try:
            z = cut(x, start, g + 250, bounds)[idx].astype(float)
        except ValueError:
            continue
        if not np.isfinite(z).all():
            continue
        z -= z.mean(0)
        if causal:
            z = sosfilt(sos, z)
        raw.append([z[:, a - start : b - start] for a, b in spans])
        good.append(j)
    return np.array(good, int), np.array(raw)


def isolated(r):
    """Conservative exclusion of overlapping original or reconstructed 2.2 s epochs across IDs."""
    bad = set()
    for i, row in enumerate(r.itertuples()):
        for j, other in enumerate(r.itertuples()):
            if i < j and any(
                abs(a - b) < 1100
                for a in [row.start0, row.original0]
                for b in [other.start0, other.original0]
            ):
                bad.update([i, j])
    return ~np.isin(np.arange(len(r)), list(bad))
