"""Run an audit from verified source ranges, keeping file evidence separate from injections."""

import re
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from .archives import kara_signal, members
from .controls import run_cases, write
from .events import digest, entry, metadata_test, tal_check, trials

CP = "3M-CPSEED"
UG = "UGR-MINDVOICE"
KA = "Kara One"


def indices(b, subject, npoints=None):
    m = loadmat(BytesIO(b), simplify_cells=True)
    out = []
    for name in ["clearing_inds", "thinking_inds", "speaking_inds"]:
        a = np.asarray(list(m[name]), dtype=np.int64).reshape(-1, 2)
        left = a[:, 0] - 1
        right = a[:, 1]
        out.append(
            dict(
                participant=subject,
                index=name,
                n=len(a),
                invalid=((left < 0) | (right <= left)).sum(),
                backwards=(left[1:] < left[:-1]).sum(),
                duplicate_ranges=len(a) - len(np.unique(a, axis=0)),
                beyond_end=int((right > npoints).sum()) if npoints else None,
                min_length=min(right - left),
                max_length=max(right - left),
            )
        )
    return out


def native_mm08(folder):
    m = loadmat(folder / "epoch_inds.mat", simplify_cells=True)
    z = loadmat(folder / "epoch_data.mat", simplify_cells=True)["epoch_data"]
    h = loadmat(folder / "Acquisition 261 Data.set", simplify_cells=True)["EEG"]
    rows = []
    # The source pairs stimulus and overt-speech spans in speaking_inds.
    for col, k, idx in [
        ("thinking", "thinking_inds", slice(None)),
        ("clearing", "clearing_inds", slice(None)),
        ("stimuli", "speaking_inds", slice(0, None, 2)),
        ("speaking", "speaking_inds", slice(1, None, 2)),
    ]:
        intervals = m[k][idx]
        epochs = z[col + "_mats"]
        for i, (p, x) in enumerate(zip(intervals, epochs, strict=True)):
            start, end = int(p[0]) - 1, int(p[1])
            rows.append(
                dict(
                    phase=col,
                    trial=i + 1,
                    start=start,
                    stop=end,
                    expected_length=end - start,
                    stored_length=x.shape[1],
                    in_bounds=int(0 <= start < end <= h["pnts"]),
                    length_match=int(end - start == x.shape[1]),
                    channels=x.shape[0],
                    fdt_channels=h["nbchan"],
                )
            )
    return rows


def collect(base, out, source_meta):
    store = base / "cache"
    edfs = []
    selected = []
    seen = set()
    retained = set()
    metadata = []
    trial_summary = []
    anchors = []

    def include(data):
        row, x, fs, d = data
        key = (row["dataset"], row["participant"])
        duplicate = row["edf_sha256"] in seen
        seen.add(row["edf_sha256"])
        used = key not in retained and not duplicate and x.shape[1] >= 8 * fs
        row.update(repeat=int(duplicate), selected=int(used))
        if used:
            retained.add(key)
            selected.append((*key, x, fs))
        edfs.append(row)
        return d

    with zipfile.ZipFile(base / "cp.zip") as z:
        for f in sorted(z.namelist()):
            if not re.fullmatch(r"[^/]+/sub-\d+/ses-\d+/eeg/.*_eeg.edf", f):
                continue
            subject, session = f.split("/")[1:3]
            run = subject + "_" + session
            file = store / (run + ".edf")
            size, sha = re.search(
                rb"SHA256E-s(\d+)--([0-9a-f]{64})", z.read(f)
            ).groups()
            header = file.read_bytes()
            d = include(
                entry(
                    CP,
                    subject,
                    run,
                    header,
                    z.read(f[:-7] + "events.tsv"),
                    z.read(f[:-3] + "json"),
                    sha.decode(),
                    int(size),
                )
            )
            if run == "sub-01_ses-1":
                raw = (base / "sub-01_ses-1.edf").read_bytes()
                if digest(raw) != sha.decode() or not raw.startswith(header):
                    raise ValueError("CP raw check")
                # This specific recording has 32 EEG channels, followed by Status.
                status = (
                    np.frombuffer(raw, dtype="<i2", offset=8704)
                    .reshape(-1, 33, 500)[:, -1, :]
                    .ravel()
                )
                rising = np.flatnonzero((status[1:] == 3) & (status[:-1] != 3)) + 1
                diff = rising[None, :] / 500 - d.onset.to_numpy()[:, None]
                idx = np.abs(diff).argmin(axis=1)
                write(
                    dict_frame(d.onset, rising[idx] / 500, len(rising)),
                    out / "cp_status_example.csv",
                )
    for name, j in sorted(source_meta.items()):
        p = store / name
        if not name.endswith("_eeg.edf"):
            continue
        run = name[:-8]
        d = include(
            entry(
                UG,
                name.split("_")[0],
                run,
                p.read_bytes(),
                (store / (name[:-7] + "events.tsv")).read_bytes(),
                p.with_suffix(".json").read_bytes(),
                j["sha256"],
                j["size"],
            )
        )
        items = trials(d)
        trial_summary.append(
            dict(
                run=run,
                syllable_event_rows=d.trial_type.str.contains(
                    "SyllablesExperiment"
                ).sum(),
                trials=len(items),
                valid=sum(t is not None for t in items),
            )
        )
        metadata += metadata_test(run, items)
        anchors.append(
            dict(run=run, **tal_check(p.with_suffix(".annot").read_bytes(), d))
        )
    write(edfs, out / "recordings.csv")
    write(trial_summary, out / "ugr_trials.csv")
    write(anchors, out / "ugr_anchors.csv")
    mt = pd.DataFrame(metadata, columns=["run", "expected", "decision"])
    write(
        mt.groupby(["run", "expected", "decision"]).size().reset_index(name="n"),
        out / "metadata_controls.csv",
    )
    ki = []
    inventory = []
    for p in sorted(store.glob("*.bz2")):
        if p.name.startswith(("tail", "long")):
            continue
        s = p.stem
        ix = None
        npoints = None
        sig = None
        fmt = ""
        for suffix in [False, True]:
            data = (store / ("tail" + p.name) if suffix else p).read_bytes()
            for name, size, b in members(data, suffix):
                if name == "epoch_inds.mat" and len(b) == size:
                    ix = b
                if name.endswith(".set") and len(b) == size:
                    npoints = int(
                        loadmat(BytesIO(b), simplify_cells=True)["EEG"]["pnts"]
                    )
                if name.endswith((".fdt", ".cnt")) and sig is None:
                    sig = kara_signal(name, size, b)
                    fmt = Path(name).suffix
        if s == "MM08":
            f = base / "mm08full" / "Acquisition 261 Data.fdt"
            with f.open("rb") as fh:
                sig = kara_signal(f.name, f.stat().st_size, fh.read(2500000))
            fmt = ".fdt"
            if ix != (base / "mm08full" / "epoch_inds.mat").read_bytes():
                raise ValueError("MM08 indices differ")
            write(native_mm08(base / "mm08full"), out / "mm08_lengths.csv")
        if ix:
            ki.extend(indices(ix, s, npoints))
        if sig is not None:
            selected.append((KA, s, *sig))
        inventory.append(
            dict(
                participant=s,
                signal=int(sig is not None),
                indices=int(ix is not None),
                format=fmt,
                set_samples=npoints,
                scope="full" if s == "MM08" else "ranges",
                reason="eligible" if sig else "continuous member unavailable in ranges",
            )
        )
    write(inventory, out / "kara_inventory.csv")
    write(ki, out / "kara_indices.csv")
    write(
        [
            dict(
                dataset=ds,
                participant=s,
                channels=x.shape[0],
                fs=fs,
                samples=x.shape[1],
                array_sha256=digest(x.tobytes()),
            )
            for ds, s, x, fs in selected
        ],
        out / "participants.csv",
    )
    a, b = run_cases(selected, out)
    write(a, out / "summary.csv")
    write(b, out / "by_fault.csv")
    print(a.to_string(index=False))


def dict_frame(times, nearest, n):
    return pd.DataFrame(
        dict(
            onset=times, nearest_status=nearest, delta_s=nearest - times, total_pulses=n
        )
    )
