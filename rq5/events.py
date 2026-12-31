"""Native file checks and controlled trial-level perturbations."""

import hashlib
import json
import re
from io import BytesIO

import numpy as np
import pandas as pd


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read_edf(b):
    ns = int(b[252:256])
    h = int(b[184:192])
    nr = int(b[236:244])
    duration = float(b[244:252])
    if b[:8].strip() != b"0" or h != 256 * (1 + ns) or duration != 1 or nr < 1:
        raise ValueError("Unsupported EDF header")
    labels = [
        b[j : j + 16].decode("latin1").strip() for j in range(256, 256 + 16 * ns, 16)
    ]
    spr = [int(b[j : j + 8]) for j in range(256 + 216 * ns, 256 + 224 * ns, 8)]
    fs = spr[0]
    if set(spr[:-1]) != {fs} or labels[-1] not in ["EDF Annotations", "Status"]:
        raise ValueError("Unexpected EDF layout")
    count = min(8, (len(b) - h) // (2 * sum(spr)))
    records = np.frombuffer(b, dtype="<i2", offset=h, count=count * sum(spr)).reshape(
        count, -1
    )
    x = (
        records[:, : (ns - 1) * fs]
        .reshape(count, ns - 1, fs)
        .transpose(1, 0, 2)
        .reshape(ns - 1, -1)
    )
    return x, fs, nr, h + 2 * sum(spr) * nr


def clock(events, fs, seconds):
    onset = events.onset.to_numpy(float)
    sample = events["sample"].to_numpy(float)
    if not np.isfinite(onset + sample).all():
        raise ValueError("Missing coordinate")
    return dict(
        events=len(events),
        sample_disagreement=int((np.abs(sample - onset * fs) > 0.5 + 1e-8).sum()),
        onset_outside=int(((onset < 0) | (onset >= seconds)).sum()),
        sample_outside=int(((sample < 0) | (sample >= fs * seconds)).sum()),
        nonmonotone=int((np.diff(onset) < 0).sum()),
    )


def entry(dataset, subject, run, header, ev, sidecar, fullhash, size):
    x, fs, seconds, declared = read_edf(header)
    if declared != size:
        raise ValueError((run, declared, size))
    data = pd.read_csv(BytesIO(ev), sep="\t", encoding="utf-8-sig")
    jf = json.loads(sidecar)["SamplingFrequency"]
    row = dict(
        dataset=dataset,
        participant=subject,
        run=run,
        edf_sha256=fullhash,
        table_sha256=digest(ev),
        fs_edf=fs,
        fs_json=jf,
        rate_conflict=int(fs != jf),
        seconds=seconds,
        **clock(data, fs, seconds),
    )
    return row, x, fs, data


def tal_check(b, data):
    r = data[data.trial_type.str.contains("ExperimentStartSpeech")].iloc[0]
    hits = []
    for item in b.split(b"\0"):
        if not item:
            continue
        t, *labels = item.split(b"\x14")
        if r.trial_type.encode() in labels:
            hits.append(float(t.split(b"\x15")[0]))
    err = None if len(hits) != 1 else (hits[0] - r.onset) * 1000
    return dict(
        tsv_onset=r.onset,
        edf_onset=hits[0] if len(hits) == 1 else None,
        delta_ms=err,
        matched=int(err is not None and abs(err) <= 0.50000001),
    )


ORDER = [
    a + b
    for b in ["Fixation", "Stimulus", "ISI", "Speech", "ITI"]
    for a in ["Start", "End"]
]


def trials(d):
    # Preserve order for simultaneous markers. Only non-practice syllable trials.
    rx = r"^(Silent|Real)SyllablesExperiment(Start\w+|End\w+):(Audio|Text)_(.+)$"
    tab = d.loc[d.trial_type.str.contains("SyllablesExperiment")].reset_index(drop=True)
    out = []
    for i in range(0, len(tab), 10):
        part = tab.iloc[i : i + 10]
        tokens = [re.fullmatch(rx, v) for v in part.trial_type]
        ok = len(part) == 10 and all(tokens)
        if ok:
            ok = (
                [m[2] for m in tokens] == ORDER
                and len({(m[1], m[3], m[4]) for m in tokens}) == 1
                and part.onset.is_monotonic_increasing
            )
        if ok:
            m = tokens[6]
            out.append((m[1], m[2], m[3], m[4], int(part["sample"].iloc[6])))
        else:
            out.append(None)
    return out


def compare(reference, candidate, train):
    if reference[-1] != candidate[-1]:
        return "unresolved"
    if candidate[-1] in train:
        return "split_overlap"
    if reference[:2] != candidate[:2]:
        return "phase_or_mode"
    if reference[2] != candidate[2]:
        return "cue"
    if reference[3] != candidate[3]:
        return "label"
    return "intact"


def metadata_test(run, items):
    valid = [v for v in items if v]
    if len(set(v[-1] for v in valid)) != len(valid):
        raise ValueError("Nonunique speech coordinate")
    if len(valid) < 2:
        return []
    result = []
    for z, ref in enumerate(valid):
        m, phase, cue, label, k = ref
        alt = next(other[3] for other in valid if other[3] != label)
        other_key = valid[(z + 1) % len(valid)][-1]
        for expected, trial, train in [
            ("intact", ref, {other_key}),
            ("phase_or_mode", (m, "StartStimulus", cue, label, k), {other_key}),
            ("label", (m, phase, cue, alt, k), {other_key}),
            (
                "cue",
                (m, phase, "Text" if cue == "Audio" else "Audio", label, k),
                {other_key},
            ),
            ("split_overlap", ref, {other_key, k}),
        ]:
            result.append((run, expected, compare(ref, trial, train)))
    return result
