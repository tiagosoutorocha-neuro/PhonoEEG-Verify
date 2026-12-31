"""Paired audit comparisons. Ground-truth fields are never passed to a checker."""

import json
import numpy as np
import pandas as pd
from rq5.controls import challenge, predict, write
from rq5.events import digest, read_edf
from rq5.fetch import fetch, sha
from .impact import REF


def reference_signals(cache, download=False):
    lookup = {
        v["path"]: v for v in json.loads((REF / "sources.json").read_text())["inputs"]
    }
    runs = pd.read_csv(REF / "recordings.csv")
    for r in runs.loc[runs.selected == 1].itertuples():
        name = (
            "cache/" + r.run + ("_eeg.edf" if r.dataset.startswith("UGR") else ".edf")
        )
        row = lookup[name]
        if download:
            fetch(cache, row)
        if sha(cache / name) != row["sha256"]:
            raise ValueError(name)
        x, fs, *_ = read_edf((cache / name).read_bytes())
        yield r.dataset, r.participant, x, fs


def stress(x, fs):
    """Fourteen additional cases per anchor. All changes are to copies."""
    from scipy.signal import lfilter

    n = fs // 2
    for j, t in enumerate([fs, 3 * fs, 5 * fs]):
        drift = round(t * 0.002)
        for kind, delta in [
            ("drift", drift),
            ("reset_drift", drift - n),
            ("hidden_jump", (-1 if j == 0 else 1) * (fs // 8)),
            ("lost_sample", 7),
            ("repeated_sample", 7),
            ("channels", 7),
            ("gain", 7),
            ("rereference", 7),
            ("filtered", 7),
            ("nonfinite", 7),
            ("boundary_shift", 7),
            ("duplicate_shift", 7),
            ("shorter", 0),
            ("shared_clock", 7),
        ]:
            pos = t + delta
            expected = t
            b = ()
            z = x[:, pos : pos + n].copy()
            y = x
            target = "shifted"
            if kind in [
                "lost_sample",
                "repeated_sample",
                "channels",
                "gain",
                "rereference",
                "filtered",
                "nonfinite",
            ]:
                target = "unmatched"
                if kind == "lost_sample":
                    z[:, n // 2 :] = x[:, pos + n // 2 + 1 : pos + n + 1]
                if kind == "repeated_sample":
                    z[:, n // 2 :] = x[:, pos + n // 2 - 1 : pos + n - 1]
                if kind == "channels":
                    z = z[::-1].copy()
                if kind in ["gain", "rereference", "filtered", "nonfinite"]:
                    y = x.astype(np.float64)
                    z = z.astype(np.float64)
                    if kind == "gain":
                        z *= 1.01
                    if kind == "rereference":
                        z -= z.mean(0, keepdims=True)
                    if kind == "filtered":
                        z = lfilter([0.5, 0.5], [1.0], z)
                    if kind == "nonfinite":
                        z[-1, n // 2] = np.nan
            if kind == "boundary_shift":
                b = (t + n // 2,)
                target = "boundary_crossing"
            if kind == "duplicate_shift":
                y = x.copy()
                y[:, 7 * fs : 7 * fs + n] = z
                target = "ambiguous"
            if kind == "shorter":
                z = z[:, :-1]
                target = "agree"
            if kind == "shared_clock":
                expected = pos
                target = "agree"
            yield (y, z, expected, b), (kind, target, delta)


def exhaustive(x, z, b):
    # Independent search on the re-export from each toolkit. The last sample
    # screens starts, unlike the first-sample path in the reference matcher.
    n = z.shape[1]
    hits = []
    for end in np.flatnonzero(x[-1, n - 1 :] == z[-1, -1]) + n:
        i = int(end) - n
        if any(i < k < end for k in b):
            continue
        if np.array_equal(x[:, i:end], z):
            hits.append(i)
            if len(hits) > 1:
                break
    return hits


class Readers:
    def __init__(self, fs):
        import mne, neo, quantities as pq

        self.mne = mne
        self.neo = neo
        self.pq = pq
        self.fs = fs
        self.last = None

    def read(self, x, z, t, b):
        mne, neo, pq, fs = self.mne, self.neo, self.pq, self.fs
        n = z.shape[1]
        if not 0 <= t <= x.shape[1] - n:
            return {name: ("out_of_range", None, True) for name in ("MNE", "Neo")}
        if self.last is not x:
            info = mne.create_info(x.shape[0], fs, "eeg")
            self.raw = mne.io.RawArray(x.astype(float), info, verbose="ERROR")
            self.analog = neo.AnalogSignal(
                x.T, units=pq.dimensionless, sampling_rate=fs * pq.Hz
            )
            self.last = x
        raw = self.raw
        if b:
            raw = raw.copy()
            raw.set_annotations(
                mne.Annotations(
                    np.array(b) / fs, np.ones(len(b)) / fs, ["BAD_break"] * len(b)
                )
            )
        epochs = mne.Epochs(
            raw,
            np.array([[t, 0, 1]], int),
            event_id=1,
            tmin=0.0,
            tmax=(n - 1) / fs,
            baseline=None,
            proj=False,
            preload=True,
            reject_by_annotation=True,
            verbose="ERROR",
        )
        m = epochs.get_data(copy=False)[0] if len(epochs) else None
        a = self.analog.time_slice(t / fs * pq.s, (t + n) / fs * pq.s).magnitude.T
        if any(t < k < t + n for k in b):
            a = None
        result = {}
        for name, clip in [("MNE", m), ("Neo", a)]:
            if clip is None:
                result[name] = ("boundary_crossing", None, True)
                continue
            flag = not np.array_equal(clip, z)
            source = raw.get_data() if name == "MNE" else self.analog.magnitude.T
            if not np.isfinite(z).all():
                hits = []
            else:
                hits = exhaustive(source, z, b)
            if not hits:
                state, offset = "unmatched", None
            elif len(hits) > 1:
                state, offset = "ambiguous", None
            else:
                offset = hits[0] - t
                state = "shifted" if offset else "agree"
            result[name] = (state, offset, flag)
        return result


def compare_one(ds, s, x, fs):
    import random

    reader = Readers(fs)
    rng = random.Random(5052)
    predictions = []
    key = []
    for suite, iterator in [("basic", challenge(x, fs)), ("stress", stress(x, fs))]:
        jobs = list(iterator)
        rng.shuffle(jobs)
        for args, (kind, target, delta) in jobs:
            cid = ds + "_" + s + "_" + f"{rng.getrandbits(64):016x}"
            q = predict(*args)
            others = reader.read(*args)
            predictions.append(
                dict(
                    case=cid,
                    method="PhonoEEG-Verify",
                    status=q["status"],
                    offset=q["offset"],
                    alarm=q["status"] not in ["agree", "ambiguous"],
                    candidate=q["candidate_sha256"],
                )
            )
            for name, (st, off, flag) in others.items():
                for tier in ("equality", "search"):
                    row = dict(
                        case=cid,
                        method=name + " + " + tier,
                        candidate=q["candidate_sha256"],
                    )
                    if tier == "equality":
                        row.update(
                            status="different" if flag else "equal",
                            alarm=flag,
                            offset=None,
                        )
                    else:
                        row.update(
                            status=st,
                            offset=off,
                            alarm=st not in ["agree", "ambiguous"],
                        )
                    predictions.append(row)
            key.append(
                dict(
                    case=cid,
                    dataset=ds,
                    participant=s,
                    suite=suite,
                    kind=kind,
                    expected=target,
                    delta=delta,
                    request=args[2],
                    length=args[1].shape[1],
                    fs=fs,
                )
            )
    return predictions, key


def score_methods(out):
    key = pd.read_csv(out / "benchmark_key.csv")
    pred = pd.read_csv(out / "benchmark_decisions.csv")
    if (
        pred.duplicated(["case", "method"]).any()
        or set(pred.case) != set(key.case)
        or not pred.groupby("case").size().eq(5).all()
    ):
        raise ValueError("Incomplete paired benchmark")
    table = key.merge(pred, on="case", validate="one_to_many")

    def summarize(g):
        search = not g.method.iloc[0].endswith("equality")
        unique = g.expected.eq("shifted")
        determinate = ~g.expected.isin(["ambiguous", "agree"])
        truth = g.delta.notna() & g.delta.ne(0)
        alarm = g.alarm
        dup = g.expected.eq("ambiguous")
        intact = g.kind.eq("intact")
        blind = g.kind.isin(["shorter", "shared_clock"])
        valid_offset = unique | g.expected.eq("agree")
        # Shared errors have an observed offset of zero relative to the supplied request.
        correct = g.status.eq(g.expected) & (
            g.offset.eq(g.delta.mask(blind, 0)) | (~valid_offset & g.offset.isna())
        )
        return dict(
            n=len(g),
            faults=determinate.sum(),
            alerts=(alarm & determinate).sum(),
            intact=intact.sum(),
            false_alarms=(alarm & intact).sum(),
            locatable=unique.sum(),
            localized=(correct & unique).sum() if search else None,
            duplicates=dup.sum(),
            abstained=(dup & g.status.eq("ambiguous")).sum() if search else None,
            decisions_correct=correct.sum() if search else None,
            shifted_inputs=truth.sum(),
            known_offsets_recovered=(truth & g.offset.eq(g.delta)).sum()
            if search
            else None,
            blind=len(g[blind]),
            blind_alerts=(alarm & blind).sum(),
            any_alarm=alarm.sum(),
        )

    def group(cols):
        return pd.DataFrame(
            [dict(zip(cols, k), **summarize(g)) for k, g in table.groupby(cols)]
        )

    return (
        group(["suite", "method"]),
        group(["suite", "method", "kind", "expected"]),
        group(["dataset", "participant", "suite", "method"]),
    )


def score_all(signals, out):
    import mne, neo, sklearn, scipy, quantities, platform

    d = []
    k = []
    inputs = []
    for ds, s, x, fs in signals:
        a, b = compare_one(ds, s, x, fs)
        d += a
        k += b
        inputs.append(
            dict(
                dataset=ds,
                participant=s,
                channels=len(x),
                fs=fs,
                samples=x.shape[1],
                array_sha256=digest(x.tobytes()),
            )
        )
        print("Compared", ds, s, flush=True)
    write(inputs, out / "participants.csv")
    write(d, out / "benchmark_decisions.csv")
    write(k, out / "benchmark_key.csv")
    for frame, name in zip(
        score_methods(out), ["methods", "faults", "method_subjects"]
    ):
        write(frame, out / (name + ".csv"))
    (out / "software.json").write_text(
        json.dumps(
            dict(
                python=platform.python_version(),
                **{
                    m.__name__: m.__version__
                    for m in [np, pd, scipy, sklearn, mne, neo, quantities]
                },
            ),
            indent=2,
        )
    )
