"""Controlled challenges on stored values. The decision function has no fault key."""

import random

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from temporal_audit.core import audit_epoch


def challenge(x, fs):
    if x.ndim != 2 or x.shape[1] < 8 * fs or not np.isfinite(x[:, : 8 * fs]).all():
        raise ValueError("Need eight finite seconds")
    x = x[:, : 8 * fs]
    n = fs // 2
    for t in [fs, 3 * fs, 5 * fs]:
        for name, delta in [
            ("intact", 0),
            ("early_one", -1),
            ("late_one", 1),
            ("early_100ms", -round(0.1 * fs)),
            ("late_100ms", round(0.1 * fs)),
            ("origin_reset", n),
            ("changed_value", 0),
            ("outside", 0),
            ("boundary", 0),
            ("duplicate", 0),
        ]:
            y = x
            origin = t + delta if name != "origin_reset" else t
            request = t if name != "origin_reset" else t - n
            z = np.take(x, np.arange(origin, origin + n), axis=1)
            borders = ()
            status = "shifted" if delta else "agree"
            if name == "changed_value":
                i = (-1, n // 2)
                z[i] = (
                    np.nextafter(z[i], np.float32(0 if z[i] else 1))
                    if z.dtype.kind == "f"
                    else int(z[i]) ^ 1
                )
                status = "unmatched"
            if name == "outside":
                request = x.shape[1] - n + 1
                status = "out_of_range"
            if name == "boundary":
                borders = (t + n // 2,)
                status = "boundary_crossing"
            if name == "duplicate":
                y = x.copy()
                y[:, 7 * fs : 7 * fs + n] = z
                status = "ambiguous"
            yield (
                (y, z, request, borders),
                (name, status, delta if status in ("shifted", "agree") else None),
            )


def predict(signal, candidate, request, borders):
    e = audit_epoch(signal, candidate, request, borders)
    inside = 0 <= request and request + candidate.shape[1] <= signal.shape[1]
    direct = inside and np.array_equal(
        signal[:, request : request + candidate.shape[1]], candidate
    )
    return dict(
        status=e.status,
        offset=e.offset_samples,
        request=request,
        observed=e.observed_start,
        candidate_sha256=e.candidate_hash,
        range_alarm=int(not inside),
        direct_alarm=int(not direct),
        # Every fixture has one declared marker. Count the supplied epoch.
        count_alarm=int(int(candidate.ndim == 2 and candidate.shape[1] > 0) != 1),
    )


def write(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")


def run_cases(signals, out):
    decisions = []
    keys = []
    rng = random.Random(52026)
    for ds, s, x, fs in signals:
        cases = list(challenge(x, fs))
        rng.shuffle(cases)
        for args, (kind, status, delta) in cases:
            cid = f"{rng.getrandbits(72):018x}"
            decisions.append(dict(case=cid, **predict(*args)))
            keys.append(
                dict(
                    case=cid,
                    dataset=ds,
                    participant=s,
                    kind=kind,
                    expected=status,
                    true_offset=delta,
                )
            )
    write(decisions, out / "predictions.csv")
    write(keys, out / "key.csv")
    return score(out)


def score(folder):
    pred = pd.read_csv(folder / "predictions.csv")
    truth = pd.read_csv(folder / "key.csv")
    a = truth.merge(pred, on="case", how="outer", validate="one_to_one", indicator=True)
    if not a._merge.eq("both").all():
        raise ValueError("Incomplete predictions")
    a["resolved"] = a.status.ne("ambiguous")
    a["detected"] = a.resolved & a.status.ne("agree")
    a["correct"] = a.status.eq(a.expected) & (
        a.offset.eq(a.true_offset) | (a.offset.isna() & a.true_offset.isna())
    )
    a["unresolved"] = ~a.resolved
    a["wrong_resolved"] = a.resolved & ~a.correct
    a["abs_error"] = (a.offset - a.true_offset).abs().where(a.expected.eq("shifted"))
    rows = []
    for ds, g in a.groupby("dataset"):
        cases = g.groupby("participant")
        if not (cases.size().eq(30).all() and cases.kind.nunique().eq(10).all()):
            raise ValueError("Incomplete challenge")
        passed = cases.correct.all()
        ci = binomtest(int(passed.sum()), len(passed)).proportion_ci(0.95)
        clean = g[g.kind.eq("intact")]
        amb = g[g.kind.eq("duplicate")]
        faults = g[~g.kind.isin(["intact", "duplicate"])]
        shift = g[g.expected.eq("shifted")]
        rows.append(
            dict(
                dataset=ds,
                participants=len(passed),
                complete_pass=int(passed.sum()),
                lo=ci.low,
                hi=ci.high,
                all_cases=len(g),
                correct=g.correct.sum(),
                faults=len(faults),
                detected=faults.detected.sum(),
                correct_fault_status_and_offset=faults.correct.sum(),
                intact=len(clean),
                false_alarms=clean.detected.sum(),
                duplicate=len(amb),
                abstained=amb.correct.sum(),
                coverage=g.resolved.mean(),
                determinate_coverage=pd.concat([clean, faults]).resolved.mean(),
                sensitivity=faults[faults.resolved].detected.mean(),
                specificity=clean[clean.resolved].status.eq("agree").mean(),
                unconditional_detection=faults.detected.mean(),
                displacements=len(shift),
                exact=shift.correct.sum(),
                mae_samples=shift.abs_error.mean(),
                range_flags=faults.range_alarm.sum(),
                equality_flags=faults.direct_alarm.sum(),
                count_flags=faults.count_alarm.sum(),
            )
        )
    groups = a.groupby(["dataset", "kind", "expected"], as_index=False).agg(
        n=("case", "size"),
        correct=("correct", "sum"),
        wrong_resolved=("wrong_resolved", "sum"),
        unresolved=("unresolved", "sum"),
        offset_mae=("abs_error", "mean"),
        direct_flags=("direct_alarm", "sum"),
        range_flags=("range_alarm", "sum"),
        count_flags=("count_alarm", "sum"),
    )
    return pd.DataFrame(rows), groups
