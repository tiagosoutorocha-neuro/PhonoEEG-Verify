"""Sensitivity of ten-class trial-type decoding to competing EDF event clocks."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv, json
from rq5.fetch import fetch

REF = Path(__file__).resolve().parents[1] / "results" / "rq5"


def selected(ref=REF):
    with (ref / "recordings.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == "3M-CPSEED"]
    return [
        r for r in rows if sum(r["edf_sha256"] == x["edf_sha256"] for x in rows) == 1
    ]


def retrieve(base, workers=2):
    items = {
        a["path"]: a for a in json.loads((REF / "sources.json").read_text())["inputs"]
    }
    fetch(base, items["cp.zip"])

    def one(row):
        name = row["run"] + ".edf"
        meta = items["cache/" + name]
        fetch(
            base,
            dict(
                meta,
                path=name,
                offset=None,
                bytes=meta["total"],
                sha256=row["edf_sha256"],
            ),
        )
        print(name, "verified", flush=True)

    errors = []
    with ThreadPoolExecutor(max_workers=max(1, min(4, workers))) as pool:
        jobs = {pool.submit(one, r): r["run"] for r in selected()}
        for f in as_completed(jobs):
            if f.exception():
                print("ERROR", jobs[f], repr(f.exception()), flush=True)
                errors.append(jobs[f])
    if errors:
        raise IOError(errors)


def features(x, fs):
    """Trials x channels x samples to log integrated Hann periodograms."""
    import numpy as np
    from scipy.signal import periodogram

    f, p = periodogram(x, fs, window="hann", axis=-1)
    bands = [
        p[..., (f >= l) & (f < h)].sum(-1) * (f[1] - f[0])
        for l, h in [(4, 8), (8, 13), (13, 30)]
    ]
    return np.log(np.maximum(np.hstack(bands), 1e-20))


def model(x, y, i, j, knn=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    estimator = (
        KNeighborsClassifier(n_neighbors=1, algorithm="brute")
        if knn
        else LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    )
    return make_pipeline(StandardScaler(), estimator).fit(x[i], y[i]).predict(x[j])


def windows(event, fs, length):
    import numpy as np

    x = event["sample"].to_numpy(float)
    if not np.all(x == np.rint(x)):
        raise ValueError("Noninteger sample field")
    a = np.rint(event.onset.to_numpy(float) * fs).astype(int)
    b = x.astype(int)
    return a, b, (np.minimum(a, b) >= 0) & (np.maximum(a, b) + fs <= length)


def load_run(base, row, z):
    import numpy as np, pandas as pd
    from rq5.fetch import sha
    from rq5.events import read_edf, digest
    from io import BytesIO

    name = row["run"]
    p = base / (name + ".edf")
    if sha(p) != row["edf_sha256"]:
        raise ValueError(name)
    with p.open("rb") as f:
        header = f.read(1500000)
    _, fs, seconds, size = read_edf(header)
    nch = int(header[252:256])
    h = int(header[184:192])
    labels = tuple(header[i : i + 16].strip() for i in range(256, 256 + nch * 16, 16))
    if (
        fs != int(row["fs_edf"])
        or size != p.stat().st_size
        or size != h + 2 * fs * nch * seconds
        or labels[-1] != b"Status"
    ):
        raise ValueError(name + " layout")
    # Exclude auxiliary ECG, EOG and EMG leads as well as the Status line.
    eeg = [
        i
        for i, lbl in enumerate(labels)
        if not lbl.upper().startswith((b"ECG", b"EOG", b"EMG", b"STATUS"))
    ]
    if len(eeg) not in (32, 126):
        raise ValueError("Review EEG montage")
    x = np.memmap(p, mode="r", dtype="<i2", offset=h, shape=(seconds, nch, fs))
    ev = z.read(
        next(
            n
            for n in z.namelist()
            if n.endswith("/" + name + "_task-imaginedspeech_events.tsv")
            and "/derivatives/" not in n
        )
    )
    if digest(ev) != row["table_sha256"]:
        raise ValueError("Event table")
    e = pd.read_csv(BytesIO(ev), sep="\t")
    a, b, v = windows(e, fs, seconds * fs)
    positions = np.arange(len(e))
    meta = pd.DataFrame(
        dict(
            participant=row["participant"],
            fs=fs,
            session=name,
            position=positions + 1,
            block=positions // 10 + 1,
            truth=e.trial_type.to_numpy(int),
            onset_start=a,
            sample_start=b,
            valid_onset=(a >= 0) & (a + fs <= fs * seconds),
            valid_sample=(b >= 0) & (b + fs <= fs * seconds),
            common=v,
        )
    )

    def transform(times):
        idx = times[v, None] + np.arange(fs)
        return features(
            x[idx // fs, :-1, idx % fs].transpose(0, 2, 1)[:, eeg, :].astype(float), fs
        )

    return meta, transform(a), transform(b), tuple(labels[i] for i in eeg)


def splits(d, strict):
    import numpy as np

    for session in d.session.unique():
        test = d.session.to_numpy() == session
        for block in sorted(d.loc[test, "block"].unique()) if strict else [None]:
            held = d.block.to_numpy() == block if strict else np.ones(len(d), bool)
            train = ~test & (~held if strict else True)
            yield np.flatnonzero(train), np.flatnonzero(test & held)


def fit_person(data):
    import numpy as np, pandas as pd

    meta = pd.concat([z[0] for z in data], ignore_index=True)
    if len({z[3] for z in data}) != 1 or meta.fs.nunique() != 1:
        raise ValueError("Sensor/rate mismatch")
    d = meta.loc[meta.common].reset_index(drop=True)
    a, b = [np.vstack([z[k] for z in data]) for k in (1, 2)]
    if len(a) != len(d) or len(b) != len(d):
        raise ValueError("Trial mismatch")
    y = d.truth.to_numpy()
    out = []
    for strict in [False, True]:
        for train, test in splits(d, strict):
            if not len(test) or len(set(y[train])) != 10:
                continue
            if set(d.session[train]) & set(d.session[test]) or (
                strict and set(d.position[train]) & set(d.position[test])
            ):
                raise ValueError("Split leakage")
            z = d.iloc[test].copy()
            z["split"] = "session_position" if strict else "session"
            z["n_train"] = len(train)
            z["onset_pred"] = model(a, y, train, test)
            z["sample_pred"] = model(b, y, train, test)
            lookup = (
                d.iloc[train].groupby("position").truth.agg(lambda x: x.mode().iloc[0])
            )
            z["order_pred"] = z.position.map(lookup)
            out.append(z)
    return meta, out


def summarize(pred):
    import pandas as pd, numpy as np
    from sklearn.metrics import balanced_accuracy_score

    rows = []
    if pred.duplicated(["session", "split", "position"]).any():
        raise ValueError("Duplicate predictions")
    for (s, fs, split), g in pred.groupby(["participant", "fs", "split"], sort=True):
        vals = {}
        for name in ["onset", "sample", "order"]:
            sel = g.dropna(subset=[name + "_pred"])
            vals[name] = (
                100 * balanced_accuracy_score(sel.truth, sel[name + "_pred"])
                if len(sel)
                else np.nan
            )
        rows.append(
            dict(
                participant=s,
                fs=fs,
                split=split,
                n=len(g),
                classes=g.truth.nunique(),
                **vals,
                delta=vals["onset"] - vals["sample"],
                changed=int((g.onset_pred != g.sample_pred).sum()),
                order_n=g.order_pred.count(),
            )
        )
    person = pd.DataFrame(rows)
    summary = []
    for (fs, split), g in person.groupby(["fs", "split"]):
        lo, hi = np.percentile(
            np.random.default_rng(50231)
            .choice(g.delta, (10000, len(g)), replace=True)
            .mean(axis=1),
            [2.5, 97.5],
        )
        summary.append(
            dict(
                fs=fs,
                split=split,
                participants=len(g),
                n=g.n.sum(),
                onset=g.onset.mean(),
                sample=g["sample"].mean(),
                delta=g.delta.mean(),
                lo=lo,
                hi=hi,
                changed=g.changed.sum(),
                order=g.order.mean(),
                order_n=g.order_n.sum(),
                higher=(g.delta > 1e-9).sum(),
                lower=(g.delta < -1e-9).sum(),
            )
        )
    return person, pd.DataFrame(summary)


def analyse_cp(base, out, subset=None):
    import pandas as pd, zipfile
    from rq5.fetch import sha
    from rq5.controls import write

    if (
        sha(base / "cp.zip")
        != json.loads((REF / "sources.json").read_text())["inputs"][0]["sha256"]
    ):
        raise ValueError("Release catalog")
    write(order_audit(base / "cp.zip"), out / "cp_order.csv")
    index = selected()
    all_meta = []
    pred = []
    with zipfile.ZipFile(base / "cp.zip") as z:
        for s in sorted({r["participant"] for r in index}):
            if subset and s not in subset:
                continue
            rows = [r for r in index if r["participant"] == s]
            data = [load_run(base, r, z) for r in rows]
            meta, o = fit_person(data)
            all_meta.append(meta)
            pred.extend(o)
            print("Scored", s, len(rows), flush=True)
    meta = pd.concat(all_meta, ignore_index=True)
    predictions = pd.concat(pred, ignore_index=True)
    people, summary = summarize(predictions)
    for k, g in [
        ("trials", meta),
        ("predictions", predictions),
        ("subjects", people),
        ("summary", summary),
    ]:
        write(g, out / ("cp_" + k + ".csv"))
    for k, g in zip(
        ["agreement_subjects", "agreement"], prediction_agreement(predictions)
    ):
        write(g, out / ("cp_" + k + ".csv"))
    print(summary.to_string(index=False))


def prediction_agreement(d):
    """Exploratory marginal prediction comparison with stratified independence."""
    import pandas as pd, numpy as np

    rows = []
    ref = []
    for (s, fs, split), g in d.groupby(["participant", "fs", "split"]):
        expected = 0.0
        for session, z in g.groupby("session"):
            a = z.onset_pred.value_counts(normalize=True)
            b = z.sample_pred.value_counts(normalize=True)
            expected += len(z) * a.mul(b, fill_value=0).sum()
        actual = (g.onset_pred == g.sample_pred).sum()
        rows.append(
            dict(
                participant=s,
                fs=fs,
                split=split,
                total=len(g),
                disagree=len(g) - actual,
                expected_disagree=len(g) - expected,
                adjusted=(actual - expected) / (len(g) - expected)
                if len(g) > expected
                else np.nan,
            )
        )
    subjects = pd.DataFrame(rows)
    for (fs, split), g in subjects.groupby(["fs", "split"]):
        n = g.total.sum()
        lo, hi = np.quantile(
            np.random.default_rng(5891)
            .choice(g.adjusted, (10000, len(g)))
            .mean(axis=1),
            [0.025, 0.975],
        )
        ref.append(
            dict(
                fs=fs,
                split=split,
                n=n,
                observed_pct=100 * g.disagree.sum() / n,
                independent_pct=100 * g.expected_disagree.sum() / n,
                mean_adjusted=g.adjusted.mean(),
                lo=lo,
                hi=hi,
            )
        )
    return subjects, pd.DataFrame(ref)


def order_audit(catalog):
    """All raw tables, including paths later excluded for repeated EDF content."""
    from io import BytesIO
    import zipfile, pandas as pd, hashlib
    from rq5.fetch import sha

    if (
        sha(catalog)
        != json.loads((REF / "sources.json").read_text())["inputs"][0]["sha256"]
    ):
        raise ValueError("Unexpected release")
    rows = []
    eligible = {r["run"] for r in selected()}
    rec = pd.read_csv(REF / "recordings.csv")
    rec = rec[rec.dataset == "3M-CPSEED"]
    with zipfile.ZipFile(catalog) as z:
        for r in rec.itertuples():
            (name,) = [
                p
                for p in z.namelist()
                if p.endswith("/" + r.run + "_task-imaginedspeech_events.tsv")
                and "/derivatives/" not in p
            ]
            b = z.read(name)
            if hashlib.sha256(b).hexdigest() != r.table_sha256:
                raise ValueError("Table digest mismatch")
            d = pd.read_csv(BytesIO(b), sep="\t")
            sequence = ",".join(str(i) for i in d.trial_type)
            n = (rec.participant.eq(r.participant) & rec.run.isin(eligible)).sum()
            reason = (
                "repeated EDF"
                if r.run not in eligible
                else "only one session"
                if n < 2
                else "eligible"
            )
            rows.append(
                dict(
                    run=r.run,
                    participant=r.participant,
                    fs=r.fs_edf,
                    rows=len(d),
                    distinct_codes=d.trial_type.nunique(),
                    order_sha256=hashlib.sha256(sequence.encode()).hexdigest(),
                    selection=reason,
                )
            )
    return pd.DataFrame(rows)
