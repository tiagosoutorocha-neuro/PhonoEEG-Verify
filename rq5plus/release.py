"""Reproduce and verify the RQ5 extension. Read immutable tables by default."""

import hashlib, json
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest
from rq5.__main__ import verify as verify_original, REFERENCE
from rq5.controls import score, write, run_cases
from rq5.fetch import sha
from .bench import score_methods, score_all, reference_signals
from .kara import (
    probe_summary,
    native,
    PREVIOUS,
    repeat_stats,
    split_sensitivity,
    order_diagnostics,
    slot_transfer,
    transfer_scores,
)
from .impact import summarize, analyse_cp, selected, prediction_agreement
from .fetch import SIZES
from .kara import cross_pairs, mm08_checks

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rq5_extended"


def require(test, message):
    if not test:
        raise ValueError(message)


def read(name, folder=OUT):
    return pd.read_csv(Path(folder) / (name + ".csv"))


def same(a, b):
    pd.testing.assert_frame_equal(
        a.reset_index(drop=True),
        b.reset_index(drop=True),
        check_dtype=False,
        rtol=1e-8,
        atol=1e-9,
    )


def cohorts(d):
    k = d.loc[
        (d.dataset == "Kara One")
        & (d.suite == "basic")
        & (d.method == "PhonoEEG-Verify")
    ]
    rows = []
    for name, group in [
        ("repeat", k[k.participant.isin(PREVIOUS)]),
        ("extension", k[~k.participant.isin(PREVIOUS)]),
        ("all", k),
    ]:
        n = len(group)
        if n == 0:
            continue
        ok = int((group.decisions_correct == 30).sum())
        ci = binomtest(ok, n).proportion_ci(0.95)
        rows.append(
            dict(
                cohort=name,
                n=n,
                passed=ok,
                lo=ci.low,
                hi=ci.high,
                shifts=group.locatable.sum(),
                localized=group.localized.sum(),
                intact=group.intact.sum(),
                false_alarms=group.false_alarms.sum(),
                duplicates=group.duplicates.sum(),
                abstained=group.abstained.sum(),
            )
        )
    return pd.DataFrame(rows)


def verify_splits(trials, predictions):
    """Reconstruct all eligible folds from the trial ledger without fitting."""
    from .impact import splits

    rows = []
    for _, group in trials.groupby("participant"):
        x = group[group.common].reset_index(drop=True)
        require(
            (group.common == (group.valid_sample & group.valid_onset)).all(),
            "Window intersection",
        )
        for strict in (False, True):
            for train, test in splits(x, strict):
                a, b = x.iloc[train], x.iloc[test]
                if not len(test) or a.truth.nunique() != 10:
                    continue
                require(not set(a.session) & set(b.session), "Session leakage")
                if strict:
                    require(not set(a.position) & set(b.position), "Position leakage")
                lookup = a.groupby("position").truth.first()
                rows.append(
                    b.assign(
                        split="session_position" if strict else "session",
                        n_train=len(train),
                        order_pred=b.position.map(lookup),
                    )
                )
    rebuilt = pd.concat(rows, ignore_index=True)
    same(rebuilt, predictions[rebuilt.columns])


def verify_tables(folder):
    folder = Path(folder)

    def t(n):
        return read(n, folder)

    verify_original()
    old = read("participants", REFERENCE)
    new = t("participants")
    same(
        old,
        old[["dataset", "participant"]].merge(
            new, on=["dataset", "participant"], how="left", validate="one_to_one"
        ),
    )
    require(
        not new.array_sha256.duplicated().any() and len(new) == 48,
        "Recording duplicate or missing",
    )
    s = t("kara_subjects")
    require(set(s.participant) == set(SIZES) and len(s) == 14, "Kara coverage")
    require(
        s.set_index("participant").archive_bytes.to_dict() == SIZES, "Archive sizes"
    )
    require(
        int(s.rows.sum()) == len(t("kara_indices")) and len(t("kara_lists")) == 42,
        "Index ledger",
    )
    require(len(t("kara_members").query("selected")) == 14, "Signal selection")
    for df, n in zip(score(folder), ["summary", "by_fault"]):
        same(df, t(n))
    for df, n in zip(score_methods(folder), ["methods", "faults", "method_subjects"]):
        same(df, t(n))
    same(cohorts(t("method_subjects")), t("cohorts"))
    key = t("benchmark_key")
    basic = t("key")
    require(len(key) == len(new) * 72 and len(basic) == len(new) * 30, "Case counts")
    k1 = key[key.suite.eq("basic")].merge(
        t("benchmark_decisions").query("method=='PhonoEEG-Verify'"),
        on="case",
        validate="one_to_one",
    )
    k2 = basic.merge(t("predictions"), on="case", validate="one_to_one").rename(
        columns={"candidate_sha256": "candidate"}
    )
    k0 = (
        read("key", REFERENCE)
        .merge(read("predictions", REFERENCE), on="case", validate="one_to_one")
        .rename(columns={"candidate_sha256": "candidate"})
    )
    cols = [
        "dataset",
        "participant",
        "kind",
        "candidate",
        "request",
        "status",
        "offset",
    ]

    def sort(x):
        return x[cols].sort_values(cols)

    same(sort(k1), sort(k2))
    same(
        sort(k0),
        sort(k2[~((k2.dataset == "Kara One") & ~k2.participant.isin(PREVIOUS))]),
    )
    for frame, name in zip(
        order_diagnostics(t("kara_indices")), ["kara_gaps", "kara_gap_summary"]
    ):
        same(frame, t(name))
    mm = t("mm08_traces")
    coords = ["phase", "trial", "start", "stop"]
    same(mm[coords], read("mm08_lengths", REFERENCE)[coords])
    trace = t("kara_indices").query("participant=='MM08'")
    sources = mm.merge(trace, on=["start", "stop"], validate="one_to_one")
    require(
        len(sources) == len(mm) == 524
        and sources.source_sha256.eq(sources.signal_sha256).all(),
        "MM08 FDT extracts",
    )
    same(cross_pairs(t("kara_indices")), t("kara_cross_pairs"))
    same(transfer_scores(t("mm16_predictions")), t("mm16_scores"))
    same(probe_summary(t("probe_predictions")), t("probe_summary"))
    rp = t("probe_repeat_predictions")
    require(
        rp.repeat.nunique() == 50 and len(rp) == 50 * 2 * 264, "Repeated split coverage"
    )
    same(
        rp[rp.repeat == 0].drop(columns=["repeat", "split_seed"]),
        t("probe_predictions").query("participant=='MM20'"),
    )
    rep = pd.concat(
        [probe_summary(g).assign(repeat=i) for i, g in rp.groupby("repeat")],
        ignore_index=True,
    )
    same(rep, t("probe_repetitions"))
    same(repeat_stats(rep), t("probe_stability"))
    for _, g in t("probe_splits").groupby(["participant", "fold"]):
        a = g[g.test]
        b = g[g.train_purged]
        exposed = g[g.train_unpurged]
        check = t("probe_predictions")
        check = check.loc[
            (check.participant == g.participant.iloc[0])
            & (check.fold == g.fold.iloc[0])
        ]
        for _, part in check.groupby("model"):
            exact = set(a.loc[a.start.isin(exposed.start), "position"])
            require(
                set(part.position) == set(a.position)
                and set(part.loc[part.exposed, "position"]) == exact,
                "Shared source check",
            )
        require(
            (b.position % 2).value_counts().to_dict()
            == (exposed.position % 2).value_counts().to_dict(),
            "Unequal training class counts",
        )
        require(
            not set((b.position - 1) // 2) & set((a.position - 1) // 2)
            and not set((exposed.position - 1) // 2) & set((a.position - 1) // 2),
            "Trial pair split",
        )
        require(
            not (
                (a.start.to_numpy()[:, None] < b.stop.to_numpy())
                & (a.stop.to_numpy()[:, None] > b.start.to_numpy())
            ).any(),
            "Purge failed",
        )
        require(
            not (g.test & g.train_unpurged).any()
            and g.train_purged.sum() == g.train_unpurged.sum(),
            "Matched sizes",
        )
    order = t("cp_order")
    require(
        len(order) == 80
        and order.order_sha256.nunique() == 1
        and order.run.nunique() == 80
        and order.rows.eq(50).all(),
        "Raw order check",
    )
    trials = t("cp_trials")
    pred = t("cp_predictions")
    require(set(trials.session) == set(r["run"] for r in selected()), "EDF cohort")
    require(trials.groupby("position").truth.nunique().max() == 1, "Order differs")
    verify_splits(trials, pred)
    for split, g in pred.groupby("split"):
        require(
            g.common.all() and (g.groupby("participant").truth.nunique() == 10).all(),
            "Invalid paired sample",
        )
        require(
            (
                g.loc[g.fs == 1000, "sample_pred"] == g.loc[g.fs == 1000, "onset_pred"]
            ).all(),
            "Identical-clock control failed",
        )
        if split == "session_position":
            require(g.order_pred.isna().all(), "Same position leaked")
    for df, n in zip(summarize(pred), ["cp_subjects", "cp_summary"]):
        same(df, t(n))
    for df, n in zip(
        prediction_agreement(pred), ["cp_agreement_subjects", "cp_agreement"]
    ):
        same(df, t(n))
    return t("summary")


def rule_hashes():
    paths = [ROOT / "docs/rq5_extension_protocol.md", ROOT / "temporal_audit/core.py"]
    paths.extend(sorted((ROOT / "rq5plus").glob("*.py")))
    paths.extend(sorted((ROOT / "phono_verify").glob("*.py")))
    paths.extend(
        [
            ROOT / "rq5" / f
            for f in ("controls.py", "archives.py", "followup.py", "events.py")
        ]
    )
    return {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for p in paths
    }


def seal(folder):
    verify_tables(folder)
    manifest = {
        "files": {
            p.name: sha(p)
            for p in sorted(folder.iterdir())
            if p.suffix in (".csv", ".json") and p.name != "manifest.json"
        },
        "rules": rule_hashes(),
    }
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def verify(folder=OUT):
    m = json.loads((folder / "manifest.json").read_text())
    for name, h in m["files"].items():
        require(sha(folder / name) == h, "Changed result " + name)
    require(m["rules"] == rule_hashes(), "Protocol or software has changed")
    return verify_tables(folder)


def run(prefix, kara_base, cp_base, out):
    out.mkdir(parents=True, exist_ok=False)
    signals = list(reference_signals(prefix)) + native(kara_base, out)
    for df, n in zip(run_cases(signals, out), ["summary", "by_fault"]):
        write(df, out / (n + ".csv"))
    score_all(signals, out)
    write(cohorts(read("method_subjects", out)), out / "cohorts.csv")
    for frame, name in zip(
        order_diagnostics(read("kara_indices", out)), ["kara_gaps", "kara_gap_summary"]
    ):
        write(frame, out / (name + ".csv"))
    write(cross_pairs(read("kara_indices", out)), out / "kara_cross_pairs.csv")
    mm08_checks(kara_base / "MM08", out)
    slot_transfer(kara_base / "MM16", out)
    split_sensitivity(kara_base / "MM20", out)
    analyse_cp(cp_base, out)
    seal(out)
    for p in sorted(OUT.glob("*.csv")):
        same(pd.read_csv(p), pd.read_csv(out / p.name))
    print("All reference tables reproduced in", out)
