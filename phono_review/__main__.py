"""Optional report and human-approved event reconciliation."""

import argparse, json, html
from pathlib import Path
import numpy as np
import pandas as pd
from phono_verify import audit_files
from temporal_audit.checksums import hash_file


def report(out):
    d = pd.read_csv(out / "evidence.csv", dtype={"id": str}, keep_default_na=False)
    summary = json.loads((out / "summary.json").read_text())
    unsafe = d.origin_basis.ne("verified")
    overlap = d.get("split_conflict", pd.Series(False, index=d.index))
    clock = d.get("conflict", pd.Series(False, index=d.index))
    d["action"] = np.select(
        [unsafe, overlap, clock | d.status.ne("agree")],
        ["Quarantine", "Regroup before fitting", "Check timing"],
        default="Verify event log",
    )
    d["offset_ms"] = (
        pd.to_numeric(d.offset_samples, errors="coerce") * 1000 / summary["fs"]
        if summary["fs"]
        else np.nan
    )
    d["group_status"] = np.where(
        d.groupby("source_group").origin_basis.transform(
            lambda a: a.ne("verified").any()
        ),
        "provisional",
        "verified",
    )
    d[
        [
            "id",
            "start",
            "stop",
            "source_group",
            "origin_basis",
            "group_status",
            "overlap",
        ]
        + (["split", "split_conflict"] if "split" in d else [])
    ].to_csv(out / "source_groups.csv", index=False)
    cols = (
        [
            "id",
            "status",
            "expected_start",
            "observed_start",
            "offset_samples",
            "offset_ms",
            "source_group",
        ]
        + [s for s in ["split_conflict", "conflict"] if s in d]
        + ["action", "next_check"]
    )
    queue = d[unsafe | overlap | clock | d.status.ne("agree")]
    queue[cols].to_csv(out / "review_queue.csv", index=False)
    body = d[cols].to_html(index=False, escape=True, na_rep="—", border=0)
    stats = " · ".join(f"{html.escape(k)} {v}" for k, v in summary["states"].items())
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EEG epoch audit</title><style>body{{font:16px/1.5 Arial,sans-serif;color:#183549;margin:4vw}}h1{{line-height:1.1}}section{{overflow:auto}}table{{border-collapse:collapse;font-size:14px}}th,td{{padding:.6rem;text-align:left;border-bottom:1px solid #cad5dd}}th{{background:#125865;color:white}}tr:nth-child(even){{background:#edf6f6}}td:last-child{{min-width:16rem}}p{{max-width:85ch}}</style>
<h1>EEG epoch audit</h1><h2>{len(queue)} of {len(d)} epochs need review</h2><p>{stats}</p>
<p>Split conflicts (rows) {summary["split_conflict_rows"] if "split" in d else "not tested"} · Clock conflicts {summary["clock_conflicts"] if "conflict" in d else "not tested"} · Provisional origins {unsafe.sum()}</p>
<p>Offsets equal observed minus declared start. A negative value means an earlier window. An exact match establishes the source only. Confirm event time independently. Keep connected intervals together within each recording. Quarantine unresolved origins even when no overlap was flagged.</p>
<section>{body}</section><p>See evidence.csv for the full record and summary.json for input hashes. A change to metadata never changes the EEG samples.</p></html>"""
    (out / "report.html").write_text(page, encoding="utf8")
    return d


def run(
    signal, epochs, events, out, boundaries=None, fs=None, reference=None, apply=False
):
    if apply and reference is None:
        raise ValueError("Independent timing evidence required")
    if fs is not None and (fs <= 0 or not np.isfinite(fs)):
        raise ValueError("Invalid sampling rate")
    events = Path(events)
    out = Path(out)
    d = pd.read_csv(events, dtype={"id": str})
    if "onset" in d and not np.isfinite(d.onset).all():
        raise ValueError("Invalid onset")
    if reference:
        if not fs:
            raise ValueError("Supply fs with timing evidence")
        e = pd.read_csv(reference, dtype={"id": str}, keep_default_na=False)
        if e.id.duplicated().any() or not set(e.id) <= set(d.id):
            raise ValueError("Unknown or duplicate ID")
        if (
            not pd.api.types.is_integer_dtype(e.verified_start)
            or e.source.astype(str).str.strip().eq("").any()
        ):
            raise ValueError("Invalid evidence")
        if not e.approved.isin(["yes", "no"]).all():
            raise ValueError("Expected yes or no")
    audit_files(signal, epochs, events, out, boundaries, fs)
    a = report(out)
    if not reference:
        return
    t = a.merge(e, on="id", validate="one_to_one")
    ok = (t.status == "shifted") & (
        pd.to_numeric(t.observed_start, errors="coerce") == t.verified_start
    )
    if "onset" in t:
        ok &= (t.onset * fs - t.verified_start).abs() <= 0.50000001
    proposal = t.loc[
        ok, ["id", "expected_start", "verified_start", "source", "approved"]
    ].copy()
    proposal["evidence_sha256"] = hash_file(Path(reference))
    proposal["reason"] = "Unique epoch origin corroborated by supplied event record"
    proposal.to_csv(out / "proposed_corrections.csv", index=False)
    if not apply:
        return
    accepted = proposal[proposal.approved == "yes"].set_index("id").verified_start
    if accepted.empty:
        raise ValueError("No eligible approved corrections")
    changed = d.id.isin(accepted.index)
    d = pd.read_csv(events, dtype=str, keep_default_na=False)
    d.loc[changed, "expected_start"] = d.loc[changed, "id"].map(accepted).astype(str)
    updated = out / "corrected_events.csv"
    d.to_csv(updated, index=False)
    run(signal, epochs, updated, out / "recheck", boundaries, fs)
    recheck = pd.read_csv(out / "recheck/evidence.csv", dtype={"id": str})
    if not recheck.loc[recheck.id.isin(accepted.index), "status"].eq("agree").all():
        raise ValueError("Corrected events failed recheck")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["signal", "epochs", "events", "out", "boundaries", "reference"]:
        p.add_argument(
            "--" + name, type=Path, required=name not in ["boundaries", "reference"]
        )
    p.add_argument("--fs", type=float)
    p.add_argument("--apply", action="store_true")
    args = p.parse_args()
    run(**vars(args))
    print(args.out / "report.html")


if __name__ == "__main__":
    main()
