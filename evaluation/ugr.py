"""Fetch narrow OSF EDF ranges for the silent P/T contrast; verify the range ledger."""

import argparse, json, urllib.request, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from rq5.fetch import fetch
from rq5.events import read_edf, digest


def get(base, subject, source):
    run = subject + "_ses-01_task-VCV_run-01"
    ev, ed = [source["cache/" + run + s] for s in ("_events.tsv", "_eeg.edf")]
    for row in (ev, ed):
        fetch(base, row)
    h = (base / ed["path"]).read_bytes()
    _, fs, sec, size = read_edf(h)
    header = int(h[184:192])
    step = (size - header) // sec
    assert fs == 1000 and int(h[252:256]) == 65 and ed["total"] == size
    d = pd.read_csv(base / ev["path"], sep="\t")
    q = d[
        d.trial_type.str.fullmatch(
            "SilentSyllablesExperimentStartSpeech:(Audio|Text)_[PT][AEIOU]"
        )
    ].copy()
    q["token"] = q.trial_type.str.split("_").str[-1]
    assert (
        len(q) == 20 and q.token.nunique() == 10 and q.token.value_counts().eq(2).all()
    )
    rows = []
    url = ed["url"]
    for i, r in q.iterrows():
        t = int(r["sample"])
        start = t - 500
        a, b = start // fs, (start + 1999) // fs + 1
        left, right = header + a * step, header + b * step - 1
        p = base / (subject + "_" + str(i) + ".bin")
        if not p.exists():
            for trial in range(3):
                try:
                    req = urllib.request.Request(
                        url,
                        headers={
                            "Range": f"bytes={left}-{right}",
                            "Accept-Encoding": "identity",
                        },
                    )
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        if (
                            resp.status != 206
                            or resp.headers.get("Content-Range")
                            != f"bytes {left}-{right}/{size}"
                        ):
                            raise ValueError("range")
                        raw = resp.read(right - left + 2)
                        if len(raw) != right - left + 1:
                            raise IOError("short")
                        url = resp.geturl()
                    p.write_bytes(raw)
                    break
                except Exception:
                    url = ed["url"]
                    if trial == 2:
                        raise
                    time.sleep(1 + trial)
        raw = p.read_bytes()
        if len(raw) != right - left + 1:
            raise IOError(p.name)
        rows.append(
            dict(
                participant=subject,
                trial=i,
                token=r.token,
                onset=t,
                first=left,
                last=right,
                sha256=digest(raw),
                stride=step // 2,
                offset=start - a * fs,
            )
        )
    pd.DataFrame(rows).to_csv(base / (subject + ".csv"), index=False)
    print("verified", subject, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = ap.parse_args()
    src = {
        r["path"]: r
        for r in json.loads(Path("results/rq5/sources.json").read_text())["inputs"]
    }
    subjects = sorted(
        {
            p.split("/")[1][:6]
            for p in src
            if p.endswith("_events.tsv") and "VCV" in p and "_ses-01_" in p
        }
    )

    def run(s):
        try:
            get(args.base, s, src)
        except Exception as e:
            print("Unavailable", s, type(e).__name__, flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(run, subjects))
    if any(not (args.base / (s + ".csv")).is_file() for s in subjects):
        raise RuntimeError("Incomplete UGR cohort")


if __name__ == "__main__":
    main()
