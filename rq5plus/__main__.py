"""Extended RQ5. Offline checks by default, explicit download for full source replay."""

from pathlib import Path
from datetime import datetime
import argparse
from .release import verify, read, ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", nargs="?", default="check", choices=["check", "fetch", "replay"]
    )
    p.add_argument("--cache", type=Path, default=ROOT / "data_external" / "rq5_v2")
    p.add_argument("--academic-use", action="store_true")
    p.add_argument("--workers", type=int, default=2, choices=[1, 2, 3, 4])
    args = p.parse_args()
    result = verify()
    print(
        result[
            [
                "dataset",
                "participants",
                "detected",
                "faults",
                "false_alarms",
                "abstained",
                "exact",
            ]
        ].to_string(index=False)
    )
    print(read("cp_summary").round(3).to_string(index=False))
    if args.action == "check":
        print("Extended RQ5 tables verified offline. No refitting or downloads.")
        return
    if not args.academic_use:
        p.error(
            "See the source terms in docs/validation.md and confirm eligible use with --academic-use."
        )
    from .impact import retrieve
    from .fetch import download
    from .bench import reference_signals
    from .release import run
    from threadpoolctl import threadpool_limits

    base = args.cache.resolve()
    base.mkdir(parents=True, exist_ok=True)
    kara = base / "kara"
    cp = base / "cp"
    prefix = base / "prefix"
    list(reference_signals(prefix, download=True))
    retrieve(cp, args.workers)
    download(kara, args.workers)
    import json

    for r in read("kara_subjects").itertuples():
        if (
            json.loads((kara / r.participant / "source.json").read_text())["sha256"]
            != r.archive_sha256
        ):
            raise ValueError(
                "Archive differs from the released source " + r.participant
            )
    if args.action == "fetch":
        from .kara import read_manifest

        for s in read("kara_subjects").participant:
            read_manifest(kara / s)
        print("Cache verified", base)
        return
    out = (
        ROOT / "outputs" / "rq5_extended" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    with threadpool_limits(1):
        run(prefix, kara, cp, out)


if __name__ == "__main__":
    main()
