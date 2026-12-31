"""Trace MSEEG epoch coordinates or compare exported epochs with a continuous signal."""
import argparse
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("trace", "mseeg-raw", "generic"))
    parser.add_argument("--results", type=Path, default=root / "outputs/continuous/0e52350bbf8d5025")
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--out", type=Path, default=root / "outputs/temporal_audit")
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=2,
                        help="Upper limit. MSEEG raw checks use at most two workers.")
    for name in ("signal", "epochs", "events", "boundaries"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.step == "trace":
        from temporal_audit.mseeg import trace
        result = trace(args.results, args.out)
    elif args.step == "mseeg-raw":
        from temporal_audit.mseeg import run_mseeg
        result = run_mseeg(args.data, args.results, args.out, args.workers)
    else:
        from temporal_audit.generic import run_generic
        if not (args.signal and args.epochs and args.events):
            parser.error("generic requires --signal, --epochs and --events")
        result = run_generic(args.signal, args.epochs, args.events, args.out, args.boundaries)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
