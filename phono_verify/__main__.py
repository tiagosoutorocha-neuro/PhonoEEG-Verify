"""PhonoEEG-Verify command line."""

from pathlib import Path
import argparse, json
from . import audit_files, check_clocks, intervals, __version__


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    a = p.add_subparsers(dest="cmd", required=True)
    b = a.add_parser("audit", help="Exact signal audit on one recording")
    for name in ["signal", "epochs", "events", "out"]:
        b.add_argument("--" + name, required=True, type=Path)
    b.add_argument("--fs", type=float)
    b.add_argument("--boundaries", type=Path)
    i = a.add_parser("intervals", help="Group overlapping ranges from one source")
    c = a.add_parser("clocks", help="Compare onset and sample columns")
    for sub in [i, c]:
        sub.add_argument("csv", type=Path)
        sub.add_argument("--samples", type=int)
        sub.add_argument("--out", type=Path, required=True)
    c.add_argument("--fs", type=float, required=True)
    args = vars(p.parse_args())
    cmd = args.pop("cmd")
    if cmd == "audit":
        print(json.dumps(audit_files(**args), indent=2))
        return
    import pandas as pd

    d = pd.read_csv(args["csv"], dtype={"id": str})
    if "recording" in d and d.recording.nunique(dropna=False) != 1:
        raise ValueError("Use one recording at a time")
    if cmd == "intervals":
        res = intervals(d, args["samples"])
    else:
        res = check_clocks(d, args["fs"], args["samples"])
    res.to_csv(args["out"], mode="x", index=False)
    print(f"Checked {len(res)} rows. Output {args['out']}")


if __name__ == "__main__":
    main()
