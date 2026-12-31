"""PhonoEEG-Verify | VS Code & CLI. See README.md for the workflow."""

import os

for var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[var] = "1"

import argparse
import multiprocessing as mp
import time
from phono.acquire import ROOT, OUT, acquire
from phono.runtime import Monitor, benchmark, dump, environment, worker


def main():
    mp.freeze_support()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step",
        choices=[
            "pilot",
            "test",
            "bench",
            "simulate",
            "integration",
            "offline",
            "inventory",
            "fetch",
            "focal",
            "epochs",
            "continuous",
            "figures",
        ],
        nargs="?",
        default="test",
    )
    parser.add_argument(
        "--scope",
        choices=["epochs", "all"],
        default="epochs",
        help="Fetch only public imagination epochs or the full analysis inputs",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        choices=[1, 2, 4, 6, 8, 12, 16],
        help="Upper bound on benchmark candidates",
    )
    parser.add_argument(
        "--unit-uv",
        action="store_true",
        help="Enable amplitude sensitivities only after verifying microvolt scale",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Simulate 5 seeds per frequency instead of 100",
    )
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O to preserve assertions")
    worker()
    OUT.mkdir(exist_ok=True)
    step = args.step
    start = time.monotonic()
    meta = environment()
    meta.update(stage=step, settings=vars(args), status="running", seed=31031)
    report = OUT / (step + "_run.json")
    dump(report, meta)
    try:
        with Monitor(OUT / (step + "_monitor.json")):
            if step in [
                "bench",
                "offline",
                "simulate",
                "epochs",
                "focal",
                "continuous",
            ]:
                jobs = benchmark(args.max_workers)
                meta["selected_workers"] = jobs
                print("Balanced profile | workers:", jobs, flush=True)
            if step in ["test", "offline"]:
                import unittest

                tests = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
                with (OUT / "tests.log").open("w", encoding="utf-8") as f:
                    result = unittest.TextTestRunner(stream=f, verbosity=2).run(tests)
                print((OUT / "tests.log").read_text(encoding="utf-8"))
                if not result.wasSuccessful():
                    raise RuntimeError("Test failure")
            if step in ["pilot", "offline"]:
                from phono.analysis import history

                history()
            if step in ["integration", "offline"]:
                from phono.fixture import artificial

                artificial()
            if step in ["simulate", "offline"]:
                from phono.simulation import simulation

                simulation(jobs, n=5 if args.quick else 100)
            if step in ["fetch", "inventory"]:
                rows = acquire(args.scope if step == "fetch" else "none")
                wanted = [
                    r for r in rows if args.scope == "all" or r["name"] == "imagine.zip"
                ]
                if step == "fetch" and any(r["status"] != "verified" for r in wanted):
                    raise RuntimeError(
                        "Missing or unverified files. See outputs/inventory.json and README.md."
                    )
            if step in ["epochs", "focal", "continuous"]:
                from phono.experiment import real_data

                real_data(jobs, step, args.unit_uv)
            if step in ["pilot", "offline", "simulate", "figures"]:
                from phono.report import figures

                figures()
        meta["status"] = "completed"
    except BaseException as e:
        meta.update(status="interrupted_or_failed", error=repr(e))
        raise
    finally:
        meta["seconds"] = time.monotonic() - start
        dump(report, meta)
    print("Finished", step, "| outputs/", flush=True)


if __name__ == "__main__":
    main()
