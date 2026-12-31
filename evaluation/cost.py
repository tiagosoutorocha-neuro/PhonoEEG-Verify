"""Matched array operations. Each workload and method runs in a fresh process."""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import time, json, platform, argparse, subprocess, sys, tempfile, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import psutil
from temporal_audit.core import extract, locate_exact
from rq5plus.bench import exhaustive

cases = {
    "small": (32, 500, 1, 100),
    "medium": (64, 500, 10, 500),
    "large": (128, 1000, 30, 1000),
}
methods = ["PhonoEEG-Verify", "NumPy", "MNE", "Neo"]


def run(case, method, workers, reps, file):
    start = time.perf_counter()
    p = psutil.Process()
    peak = [0]
    end = threading.Event()

    def sample():
        while not end.is_set():
            peak[0] = max(
                peak[0],
                p.memory_info().rss
                + sum(
                    c.memory_info().rss
                    for c in p.children(recursive=True)
                    if c.is_running()
                ),
            )
            end.wait(0.01)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    ch, fs, minutes, n = cases[case]
    length = fs // 2
    t = time.perf_counter()
    x = np.load(file)
    load = time.perf_counter() - t
    starts = np.linspace(10, x.shape[1] - length - 5, n, dtype=int)
    declared = starts + (np.arange(n) % 4 == 1) * 3
    z = np.stack([x[:, i : i + length] for i in starts])
    z[2::4, 0, 1] += 10
    t = time.perf_counter()
    if method == "MNE":
        import mne

        source = x.astype(float)
        raw = mne.io.RawArray(
            source, mne.create_info(ch, fs, "eeg"), copy="info", verbose=False
        )

        def clip(i):
            return raw.get_data(start=i, stop=i + length)
    elif method == "Neo":
        import neo, quantities as pq

        raw = neo.AnalogSignal(x.T, units=pq.uV, sampling_rate=fs * pq.Hz)
        source = raw.magnitude.T

        def clip(i):
            return raw.time_slice(i / fs * pq.s, (i + length) / fs * pq.s).magnitude.T
    else:
        source = x

        def clip(i):
            return (
                extract(x, i, length) if method == methods[0] else x[:, i : i + length]
            )

    setup = time.perf_counter() - t
    out = []
    for tier in ["equality", "search"]:

        def one(j):
            i = int(declared[j])
            eq = np.array_equal(clip(i), z[j])
            if tier == "equality":
                return eq
            hits = (
                locate_exact(source, z[j])
                if method == methods[0]
                else exhaustive(source, z[j], ())
            )
            return eq, hits

        expected = [
            (j % 4 in (0, 3), [] if j % 4 == 2 else [int(starts[j])]) for j in range(n)
        ]
        if tier == "equality":
            expected = [v[0] for v in expected]
        for k in range(reps + 1):
            t = time.perf_counter()
            if workers == 1:
                got = list(map(one, range(n)))
            else:
                with ThreadPoolExecutor(workers) as pool:
                    got = list(pool.map(one, range(n)))
            elapsed = time.perf_counter() - t
            if got != expected:
                raise ValueError((case, method, tier, "inequivalent"))
            if k:
                out.append(
                    dict(
                        workload=case,
                        channels=ch,
                        fs=fs,
                        minutes=minutes,
                        epochs=n,
                        method=method,
                        workers=workers,
                        tier=tier,
                        repeat=k,
                        seconds=elapsed,
                        load_s=load,
                        setup_s=setup,
                        epochs_per_s=n / elapsed,
                        equivalent=True,
                    )
                )
    end.set()
    monitor.join()
    total = time.perf_counter() - start
    for r in out:
        r["peak_MiB"] = peak[0] / 2**20
        r["batch_seconds"] = total
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--child", nargs=4)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.child:
        c, m, w, f = args.child
        args.out.write_text(json.dumps(run(c, m, int(w), args.reps, f)))
        return
    args.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(2718)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "signal.npy"
        o = Path(tmp) / "part.json"
        for c, (ch, fs, mins, n) in cases.items():
            if args.quick and c != "small":
                continue
            data = rng.standard_normal((ch, fs * 60 * mins), dtype=np.float32)
            np.save(f, data)
            del data
            jobs = [(m, "1") for m in methods] + [(methods[0], w) for w in ("2", "4")]
            rng.shuffle(jobs)
            for m, w in jobs:
                print(c, m, w, flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "evaluation.cost",
                        str(o),
                        "--child",
                        c,
                        m,
                        w,
                        str(f),
                        "--reps",
                        str(args.reps),
                    ],
                    check=True,
                )
                rows.extend(json.loads(o.read_text()))
                pd.DataFrame(rows).to_csv(args.out / "benchmark_runs.csv", index=False)
    df = pd.DataFrame(rows)
    df.groupby(["workload", "tier", "method", "workers"]).agg(
        median_s=("seconds", "median"),
        q25=("seconds", lambda v: v.quantile(0.25)),
        q75=("seconds", lambda v: v.quantile(0.75)),
        peak_MiB=("peak_MiB", "max"),
        epochs_per_s=("epochs_per_s", "median"),
    ).reset_index().to_csv(args.out / "benchmark_summary.csv", index=False)
    from importlib.metadata import version

    (args.out / "environment.json").write_text(
        json.dumps(
            dict(
                system=platform.system(),
                arch=platform.machine(),
                cpu=platform.processor()
                or (
                    next(
                        (
                            l.split("\t")[-1].strip()
                            for l in Path("/proc/cpuinfo").read_text().splitlines()
                            if l.startswith("model name")
                        ),
                        "unavailable",
                    )
                    if Path("/proc/cpuinfo").exists()
                    else "unavailable"
                ),
                ram_gib=round(psutil.virtual_memory().total / 2**30, 2),
                logical_cpus=os.cpu_count(),
                python=platform.python_version(),
                packages={
                    m: version(m)
                    for m in [
                        "numpy",
                        "scipy",
                        "pandas",
                        "psutil",
                        "mne",
                        "neo",
                        "scikit-learn",
                    ]
                },
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
