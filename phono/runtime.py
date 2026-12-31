"""CPU-only balanced execution with bounded task submission and resumable units."""

import importlib.metadata as md
import json
import multiprocessing as mp
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import psutil

from .acquire import OUT, ROOT, digest
from .decoding import cov, predict, prep, project, spectral


def worker():
    try:
        p = psutil.Process()
        if os.name == "nt":
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        elif p.nice() < 5:
            p.nice(5)
    except (psutil.Error, PermissionError):
        pass


def dump(p, x):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps(x, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    os.replace(tmp, p)


def environment():
    try:
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,temperature.gpu",
                "--format=csv",
            ],
            timeout=5,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        gpu = "unavailable"
    libs = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "psutil",
        "h5py",
        "openpyxl",
        "matplotlib",
        "threadpoolctl",
    ]
    return dict(
        os=platform.platform(),
        processor=platform.processor(),
        physical=psutil.cpu_count(False),
        logical=psutil.cpu_count(),
        RAM_GB=round(psutil.virtual_memory().total / 1e9, 2),
        disk_free_GB=round(shutil.disk_usage(ROOT).free / 1e9, 2),
        python=sys.version,
        gpu=gpu,
        backend="CPU",
        threads=1,
        versions={k: md.version(k) for k in libs},
        source={
            p.name: digest(p)
            for p in [*sorted((ROOT / "phono").glob("*.py")), ROOT / "run.py"]
            if p.exists()
        },
    )


def temperature():
    try:
        t = psutil.sensors_temperatures()
        vals = [
            r
            for k, v in t.items()
            if any(s in k.lower() for s in ("cpu", "coretemp", "k10temp"))
            for r in v
            if r.current > 0
        ]
        return max((r.current for r in vals), default=None), any(
            r.high and r.current >= r.high for r in vals
        )
    except (OSError, AttributeError):
        return None, False


def sample():
    m = psutil.virtual_memory()
    p = psutil.Process()
    rss = 0
    for c in [p, *p.children(recursive=True)]:
        try:
            rss += c.memory_info().rss
        except psutil.Error:
            pass
    t, hot = temperature()
    io = psutil.disk_io_counters()
    return dict(
        ts=time.time(),
        cpu=psutil.cpu_percent(),
        rss_GB=rss / 1e9,
        free_GB=m.available / 1e9,
        temp_C=t,
        hot=hot,
        read_B=io.read_bytes if io else None,
        write_B=io.write_bytes if io else None,
    )


def room(s, margin=0.5):
    total = psutil.virtual_memory().total / 1e9
    return (
        not s["hot"]
        and s["free_GB"] > min(12, total * 0.24) + margin
        and s["rss_GB"] < min(45, total * 0.71) - margin
    )


class Monitor:
    def __init__(self, path):
        self.path = path
        self.samples = []
        self.stop = threading.Event()

    def poll(self):
        while not self.stop.is_set():
            self.samples.append(sample())
            self.stop.wait(1)

    def __enter__(self):
        self.t = threading.Thread(target=self.poll, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.t.join()
        self.samples.append(sample())
        dump(self.path, self.samples)


def bench_unit(i):
    rng = np.random.default_rng(i)
    x = rng.normal(size=(40, 62, 680))
    c = cov(prep(x))
    lc = spectral(c)
    out = []
    for j in range(0, 40, 8):
        te = np.arange(j, j + 8)
        tr = np.delete(np.arange(40), te)
        a, b = project(c, lc, tr, te)
        y, d, _ = predict(a, b, tr % 2)
        out.extend([*y, *d])
    return out


def benchmark(cap=8):
    env = environment()
    t, _ = temperature()
    cap = max(
        1,
        min(
            cap,
            env["physical"] or 2,
            int(0.8 * env["logical"]),
            4 if t is None else cap,
        ),
    )
    rows = []
    for n in [k for k in (1, 2, 4, 6, 8, 12, 16) if k <= cap]:
        if not room(sample(), n * 0.45):
            break
        with Monitor(OUT / f"bench_{n}.json") as mon:
            with ProcessPoolExecutor(
                n, mp_context=mp.get_context("spawn"), initializer=worker
            ) as pool:
                list(pool.map(bench_unit, range(n)))
                runs = []
                for rep in range(2):
                    start = time.perf_counter()
                    vals = np.asarray(list(pool.map(bench_unit, range(12))))
                    runs.append(time.perf_counter() - start)
                    if n == 1 and rep == 0:
                        baseline = vals
                    if not np.allclose(vals, baseline, rtol=1e-9, atol=1e-10):
                        raise ValueError("Benchmark mismatch")
        sec = float(np.median(runs))
        safe = all(room(s, 0) for s in mon.samples)
        rows.append(
            dict(
                jobs=n,
                seconds=sec,
                runs=runs,
                safe=safe,
                speedup=rows[0]["seconds"] / sec if rows else 1,
                max_rss_GB=max(s["rss_GB"] for s in mon.samples),
                equivalent=True,
            )
        )
        print(rows[-1], flush=True)
        if not safe:
            break
    ok = [r for r in rows if r["safe"]]
    if not ok:
        raise RuntimeError("Insufficient resources for calibration")
    best = min(r["seconds"] for r in ok)
    choice = min(r["jobs"] for r in ok if r["seconds"] <= best * 1.05)
    dump(OUT / "benchmark.json", dict(hardware=env, results=rows, selected=choice))
    return choice


def batch(fn, items, jobs, label, margin=0.5):
    """One pending unit per worker. Workers commit their own checkpoints."""
    tasks = list(items)
    live = {}
    limit = jobs
    state = {str(k): "pending" for k in tasks}
    report = OUT / (label + "_status.json")
    start = time.monotonic()

    def write():
        dump(
            report,
            dict(
                tasks=state,
                elapsed=time.monotonic() - start,
                initial=jobs,
                final_limit=limit,
            ),
        )

    write()
    try:
        with ProcessPoolExecutor(
            jobs, mp_context=mp.get_context("spawn"), initializer=worker
        ) as pool:
            stall = None
            high = 0
            psutil.cpu_percent()
            while tasks or live:
                s = sample()
                high = high + 1 if s["cpu"] > 85 else 0
                if s["hot"] or high >= 5 or not room(s, margin):
                    limit = max(1, limit - 1)
                    high = 0
                while tasks and len(live) < limit and room(s, margin * (len(live) + 1)):
                    k = tasks.pop(0)
                    state[str(k)] = "running"
                    live[pool.submit(fn, k)] = k
                if not live:
                    if stall is None:
                        stall = time.monotonic()
                    if time.monotonic() - stall > 30:
                        raise RuntimeError(
                            "Resource pressure. Resume when memory/temperature permits."
                        )
                    time.sleep(1)
                    continue
                stall = None
                done, _ = wait(live, timeout=2, return_when=FIRST_COMPLETED)
                for f in done:
                    k = live.pop(f)
                    try:
                        f.result()
                    except Exception as e:
                        state[str(k)] = "error " + repr(e)
                        raise
                    state[str(k)] = "done"
                    print(label, k, "remaining", len(tasks) + len(live), flush=True)
                    write()
    finally:
        for k in live.values():
            state[str(k)] = "check on resume"
        write()
