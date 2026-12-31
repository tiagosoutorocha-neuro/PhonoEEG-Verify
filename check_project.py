"""Run offline checks. Each test suite has its own import namespace."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for tests in ("tests", "temporal_audit/tests"):
        subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", tests, "-v"],
                       env=env, cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-B", "-m", "manuscript.tables", "--check"],
                   env=env, cwd=ROOT, check=True)
    print("Offline tests and MSEEG reference checks passed.")


if __name__ == "__main__":
    main()
