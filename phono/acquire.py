"""Public v1 files. No script from the download is executed."""

import hashlib
import io
import json
import os
import re
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PILOT = ROOT / "private/pilot/resultados"
OUT = ROOT / "outputs"
URL = "https://zenodo.org/records/10797879/files/"
MD5 = dict(
    line.split()
    for line in Path(__file__).with_name("md5.txt").read_text().splitlines()
)
SUBS = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]


def original(n):
    return {
        "imagine.zip": "prepocessed_imagine state.zip",
        "code.zip": "preprocessing code.zip",
    }.get(n, re.sub(r"^(S\d+)\.", r"\1-mono-0.5-70 ICA ALL.", n))


def digest(p, kind="sha256"):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, kind).hexdigest()


def path(n):
    p = DATA / n
    return p if p.exists() or not (DATA / original(n)).exists() else DATA / original(n)


def check(n):
    p = path(n)
    if digest(p, "md5") != MD5[n]:
        raise ValueError("MD5 mismatch: " + n)
    return p


def acquire(scope):
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)

    def get(n):
        p = path(n)
        row = dict(
            name=n,
            source=original(n),
            md5=MD5[n],
            doi="10.5281/zenodo.10797879",
            utc=datetime.now(timezone.utc).isoformat(),
            status="absent",
        )
        try:
            if not p.exists() and (
                scope == "all" or scope == "epochs" and n == "imagine.zip"
            ):
                tmp = p.with_suffix(p.suffix + ".part")
                if shutil.disk_usage(DATA).free < 1_500_000_000:
                    raise OSError("Insufficient free space")
                with (
                    urlopen(URL + quote(original(n)) + "?download=1", timeout=90) as r,
                    tmp.open("wb") as f,
                ):
                    shutil.copyfileobj(r, f, 1024 * 1024)
                if digest(tmp, "md5") != MD5[n]:
                    raise ValueError("MD5 mismatch")
                os.replace(tmp, p)
            if p.exists():
                row["bytes"] = p.stat().st_size
                check(n)
                row["status"] = "verified"
        except (OSError, ValueError) as exc:
            row["status"] = str(exc)
        print(n, row["status"], flush=True)
        return row

    with ThreadPoolExecutor(2) as ex:
        rows = list(ex.map(get, MD5))
    (OUT / "inventory.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def unpack(a):
    import h5py

    seen = set()
    with zipfile.ZipFile(check("imagine.zip")) as z:
        for name in z.namelist():
            if not name.endswith(".mat"):
                continue
            s = int(re.search(r"-s(\d+)-", name).group(1))
            if s in seen or s not in SUBS:
                raise ValueError(name)
            seen.add(s)
            q = a[a.s == s].sort_values("idx_mat")
            dst = DATA / f"S{s}.npy"
            if dst.exists():
                x = np.load(dst, mmap_mode="r")
            else:
                with h5py.File(io.BytesIO(z.read(name))) as f:
                    for k, c in [("vowel_label", "v"), ("tone_label", "tom")]:
                        if not np.array_equal(f[k][:].ravel(), q[c]):
                            raise ValueError((s, k))
                    x = f["eeg_data"][:].T.copy()
            if x.shape != (len(q), 62, 1100) or not np.isfinite(x).all():
                raise ValueError(s)
            if [
                hashlib.sha256(e.tobytes()).hexdigest() for e in x
            ] != q.hash_mat.tolist():
                raise ValueError(f"S{s} epoch hash mismatch")
            if not dst.exists():
                tmp = dst.with_suffix(".tmp.npy")
                np.save(tmp, x)
                os.replace(tmp, dst)
            del x
    if seen != set(SUBS):
        raise ValueError("Missing matrices")
