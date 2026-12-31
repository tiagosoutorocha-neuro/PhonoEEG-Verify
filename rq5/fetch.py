"""Only retrieve the exact versioned byte ranges recorded in the input ledger."""

import hashlib
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .full import unpack


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(root, row):
    dest = root / row["path"]
    if not dest.resolve().is_relative_to(root.resolve()):
        raise ValueError("Unsafe path")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if sha(dest) != row["sha256"]:
            raise ValueError(f"Changed input {dest}. Move it aside before retrying.")
        return
    size = row["bytes"]
    start = row["offset"]
    headers = {"Accept-Encoding": "identity"}
    if start is not None:
        stop = start + size - 1
        headers["Range"] = f"bytes={start}-{stop}"
    for k in range(3):
        tmp = None
        try:
            req = urllib.request.Request(row["url"], headers=headers)
            with urllib.request.urlopen(req, timeout=150) as r:
                if start is not None and (
                    r.status != 206
                    or r.headers.get("Content-Range")
                    != f"bytes {start}-{stop}/{row['total']}"
                ):
                    raise ValueError("Unexpected HTTP range " + str(dest))
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
                    tmp = Path(f.name)
                    left = size
                    while left:
                        b = r.read(min(left, 1024**2))
                        if not b:
                            raise IOError("Short source response")
                        f.write(b)
                        left -= len(b)
            if sha(tmp) != row["sha256"]:
                raise ValueError("Changed source " + str(dest))
            tmp.replace(dest)
            return
        except (OSError, ValueError):
            if k == 2:
                raise
            time.sleep(3 * (k + 1))
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)


class Blocks:
    def __init__(self, paths):
        self.paths = iter(paths)
        self.handle = None

    def read(self, n):
        while True:
            if self.handle is None:
                path = next(self.paths, None)
                if path is None:
                    return b""
                self.handle = path.open("rb")
            b = self.handle.read(n)
            if b:
                return b
            self.handle.close()
            self.handle = None


def prepare(root, manifest, workers):
    with ThreadPoolExecutor(max_workers=min(4, max(1, workers))) as pool:
        list(pool.map(lambda item: fetch(root, item), manifest["inputs"]))
    for s in ["MM08", "MM15", "MM20"]:
        target = root / ((s.lower() if s == "MM08" else s) + "full")
        checks = manifest["members"][s]
        if not all(
            (target / k).is_file() and sha(target / k) == v for k, v in checks.items()
        ):
            paths = [
                root / r["path"]
                for r in manifest["inputs"]
                if r["path"].startswith(s + "/")
            ]
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                stream = Blocks(paths)
                try:
                    unpack(stream, Path(tmp))
                finally:
                    if stream.handle:
                        stream.handle.close()
                target.mkdir(exist_ok=True)
                for k, v in checks.items():
                    if Path(k).name != k or sha(Path(tmp) / k) != v:
                        raise ValueError(k)
                    if (target / k).exists() and sha(target / k) != v:
                        raise ValueError("Existing member differs: " + k)
                    (Path(tmp) / k).replace(target / k)
