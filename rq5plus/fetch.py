"""Kara One streaming reader. Only local, generated member names are written."""

from pathlib import Path
import concurrent.futures as cf, hashlib, time, json, tarfile, urllib.request as u, os

URL = "https://www.cs.toronto.edu/~complingweb/data/karaOne/"
BLOCK = 64 * 1024**2
SIZES = {
    "MM05": 2185187287,
    "MM09": 1680491378,
    "MM08": 2406099915,
    "MM10": 1795507310,
    "MM12": 2267226428,
    "MM11": 1965955198,
    "MM15": 1267824862,
    "MM14": 2235746733,
    "MM16": 1294645285,
    "MM19": 1441329114,
    "MM18": 1312049275,
    "MM20": 1353503916,
    "P02": 2349558720,
    "MM21": 1269040318,
}


def chunk(s, start, cache):
    n = SIZES[s]
    end = min(n, start + BLOCK) - 1
    if cache:
        p = Path(cache) / s / f"{start:09d}"
        if p.is_file() and p.stat().st_size == end - start + 1:
            return p.read_bytes()
    pieces = []
    for i in range(10):
        try:
            with u.urlopen(
                u.Request(
                    URL + s + ".tar.bz2",
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "Accept-Encoding": "identity",
                    },
                ),
                timeout=110,
            ) as r:
                if (
                    r.status != 206
                    or r.headers.get("Content-Range") != f"bytes {start}-{end}/{n}"
                ):
                    raise ValueError(str(r.headers.get("Content-Range")))
                while start <= end:
                    piece = r.read(min(2**20, end - start + 1))
                    if not piece:
                        raise IOError("short range")
                    pieces.append(piece)
                    start += len(piece)
            return b"".join(pieces)
        except Exception as e:
            print(s, start, e, flush=True)
            if i == 9:
                raise
            time.sleep(1 + 2 * i)


class Stream:
    def __init__(self, s, executor, cache):
        self.s = s
        self.digest = hashlib.sha256()
        self.buf = memoryview(b"")
        self.pos = 0
        self.pending = (
            executor.submit(chunk, s, i, cache) for i in range(0, SIZES[s], BLOCK)
        )
        self.queue = [next(self.pending), next(self.pending)]

    def read(self, n):
        if not self.buf:
            if not self.queue:
                return b""
            b = self.queue.pop(0).result()
            more = next(self.pending, None)
            if more:
                self.queue.append(more)
            self.digest.update(b)
            self.buf = memoryview(b)
            self.pos += len(b)
            print(self.s, self.pos, flush=True)
        out = self.buf[:n].tobytes()
        self.buf = self.buf[n:]
        return out


def fetch_one(job):
    root, s, cache = job
    folder = Path(root) / s
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "source.json").exists():
        return s
    files = []
    stored = set()
    with cf.ThreadPoolExecutor(2) as pool:
        stream = Stream(s, pool, cache)
        with tarfile.open(fileobj=stream, mode="r|bz2", bufsize=2**20) as tar:
            for x in tar:
                if not x.isfile():
                    continue
                name = x.name.split("/")[-1].lower()
                ext = name.rsplit(".", 1)[-1]
                if ext not in ("fdt", "set", "cnt", "txt", "mat", "edf", "bdf", "csv"):
                    continue
                if x.size > 2 * 1024**3:
                    raise ValueError(x.name)
                keep = (
                    ext == "fdt"
                    and "fdt" not in stored
                    or ext == "cnt"
                    and "cnt" not in stored
                    and "fdt" not in stored
                    or ext in ("txt", "csv", "set", "mat")
                    and x.size < 40 * 1024**2
                    or name == "epoch_data.mat"
                    and s == "MM08"
                )
                p = folder / f"{len(files):04d}.{ext}"
                h = hashlib.sha256()
                with (
                    tar.extractfile(x) as src,
                    p.open("wb") if keep else open(os.devnull, "wb") as dst,
                ):
                    while data := src.read(2**20):
                        h.update(data)
                        if keep:
                            dst.write(data)
                if keep:
                    stored.add(ext)
                files.append(
                    dict(
                        name=x.name,
                        size=x.size,
                        sha256=h.hexdigest(),
                        local=p.name if keep else None,
                    )
                )
                if ext in ("cnt", "fdt", "set") or name == "epoch_inds.mat":
                    print(s, x.name, x.size, flush=True)
        while stream.read(2**20):
            pass
        if stream.pos != SIZES[s]:
            raise IOError(s)
        if s != "MM21" and "fdt" in stored:
            for m in files:
                if m["local"] and m["local"].endswith(".cnt"):
                    (folder / m["local"]).unlink()
                    m["local"] = None
        obj = dict(
            subject=s, bytes=stream.pos, sha256=stream.digest.hexdigest(), members=files
        )
        tmp = folder / "source.tmp"
        tmp.write_text(json.dumps(obj, indent=2))
        tmp.replace(folder / "source.json")
    print("DONE", s, flush=True)
    return s


def download(root, workers=2, subjects=None, cache=None):
    subjects = subjects or sorted(SIZES, key=SIZES.get)
    if (
        not 1 <= workers <= 5
        or not set(subjects) <= SIZES.keys()
        or len(set(subjects)) != len(subjects)
    ):
        raise ValueError("workers or subjects")
    with cf.ProcessPoolExecutor(workers) as p:
        jobs = {p.submit(fetch_one, (root, s, cache)): s for s in subjects}
        failed = []
        for f in cf.as_completed(jobs):
            if f.exception():
                failed.append(jobs[f])
                print("ERROR", jobs[f], repr(f.exception()), flush=True)
        if failed:
            raise RuntimeError(failed)


if __name__ == "__main__":
    import argparse

    a = argparse.ArgumentParser()
    a.add_argument("root")
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--cache")
    a.add_argument("--subjects", nargs="+")
    download(**vars(a.parse_args()))
