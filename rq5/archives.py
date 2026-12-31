"""Read complete tar members in archive ranges. Never extract a path to disk."""

import bz2
import re
import tarfile

import numpy as np


def trailer(raw):
    """Recover CRC-checked complete BZ2 blocks from an archive suffix."""
    # Markers may be unaligned. Discard the first partial block.
    h = int.from_bytes(raw, "big")
    markers = []
    for align in range(8):
        buf = ((h << align) & ((1 << (8 * len(raw))) - 1)).to_bytes(len(raw), "big")
        for mark in [bytes.fromhex("314159265359"), bytes.fromhex("177245385090")]:
            i = buf.find(mark)
            while i != -1:
                markers.append(i * 8 + align)
                i = buf.find(mark, i + 1)
    points = sorted(markers)
    parts = []
    for left, right in zip(points, points[1:]):
        nbits = right - left
        block = (h >> (len(raw) * 8 - right)) & ((1 << nbits) - 1)
        crc = (block >> (nbits - 80)) & 0xFFFFFFFF
        bits = ((block << 80) | (0x177245385090 << 32) | crc) << (-nbits % 8)
        stream = b"BZh9" + bits.to_bytes((nbits + 87) // 8, "big")
        parts.append(bz2.decompress(stream))
    return b"".join(parts)


def members(raw, tail=False):
    data = (
        trailer(raw)
        if tail
        else bz2.BZ2Decompressor().decompress(raw, max_length=32000000)
    )
    for pos in re.finditer(b"ustar", data):
        i = pos.start() - 257
        if i < 0 or i + 512 > len(data):
            continue
        try:
            info = tarfile.TarInfo.frombuf(data[i : i + 512], "utf8", "replace")
        except tarfile.HeaderError:
            continue
        if info.isfile():
            yield (
                info.name.split("/")[-1],
                info.size,
                data[i + 512 : i + 512 + info.size],
            )


def kara_signal(name, size, b):
    if name.endswith(".fdt"):
        # Processed 62-channel layout, with an explicit stride check.
        if size % (4 * 62) or len(b) < 8000 * 62 * 4:
            raise ValueError("FDT layout")
        x = np.frombuffer(b, dtype="<f4", count=8000 * 62)
        lag = min(range(60, 73), key=lambda j: np.median(np.abs(x[j:] - x[:-j])))
        if lag != 62:
            raise ValueError("FDT stride")
        return x.reshape(-1, 62).T.copy(), 1000
    if name.endswith(".cnt"):

        def val(off, n):
            return int.from_bytes(b[off : off + n], "little")

        nc, fs, ns, end = val(370, 2), val(376, 2), val(864, 4), val(886, 4)
        start = 900 + nc * 75
        width = (end - start) // (nc * ns)
        block = val(894, 4)
        if (
            fs != 1000
            or not 60 <= nc <= 80
            or width not in [2, 4]
            or end != start + width * nc * ns
            or end > size
            or block > width
        ):
            raise ValueError(f"CNT {nc} {fs} {ns} {end} {block} {width}")
        return np.frombuffer(
            b, offset=start, dtype="<i" + str(width), count=nc * fs * 8
        ).reshape(-1, nc).T.copy(), fs
    raise ValueError("not a continuous signal")
