import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.io import savemat
from scipy.signal import butter, sosfilt, sosfiltfilt
from sklearn.covariance import oas

from phono import acquire, continuous
from phono.decoding import CH62, cov, project, psd, scale, spectral
from phono.events import check_marks, cut, duplicates, locate
from phono.runtime import room
from phono.simulation import event_grid
from phono.splits import paired, splits, validate


def demo():
    b, v, t, y = np.indices((5, 2, 4, 2)).reshape(4, -1)
    return paired(
        pd.DataFrame(
            dict(
                s=1,
                idx_mat=np.arange(80),
                v=v * 2 + 1,
                bloco=b + 1,
                tom=t + 1,
                inicial=np.where(y, "f", "b"),
            )
        )
    )


class Tests(unittest.TestCase):
    def test_oas(self):
        a = np.random.default_rng(2).normal(size=(4, 32, 250))
        a[:, 0] *= 3
        np.testing.assert_allclose(cov(a), [oas(t.T)[0] for t in a], atol=1e-12)
        self.assertEqual(psd(a).shape, (4, 96))
        with self.assertRaises(ValueError):
            spectral(np.zeros((2, 2)))

    def test_train_only(self):
        x = np.random.default_rng(3).normal(size=(10, 32, 250))
        x[:, 0] *= 2

        def transform(x):
            c = cov(x)
            a, b = project(c, spectral(c), np.arange(8), [8, 9])
            return scale(a, b)[0]

        original = transform(x)
        x[-2:] *= 3
        self.assertEqual(original.shape, (8, 528))
        np.testing.assert_array_equal(original, transform(x))

    def test_clock(self):
        for fs in [500, 1000]:
            rows = event_grid(fs, np.random.default_rng(fs))
            for tag, level, n, tp, fp, rec, err in rows:
                if tag.startswith("joint"):
                    continue
                self.assertEqual((tp, fp), (n, 0))
                if err is not None:
                    self.assertEqual((rec, err), (100, 0))
        self.assertIsNone(locate(np.zeros((3, 200)), np.zeros((3, 10))))

    def test_bounds_duplicates(self):
        a = np.arange(40).reshape(2, 20)
        for start, end in [(-1, 2), (15, 21), (7, 12)]:
            with self.assertRaises(ValueError):
                cut(a, start, end, [10])
        np.testing.assert_array_equal(cut(a, 10, 13, [10]), a[:, 10:13])
        self.assertEqual(duplicates([a, a + 1, a]), [[0, 2]])
        self.assertFalse(check_marks([1, 2, 2, 4, 5]))

    def test_split(self):
        r = demo()
        items = list(splits(r, repeats=2, curves=False))
        self.assertEqual(sum(name == "cross" for name, *_ in items), 10)
        for name, _, tr, te in items:
            if name.startswith("G"):
                self.assertEqual((len(tr), len(te)), (24, 2))
            if name == "cross":
                self.assertEqual((len(tr), len(te)), (32, 8))
        for col in ["tom", "bloco", "v"]:
            with self.assertRaises(ValueError):
                validate(r, [0, 1], [2, 3] if col != "tom" else [8, 9], [col])
        with self.assertRaises(ValueError):
            validate(r, [0, 1], [0, 1])
        r["hash_mat"] = r.idx_mat % 4
        with self.assertRaises(ValueError):
            validate(r, [0, 1], [4, 5])

    def test_causal(self):
        x = np.zeros(2000)
        x[1000] = 1
        f = butter(4, [1, 30], fs=500, btype="bandpass", output="sos")
        self.assertFalse(np.any(sosfilt(f, x)[:1000]))
        self.assertTrue(np.any(sosfiltfilt(f, x)[:1000]))

    def test_pressure(self):
        self.assertFalse(room(dict(hot=False, free_GB=0.1, rss_GB=1)))
        self.assertFalse(room(dict(hot=True, free_GB=100, rss_GB=1)))

    def test_real_format(self):
        """Write SET, FDT, HDF5 and metadata with one deliberate shift."""
        import h5py
        import openpyxl

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            d = np.random.default_rng(82).normal(size=(9000, 62)).astype("<f4")
            d.tofile(root / "S1.fdt")
            marks = [600, 1800, 2600, 4100, 5450]
            events = np.array(
                [
                    dict(type="11", latency=i, urevent=j + 1)
                    for j, i in enumerate(marks)
                ],
                dtype=object,
            )
            old = np.array(
                [dict(type="11", latency=i - 20) for i in marks], dtype=object
            )
            savemat(
                root / "S1.set",
                dict(
                    EEG=dict(
                        srate=500,
                        nbchan=62,
                        pnts=len(d),
                        event=events,
                        urevent=old,
                        chanlocs=np.array([dict(labels=k) for k in CH62], dtype=object),
                    )
                ),
            )
            mat = d[2480:3580].T
            with h5py.File(root / "x-s1-a.mat", "w") as h:
                h["eeg_data"] = mat[None].T
                h["vowel_label"] = [1]
                h["tone_label"] = [1]
            with zipfile.ZipFile(root / "imagine.zip", "w") as z:
                z.write(root / "x-s1-a.mat", "x-s1-a.mat")
            codes = list(range(11, 81))
            w = openpyxl.Workbook()
            w.active.title = "Sheet1"
            w.create_sheet("Sheet2")
            for c in codes:
                w["Sheet1"].append(["ba", c])
                w["Sheet2"].append(["ba", c, 1])
            w["Sheet1"].append(["x", 191])
            w.save(root / "stimuli_encoder.xlsx")
            with zipfile.ZipFile(root / "code.zip", "w") as z:
                z.writestr(
                    "preprocessing code/label_raw_data.m",
                    "\n".join(
                        "mark_list_" + k + "_1 = [" + " ".join(map(str, codes)) + "];"
                        for k in ["vowel", "tone"]
                    ),
                )
            q = pd.DataFrame(
                [
                    dict(
                        s=1,
                        idx_mat=0,
                        v=1,
                        tom=1,
                        codigo=11,
                        silaba="ba",
                        bloco=1,
                        pos=1,
                        hash_mat=hashlib.sha256(mat.tobytes()).hexdigest(),
                    )
                ]
            )
            md = {p.name: acquire.digest(p, "md5") for p in root.iterdir()}
            with (
                patch.object(acquire, "DATA", root),
                patch.object(continuous, "DATA", root),
                patch.object(acquire, "SUBS", [1]),
                patch.object(acquire, "MD5", md),
            ):
                acquire.unpack(q)
                z, d, bounds = continuous.audit(1, q, root / "test")
                self.assertEqual(z.state.iloc[0], "recoverable")
                self.assertEqual(z.delta.iloc[0], 20)
                del d
