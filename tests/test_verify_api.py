from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from phono_verify import audit_files, check_clocks, check_epoch, intervals
from rq5plus.bench import stress
from rq5plus.impact import splits, windows
from temporal_audit.core import audit_epoch


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(2000, dtype=np.float32).reshape(2, -1)

    def test_shift_sign(self):
        e = check_epoch(self.x, self.x[:, 41:45], 50)
        self.assertEqual((e["status"], e["offset_samples"]), ("shifted", -9))

    def test_length(self):
        self.assertEqual(
            check_epoch(self.x, self.x[:, 20:29], 20, expected_length=10)["status"],
            "length_mismatch",
        )

    def test_nonfinite(self):
        e = self.x[:, 10:22].copy()
        e[0, -1] = np.nan
        self.assertEqual(check_epoch(self.x, e, 10)["status"], "nonfinite")

    def test_clock(self):
        d = check_clocks(dict(onset=[0.0005, 0.02, 0.005], sample=[0, 21, 5]), 1000, 20)
        self.assertEqual(d.conflict.tolist(), [False, True, False])
        self.assertEqual(d.sample_outside.tolist(), [False, True, False])

    def test_unsafe_coordinates(self):
        for s in (True, 1.2, None):
            with self.assertRaises(ValueError):
                check_epoch(self.x, self.x[:, 1:4], s)
        with self.assertRaises(ValueError):
            intervals(dict(start=[2.5], stop=[4]))

    def test_transitive_overlap(self):
        d = intervals(
            dict(
                start=[0, 7, 4, 11, 15, -2],
                stop=[6, 11, 9, 15, 16, 12],
                split=list("aaabbb"),
            ),
            16,
        )
        self.assertEqual(d.source_group.tolist(), [0, 0, 0, 1, 2, -1])
        self.assertFalse(d.split_conflict.any())
        d.loc[1, "split"] = "b"
        self.assertEqual(
            intervals(d, 16).split_conflict.tolist(), [True] * 3 + [False] * 3
        )

    def test_generic_file(self):
        with tempfile.TemporaryDirectory() as f:
            p = Path(f)
            np.save(p / "s.npy", self.x)
            np.save(p / "e.npy", np.stack([self.x[:, 40:50], self.x[:, 41:51]]))
            pd.DataFrame(
                dict(
                    id=["01", "02"],
                    split=["train", "test"],
                    epoch_index=[0, 1],
                    expected_start=[40, 51],
                    onset=[0.04, 0.05],
                )
            ).to_csv(p / "e.csv", index=False)
            args = p / "s.npy", p / "e.npy", p / "e.csv", p / "out"
            summary = audit_files(*args, fs=1000)
            self.assertEqual(summary["split_conflict_rows"], 2)
            self.assertEqual(summary["clock_conflicts"], 1)
            self.assertEqual(summary["states"], dict(agree=1, shifted=1))
            with self.assertRaises(FileExistsError):
                audit_files(*args, fs=1000)
            np.testing.assert_array_equal(self.x, np.load(p / "s.npy"))

    def test_identifiability(self):
        x = np.random.default_rng(431).normal(size=(4, 8000))
        n = 0
        for args, (kind, state, d) in stress(x, 1000):
            e = audit_epoch(*args)
            self.assertEqual(e.status, state)
            if state == "shifted":
                self.assertEqual(e.offset_samples, d)
            if kind == "shared_clock":
                self.assertEqual(e.offset_samples, 0)
            if kind == "shorter":
                self.assertEqual(
                    check_epoch(*args, expected_length=500)["status"], "length_mismatch"
                )
            n += 1
        self.assertEqual(n, 42)

    def test_position_and_session_holdout(self):
        d = pd.DataFrame(
            dict(
                session=np.repeat(["a", "b", "c"], 20),
                block=np.tile(np.repeat([1, 2], 10), 3),
            )
        )
        held = []
        for tr, te in splits(d, True):
            self.assertFalse(set(d.session[tr]) & set(d.session[te]))
            self.assertFalse(set(d.block[tr]) & set(d.block[te]))
            held.extend(te)
        self.assertEqual(sorted(held), list(range(len(d))))

    def test_window_intersection(self):
        t = pd.DataFrame(dict(onset=[0, 0.5, 1, 2], sample=[1, 500, 1000, 2000]))
        a, b, v = windows(t, 500, 1000)
        self.assertEqual(v.tolist(), [True, True, False, False])
