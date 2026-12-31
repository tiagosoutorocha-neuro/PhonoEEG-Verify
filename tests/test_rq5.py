"""Regression tests for RQ5 adapters, reference integrity and abstention."""

import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from rq5.__main__ import REFERENCE, verify
from rq5.controls import challenge, run_cases, score
from rq5.events import clock, compare, tal_check, read_edf
from rq5.followup import audit_intervals


class RQ5(unittest.TestCase):
    def test_clock(self):
        x = pd.DataFrame(dict(onset=[0.001, 1.0, 2.0], sample=[1, 1000, 2000]))
        self.assertEqual(clock(x, 500, 2)["sample_disagreement"], 2)
        self.assertEqual(clock(x, 1000, 2)["onset_outside"], 1)

    def test_malformed_edf(self):
        with self.assertRaises(ValueError):
            read_edf(b"bad")

    def test_annotation(self):
        d = pd.DataFrame(dict(onset=[2.001], trial_type=["ExperimentStartSpeech"]))
        b = b"+2.0006\x150\x14ExperimentStartSpeech\x14\0"
        self.assertEqual(tal_check(b, d)["matched"], 1)
        self.assertEqual(tal_check(b + b, d)["matched"], 0)

    def test_split(self):
        k = ("Silent", "StartSpeech", "Audio", "ONE", 3)
        self.assertEqual(compare(k, k, {4}), "intact")
        self.assertEqual(compare(k, k, {3}), "split_overlap")
        self.assertEqual(compare(k, (*k[:-1], 5), {4}), "unresolved")

    def test_distinguish_overlap(self):
        d = audit_intervals([[10, 20], [1, 2], [20, 24], [1, 2]])
        self.assertEqual([v["previous_overlaps"] for v in d], [0, 0, 1, 1])
        self.assertEqual(d[-1]["previous_identical"], 2)

    def test_fault_bookkeeping(self):
        x = np.random.default_rng(8).integers(-200, 200, (5, 4000), dtype=np.int16)
        initial = x.copy()
        with tempfile.TemporaryDirectory() as td:
            sm, _ = run_cases([("test", "s1", x, 500)], Path(td))
            self.assertEqual(sm.loc[0, "correct"], 30)
            self.assertEqual(sm.loc[0, "abstained"], 3)
            self.assertEqual(sm.loc[0, "exact"], 15)
            path = Path(td) / "predictions.csv"
            pd.read_csv(path).iloc[:-1].to_csv(path, index=False)
            with self.assertRaises(ValueError):
                score(Path(td))
        np.testing.assert_array_equal(x, initial)

    def test_short(self):
        with self.assertRaises(ValueError):
            list(challenge(np.ones((2, 9)), 500))

    def test_coverage(self):
        x = verify()
        self.assertEqual(x.exact.sum(), 600)
        self.assertEqual(x.participants.sum(), 40)
        self.assertEqual(x.loc[x.dataset == "Kara One", "participants"].item(), 6)
        self.assertEqual(x.abstained.sum(), 120)

    def test_followup(self):
        x = pd.read_csv(REFERENCE / "kara_followup.csv")
        a = x.dropna(subset=["previous_identical"])
        self.assertEqual(len(a), 80)
        self.assertEqual(set(a.participant), {"MM20"})
        np.testing.assert_array_equal(a.position.to_numpy(), np.arange(163, 243))
        np.testing.assert_array_equal(a.previous_identical, a.prior_same_fdt)
        self.assertEqual(x.previous_overlaps.max(), 8)
