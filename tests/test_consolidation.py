"""Offline checks for the final RQ2.3 reporting snapshot."""
import unittest
import numpy as np
from manuscript.consolidated import BASE, load_final, validate

class ConsolidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.by, cls.summary, cls.paired = load_final()

    def test_complete_inventory(self):
        by = self.by
        self.assertEqual(by.method.nunique(), 22)
        self.assertEqual(len(by), 220)
        self.assertEqual(by.epochs.sum(), 16808)
        self.assertEqual(len(by[by.method == BASE]), 10)

    def test_paired_intervals(self):
        sm = self.summary
        d = sm.query("method != @BASE and metric == 'delta_BA'")
        self.assertEqual(len(d), 21)
        self.assertTrue(((d.lo <= 0) & (d.hi >= 0)).all())
        r = self.paired.query("method == 'Alpha + beta' and comparator == @BASE").iloc[0]
        self.assertAlmostEqual(r["mean"], .0218055555555556)
        self.assertEqual((r.improved,r.tied,r.worsened),(7,0,3))

    def test_invalid_inventory(self):
        with self.assertRaises(ValueError):
            validate(self.by.iloc[:-1])

    def test_invalid_delta(self):
        x = self.by.copy()
        x.loc[x.method == "Alpha + beta", "delta_BA"] += .01
        with self.assertRaises(AssertionError):
            validate(x)

    def test_reference(self):
        self.assertAlmostEqual(self.by.loc[self.by.method==BASE,"BA"].mean(), .5190204678362573)
        np.testing.assert_allclose(self.by.loc[self.by.method==BASE,"delta_BA"],0)
