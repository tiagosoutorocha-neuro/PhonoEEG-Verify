import unittest
import tempfile
import sys
from pathlib import Path
from unittest.mock import patch
from phono_review.demo import main
from phono_review.__main__ import run
import pandas as pd
import numpy as np


class ReviewTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.p = Path(td.name) / "demo"
        with patch.object(sys, "argv", ["demo", str(self.p)]):
            main()
        self.args = dict(
            signal=self.p / "signal.npy",
            epochs=self.p / "epochs.npy",
            events=self.p / "events.csv",
            out=self.p / "report",
            fs=500,
            boundaries=self.p / "boundaries.csv",
        )
        self.ref = self.p / "ref.csv"
        self.ref.write_text("id,verified_start,source,approved\nT02,300,sync,yes\n")

    def test_report(self):
        run(**self.args)
        p = self.args["out"]
        self.assertEqual(len(pd.read_csv(p / "review_queue.csv")), 5)
        self.assertIn("5 of 6", (p / "report.html").read_text(encoding="utf8"))
        self.assertFalse((p / "corrected_events.csv").exists())
        with self.assertRaises(FileExistsError):
            run(**self.args)

    def test_approved(self):
        raw = self.args["events"].read_bytes()
        run(**self.args, reference=self.ref, apply=True)
        self.assertEqual(raw, self.args["events"].read_bytes())
        d = pd.read_csv(self.args["out"] / "recheck/evidence.csv")
        self.assertEqual(d.status.iloc[1], "agree")
        self.assertEqual(d.split_conflict.sum(), 2)
        self.assertEqual(d.conflict.sum(), 0)

    def test_abstention(self):
        self.ref.write_text(
            "id,verified_start,source,approved\nT02,301,sync,yes\nT04,600,sync,yes\n"
        )
        with self.assertRaisesRegex(ValueError, "eligible"):
            run(**self.args, reference=self.ref, apply=True)
        self.assertFalse((self.args["out"] / "corrected_events.csv").exists())

    def test_conflicting_clock(self):
        a = pd.read_csv(self.args["events"])
        a.loc[1, "onset"] = 0.7
        a.to_csv(self.args["events"], index=False)
        run(**self.args, reference=self.ref)
        self.assertTrue(
            pd.read_csv(self.args["out"] / "proposed_corrections.csv").empty
        )

    def test_no_implicit_acceptance(self):
        run(**self.args, reference=self.ref)
        self.assertEqual(
            len(pd.read_csv(self.args["out"] / "proposed_corrections.csv")), 1
        )
        self.assertFalse((self.args["out"] / "corrected_events.csv").exists())

    def test_reject_missing_reference(self):
        with self.assertRaises(ValueError):
            run(**self.args, apply=True)

    def test_reject_nonfinite(self):
        self.args["fs"] = np.inf
        with self.assertRaises(ValueError):
            run(**self.args)

    def test_html_escape(self):
        a = pd.read_csv(self.args["events"])
        a.loc[0, "id"] = "<script>bad()</script>"
        a.to_csv(self.args["events"], index=False)
        run(**self.args)
        self.assertNotIn(
            "<script>", (self.args["out"] / "report.html").read_text(encoding="utf8")
        )

    def test_duplicate_approval(self):
        self.ref.write_text(
            "id,verified_start,source,approved\nT02,300,sync,yes\nT02,300,sync,no\n"
        )
        with self.assertRaises(ValueError):
            run(**self.args, reference=self.ref)
