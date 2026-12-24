"""Freeze fingerprint (lolbot.freeze). Run: python -m unittest discover tests"""
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from lolbot import freeze as F


class Fingerprint(unittest.TestCase):
    def test_changes_warn_only_after_the_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d)
            for n in F.CODE + F.MODEL + F.CALIBRATION + F.STRATEGY:
                (r / n).parent.mkdir(parents=True, exist_ok=True)
                (r / n).write_bytes(b"{}\n")
            s = r / "store.json"
            F.record("first", s, r)
            before, after = datetime(2027, 1, 14, tzinfo=timezone.utc), datetime(2027, 1, 16, tzinfo=timezone.utc)
            self.assertTrue(F.check(after, s, r)["ok"])
            (r / "src/lolbot/live.py").write_bytes(b"{}\r\n")  # line ends only
            self.assertTrue(F.check(after, s, r)["ok"])
            (r / "data/paper/strategy.json").write_text('{"w": 1}')
            (r / F.MODEL[0]).unlink()
            c = F.check(after, s, r)
            self.assertFalse(c["ok"])
            self.assertIn("strategy.json (strategy) changed", c["note"])
            self.assertIn("trpr_model.txt (model) is missing", c["note"])
            self.assertTrue(F.check(before, s, r)["ok"])
            F.record("weights, approved by the user", s, r)
            self.assertTrue(F.check(after, s, r)["ok"])
            self.assertEqual(json.loads(s.read_text())["history"][1]["changed"], ["trpr_model.txt (model) is missing".replace("trpr", "data/processed/trpr"), "data/paper/strategy.json (strategy) changed"])


if __name__ == "__main__":
    unittest.main()
