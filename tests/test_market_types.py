"""Daily market-type check (lolbot.market_types). Run: python -m unittest discover tests"""
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from lolbot import market_types as M

D = lambda n, t="x": {"title": t, "open": n, "example": t if n else None}


class Types(unittest.TestCase):
    def test_alerts(self):
        s = {}
        self.assertEqual(M.update(s, {"kalshi|KXLOLGAME": D(0), "kalshi|KXLOLKILLS": D(0, "Team Total Kills")}, {"kalshi"}, "2027-01-01T00:00:00Z"), [])
        a = M.update(s, {"kalshi|KXLOLGAME": D(3), "kalshi|KXLOLKILLS": D(2, "Team Total Kills"), "kalshi|KXLOLPLAYER": D(0, "Assists")}, {"kalshi"}, "2027-01-02T00:00:00Z")
        self.assertEqual([(x["type"][7:], x["important"]) for x in a], [("KXLOLGAME", False), ("KXLOLKILLS", True), ("KXLOLPLAYER", True)])
        self.assertEqual(M.update(s, {"kalshi|KXLOLKILLS": D(4)}, {"kalshi"}, "2027-01-03T00:00:00Z"), [])       # once only
        self.assertEqual(M.update(s, {"polyus|moneyline": D(4)}, {"polyus"}, "2027-01-03T00:00:00Z"), [])         # its first scan
        self.assertEqual(M.update(s, {}, set(), "2027-01-04T00:00:00Z"), [])                                       # nothing could be read
        with tempfile.TemporaryDirectory() as d:
            M.state_file(Path(d)).parent.mkdir(parents=True)
            M.state_file(Path(d)).write_text(json.dumps(s))
            self.assertEqual(M.recent(Path(d), datetime(2027, 1, 5, tzinfo=timezone.utc))[0]["type"], "kalshi|KXLOLKILLS")
            self.assertEqual(M.recent(Path(d), datetime(2027, 1, 12, tzinfo=timezone.utc)), [])
            self.assertIn(("KXLOLKILLS", False), M.plan(35, Path(d)))          # an open match type: every run
            self.assertNotIn("KXLOLPLAYER", dict(M.plan(35, Path(d))))         # no market yet: hourly
            self.assertIn("KXLOLPLAYER", dict(M.plan(5, Path(d))))

    def test_which_series_are_lol(self):
        f = lambda t, n: M.is_lol({"ticker": t, "title": n, "tags": ["Esports"]})
        self.assertTrue(f("KXLOLKILLS", "Team Total Kills") and f("KXESPORTSPLAYERKILLS", "Player Kills"))
        self.assertFalse(f("KXCS2KILLS", "CS2 player kills") or f("KXCHESS", "Chess"))


if __name__ == "__main__":
    unittest.main()
