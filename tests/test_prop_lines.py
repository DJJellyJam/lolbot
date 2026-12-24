"""Entry tool for player lines (lolbot.prop_lines). Run: python -m unittest discover tests"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from lolbot import player_props as P
from lolbot import prop_lines as L

T = lambda s: pd.Timestamp(s, tz="UTC")


class Payout(unittest.TestCase):
    def test_break_even(self):
        self.assertAlmostEqual(L.break_even(L.payouts("power", "3", 2), 2), 3 ** -.5, 6)
        self.assertAlmostEqual(L.break_even(L.payouts("power", "2.5x", 2), 2), .4 ** .5, 6)  # a cut payout needs more
        p = L.break_even(L.payouts("flex", "3:2.25;2:1.25", 3), 3)
        self.assertAlmostEqual(2.25 * p ** 3 + 1.25 * 3 * p * p * (1 - p), 1, 6)
        for bad in ("", "nan", "4:10", "2:1.25", "-3"):
            self.assertRaises(ValueError, L.payouts, "power", bad, 3)

    def test_joint_value_of_an_entry(self):
        a = np.array([1, 1, 0, 0, -1])
        v = L.entry_value([a, a], {2: 3.})
        self.assertEqual((v["all_hit"], v["multiplied"], v["ev"], v["no_result"]), (.5, .25, .5, .2))


class Lines(unittest.TestCase):
    def setUp(self):
        self.now = T("2027-02-01T10:00")
        pg = [dict(gameid=f"g{i}", date=T("2027-01-20") + pd.Timedelta(days=i), team_key=t, player_key=f"{t}{r}", playername=f"{t.upper()} P{r}{t}", position=pos) for i in range(3) for t in "ab" for r, pos in enumerate(P.POS)]
        self.c = dict(now=self.now, pg=pd.DataFrame(pg), idx={k: dict(names={f"team {k}{k}{k}{k}"}, last=self.now, league="X", home="X") for k in "ab"},
                      sched=pd.DataFrame([dict(Team1="Team aaaa", Team2="Team bbbb", start=T("2027-02-02T10:00"), BestOf="3")]))
        lu = [[f"{t}{r}" for r in range(5)] for t in "ab"]
        self.match = lambda c, ms: [dict(x, league="X", p=.6, lineups=[list(lu["ab".index(x["team"])]), list(lu["ab".index(x["opp"])])]) for x in ms]
        g = np.random.default_rng(0)
        kills = g.poisson(4, (1, 4000, 3, 10)).astype(np.int16)
        kills[0, :2000, 2] = -1  # half the series end after two maps
        self.old, L.simulate = L.simulate, lambda c, x: {"plain": {s: kills for s in P.STATS}, "corrected": {s: kills for s in P.STATS}, "factor": [1., 1.]}

    def tearDown(self):
        L.simulate = self.old

    def row(self, **k):
        return {**dict(entry="1", player="P3a", team="Team aaaa", stat="kills", maps="1", line="3.5", pick="over", type="power", payout="3", lineup_confirmed="no", opponent=None, start=None, best_of=None), **k}

    def add(self, *rows):
        return L.add(pd.DataFrame(list(rows)), self.c, self.match)

    def test_lines_are_priced_and_the_entry_valued(self):
        out, bad = self.add(self.row(), self.row(player="P4a", stat="assists"))
        self.assertEqual(bad, [])
        self.assertAlmostEqual(out[0]["break_even"], 3 ** -.5, 4)
        self.assertFalse(out[0]["late"] or any("UNCONFIRMED" in f for f in out[0]["flags"]))
        self.assertIn("plain_void", out[0]["entry_value"])
        self.assertIn("uncorrected", L.show(out))

    def test_unplayed_maps_show_both_rules_as_unconfirmed(self):
        out, _ = self.add(self.row(maps="1-3", line="10.5"))
        c = out[0]["chances"]
        self.assertNotEqual(c["plain_void"], c["plain_played"])
        self.assertAlmostEqual(c["plain_void"]["counts"], .5)
        self.assertTrue(any("UNCONFIRMED" in f for f in out[0]["flags"]))

    def test_problems_are_reported_not_hidden(self):
        out, bad = self.add(self.row(maps="2-Jan"), self.row(player="Nobody"), self.row(stat="cs"), self.row(line="3.2"), self.row(team="Unknown Org"), self.row(payout="?"))
        self.assertEqual((len(out), len(bad)), (1, 6))       # the unreadable payout is still logged, without a break-even
        self.assertIsNone(out[0]["break_even"])
        self.assertNotIn("entry_value", out[0])              # an entry with an unreadable pick has no value
        rows = [self.row(player="Nobody"), self.row()]
        out, bad = self.add(*rows)
        u = L.unpriced(pd.DataFrame(rows), out, bad)
        self.assertEqual([(x["player"], "not found" in x["why"]) for x in u], [("Nobody", True)])  # kept as typed

    def test_late_lines_and_unexpected_starters(self):
        self.c["sched"]["start"] = T("2027-02-01T09:00")
        self.assertTrue(self.add(self.row())[0][0]["late"])
        self.c["pg"] = pd.concat([self.c["pg"], pd.DataFrame([dict(gameid="g0", date=T("2027-01-02"), team_key="a", player_key="sub", playername="Sub Guy", position="bot")])])
        self.assertTrue(any("MAY NOT START" in f for f in self.add(self.row(player="Sub Guy"))[0][0]["flags"]))
        self.assertFalse(any("MAY NOT START" in f for f in self.add(self.row(player="Sub Guy", lineup_confirmed="yes"))[0][0]["flags"]))

    def test_grading_both_rules(self):
        g = pd.DataFrame([dict(gameid=f"m{i}", date=T("2027-02-02T10:10") + pd.Timedelta(hours=i), game=i + 1, blue_key="b" if i else "a", red_key="a" if i else "b", blue_win=0 if i else 1) for i in range(2)])
        pg = pd.DataFrame([dict(gameid=f"m{i}", team_key="a", player_key="a3", kills=k) for i, k in enumerate((5, 2))])
        x = dict(start="2027-02-02T10:00:00+00:00", team="a", opp="b", best_of=3, player_key="a3", stat="kills", maps=3)
        r = L.result(x, g, pg)
        self.assertEqual((r["void"], r["played"]), (None, 7))
        self.assertEqual(L.result({**x, "maps": 2}, g, pg)["void"], 7)
        self.assertIsNone(L.result(x, g.iloc[:1], pg))       # 1-0 in a best of 3 isn't finished
        self.assertEqual(L.result({**x, "player_key": "zz"}, g, pg)["played"], None)

    def test_the_300_rule_resamples_matches(self):
        ch = {"plain_void": dict(over=.65, under=.35)}
        mk = lambda i, m: dict(id=str(i), match=f"m{m}", player_key=f"p{i}", stat="kills", maps=1, line=3.5, late=False, break_even=.55, chances=ch)
        hit = lambda i, m: dict(id=str(i), result=dict(void=9. if m % 3 else 0.))
        for matches, ok in ((100, True), (40, False)):       # 400 lines, two thirds hit; 40 matches are too few
            x = [(i, i % matches) for i in range(400)]
            r = L.rule_300([mk(*a) for a in x], [hit(*a) for a in x], "plain", "void")
            self.assertEqual((r["lines"], r["matches"], r["passed"]), (400, matches, ok))
        one, many = ([(i, i % n) for i in range(400)] for n in (80, 400))
        w = [(lambda r: r["hi"] - r["lo"])(L.rule_300([mk(*a) for a in x], [hit(*a) for a in x], "plain", "void")) for x in (one, many)]
        self.assertGreater(w[0], 1.8 * w[1])                 # lines of one match aren't independent
        late = [{**mk(i, i), "late": True} for i in range(400)]
        self.assertEqual(L.rule_300(late, [hit(i, i) for i in range(400)], "plain", "void")["lines"], 0)

    def test_csv(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "x.csv"
            f.write_text("entry, player,team,stat,maps,line,pick,type,payout,lineup_confirmed\n1, Caps ,G2 Esports,kills,1-2,7.5,,power,3,no\n", encoding="utf-8")
            r = L.read(f).iloc[0]
            self.assertEqual((r["player"], r["pick"], r["opponent"], L.check(r)), ("Caps", None, None, None))


if __name__ == "__main__":
    unittest.main()
