"""Input alarm (lolbot.input_check). Run: python -m unittest discover tests"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from lolbot import input_check as C

T = lambda s: pd.Timestamp(s, tz="UTC")
NOW = T("2027-02-10T12:00")
BASE = {"diff_patch_resid": dict(missing=0.0, lo=-1.0, hi=1.0, q_lo=-.5, q_hi=.5, varies=True), "diff_kpm": dict(missing=.03, lo=-1.0, hi=1.0, q_lo=-.5, q_hi=.5, varies=True)}


def games(n=5):
    d = [T("2027-02-01") + pd.Timedelta(days=i) for i in range(n)]
    return pd.DataFrame({"gameid": [f"g{i}" for i in range(n)], "date": d, "blue_key": "A", "red_key": "B"})


def one(resid=.1, kpm=.1, p=.6, g=None, rest=None, start="2027-02-11T12:00"):
    g = games() if g is None else g
    r = (T(start) - g["date"].max()).total_seconds() / 86400 if rest is None else rest
    f = pd.DataFrame([dict(team_a="A", team_b="B", start=T(start), blue_rest_days=r, red_rest_days=r)])
    return C.check(pd.DataFrame([dict(diff_patch_resid=resid, diff_kpm=kpm)]), f, [p], g, NOW, BASE)[0]


class Match(unittest.TestCase):
    def test_a_sound_match_has_no_alarm(self):
        self.assertEqual(one(), [])

    def test_the_gate_4_faults(self):
        self.assertIn("missing: diff_patch_resid", one(resid=np.nan)[0])  # an input that is never missing in the backtest
        self.assertIn("rest days", one(rest=.2)[0])  # an unplayed match counted as the last game

    def test_missing_form_is_normal_only_for_a_team_without_games(self):
        self.assertIn("missing: diff_kpm", one(kpm=np.nan)[0])
        g = games().assign(red_key=["B", "C", "C", "C", "C"])
        f = pd.DataFrame([dict(team_a="A", team_b="B", start=T("2027-02-11"), blue_rest_days=6.0, red_rest_days=10.0)])
        self.assertEqual(C.check(pd.DataFrame([dict(diff_patch_resid=0., diff_kpm=np.nan)]), f, [.5], g, NOW, BASE)[0], [])

    def test_range_and_output(self):
        self.assertIn("outside the backtest's range", one(kpm=-1.5)[0])
        self.assertEqual(one(p=np.nan), ["no probability"])


class Opener(unittest.TestCase):
    def test_a_january_match_seen_in_december_is_an_opener(self):
        from lolbot.live import opener_flags
        g = pd.DataFrame({"league": ["LFL", "LFL", "LIT"], "date": [T("2026-01-10"), T("2026-12-01"), T("2027-01-05")]})
        f = lambda lg, start, now: opener_flags(g, [lg], [T(start)], T(now))[0]
        self.assertTrue(f("LFL", "2027-01-02", "2026-12-31"))
        self.assertFalse(f("LFL", "2026-12-20", "2026-12-19"))
        self.assertTrue(f("LIT", "2027-02-01", "2027-01-31"))
        self.assertFalse(f("LIT", "2027-02-03", "2027-02-02T01:00"))


class Files(unittest.TestCase):
    def test_alarms_reach_errors_txt_once(self):
        with tempfile.TemporaryDirectory() as d:
            row = dict(ts=NOW.isoformat(), model="bavg", match="A vs B", why=["missing: x"])
            self.assertEqual((C.raise_alarms([row, row], Path(d)), C.raise_alarms([row], Path(d))), (1, 0))
            self.assertEqual((Path(d) / "logs/ERRORS.txt").read_text(encoding="utf-8").count("A vs B"), 1)
            self.assertEqual(len(C.recent(NOW + pd.Timedelta(hours=47), Path(d))), 1)
            self.assertEqual(C.recent(NOW + pd.Timedelta(hours=49), Path(d)), [])

    def test_rolling_finds_slow_faults_and_stays_quiet_otherwise(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"diff_patch_resid": rng.uniform(-.5, .5, 200), "diff_kpm": rng.uniform(-.5, .5, 200)})
        self.assertEqual(C.rolling_rows(X, BASE), [])
        bad = X.assign(diff_patch_resid=0.0, diff_kpm=X["diff_kpm"] + .4)
        self.assertEqual([x.split(":")[0] for x in C.rolling_rows(bad, BASE)], ["diff_patch_resid", "diff_kpm"])

    def test_a_logged_probability_can_be_recomputed(self):
        """A small logistic + LightGBM pair trained on made-up numbers, stored, read back."""
        import lightgbm as lgb
        from lolbot import bmodel as B
        rng = np.random.default_rng(1)
        n = 600
        d = pd.DataFrame(rng.normal(size=(n, len(B.FEATURES))), columns=B.FEATURES)
        d["rating_lgb"], d["rating_logit"] = rng.normal(size=n), rng.normal(size=n)
        d["blue_win"] = (d["rating_lgb"] + rng.normal(size=n) > 0).astype(float)
        d = d.assign(date=T("2026-01-01"), league="LFL", game=1, playoffs=0)
        old = {m: dict(c) for m, c in B.MEMBERS.items()}
        try:
            B.MEMBERS["lgb"].update(trees=30, min_leaf=20)
            up = d.tail(3).assign(series_id="s", team_a="A", team_b="B", start=NOW, best_of=[1, 3, 5], lineup_a=None, lineup_b=None)
            kept = {}
            p = B.predict(up, d, kept=kept)["p_series_a"].to_numpy()
            with tempfile.TemporaryDirectory() as t:
                x = C.inputs(up, "bavg")
                mid = C.save_model(kept, Path(t))
                for i, bo in enumerate((1, 3, 5)):
                    row = json.loads(json.dumps(dict(model="bavg", model_id=mid, best_of=bo, inputs={c: float(v) for c, v in x.iloc[i].items()})))
                    self.assertAlmostEqual(C.recompute(row, Path(t)), p[i], places=9)
        finally:
            for m in old:
                B.MEMBERS[m].clear()
                B.MEMBERS[m].update(old[m])


if __name__ == "__main__":
    unittest.main()
