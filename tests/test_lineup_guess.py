"""The line-up shadow (user, 2026-12-24): its own picks, and nothing it does can touch the primary's. Temporary folder, no network."""
import json
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import lolbot.live as L
from lolbot import lineup_guess as G
from test_failures import Box, T


class Beside(Box):
    def switch_on(self):
        f = self.d / "data/paper/strategy.json"
        f.write_text(json.dumps({**json.loads(f.read_text()), "lineup_shadow": True}))

    def files(self):
        return {p.name: p.read_bytes() for p in (self.d / "data/paper").glob("*.jsonl") if not p.name.startswith("lineup_")}

    def test_broken_shadow_changes_nothing(self):
        self.run_picks()
        want = self.files()
        self.assertIn("picks.jsonl", want)
        self.switch_on()
        for what in (dict(side_effect=RuntimeError("other tables")), dict(side_effect=FileNotFoundError("appear.pkl")), dict(side_effect=MemoryError())):
            for p in (self.d / "data/paper").glob("*.jsonl"):
                p.unlink()
            with mock.patch.object(G, "Guesser", **what):
                self.run_picks()
            self.assertIn("lineup shadow: ERROR", self.out)
            self.assertEqual(self.files(), want)
            self.assertEqual(self.logged("lineup_picks"), [])

    def model(self, m, mk, mu, now, games, tg, pg, guess=None, kept=None):
        self.seen.append((guess is not None, now))
        up = .75 if guess is None else .30  # the shadow likes the other team
        return [up if k == "ta" else 1 - up for k in mk["team_key"]], [], {}

    def test_own_picks_and_same_primary(self):
        self.seen = []
        self.switch_on()
        with mock.patch.object(L, "model_probs", self.model), mock.patch.object(G, "Guesser", lambda *a, **k: mock.Mock(changed=1)):
            self.run_picks()
        self.assertEqual([x for x, _ in self.seen], [False, True])
        self.assertEqual({d["model"] for d in self.logged()}, {"bavg"})
        self.assertEqual({d["team"] for d in self.logged()}, {"Alpha Wolves"})
        self.assertTrue(all(d["p_model"] == .75 for d in self.logged()))
        self.assertTrue(all(d["model"] == "bavg+lineup" for d in self.logged("lineup_picks")))
        self.assertNotIn("Alpha Wolves", {d["team"] for d in self.logged("lineup_picks")})

    def test_not_started_in_a_slow_run(self):
        self.switch_on()
        real, t = L._clock, []
        def clock():
            t.append(1)
            return real() + pd.Timedelta(seconds=0 if len(t) == 1 else L.LINEUP_START_S + 30)
        with mock.patch.object(L, "_clock", clock), mock.patch.object(G, "Guesser", side_effect=AssertionError("must not run")):
            self.run_picks()
        self.assertIn("lineup shadow: not run", self.out)
        self.assertEqual(len(self.logged()), 2)


class Guess(unittest.TestCase):
    def setUp(self):
        h = pd.Timedelta(hours=1).value
        t0, rows = T("2027-02-01 12:00").value, []
        for i in range(12):
            five = ["a_top", "a_jng", "a_mid", "a_bot", "a_sup"]
            if i >= 9:
                five[2] = "new_mid"
            rows += [dict(t=t0 + i * 48 * h, e=t0 + (i * 48 + 1) * h, team="ta", role=r, player=p, game=f"g{i}") for r, p in enumerate(five)]
        self.ap = pd.DataFrame(rows)
        self.pg = pd.DataFrame(dict(player_key=self.ap["player"], playername=self.ap["player"], team_key="ta", teamname="Alpha Wolves", date=pd.to_datetime(self.ap["t"], utc=True)))
        self.rc = pd.DataFrame([dict(date=T("2027-02-24"), player="fresh_sup", team="Alpha Wolves", role="Support", role_modifier="", direction="Join")])
        self.w = G.World(self.ap, {"ta": "Alpha Wolves"}, self.pg, self.rc)

    def rows(self, U, now=("a_top", "a_jng", "new_mid", "a_bot", "a_sup")):
        U = T(U).value
        return pd.DataFrame(self.w.candidates("ta", list(now), U, U + G.DAY, U, True), columns=["role_", "player", *G.FEATS])

    def test_only_what_was_known(self):
        self.assertEqual(set(self.rows("2027-02-18").query("role_ == 2")["player"]), {"a_mid", "new_mid"})           # new_mid only as the present guess
        self.assertEqual(self.rows("2027-02-18").query("player == 'new_mid'")["total"].iloc[0], 0)
        self.assertEqual(self.rows("2027-02-26").query("player == 'new_mid'")["total"].iloc[0], 3)
        self.assertNotIn("new:fresh_sup", set(self.rows("2027-02-24")["player"]))                                     # a move counts 24 h after its date
        self.assertIn("new:fresh_sup", set(self.rows("2027-02-25")["player"]))

    def test_choose(self):
        d = pd.DataFrame(dict(role=[0, 0, 1], player=["x", "y", "z"], p=[.2, .7, .5], is_now=[1., 0., 1.]))
        self.assertEqual(G.choose(d, ["x", None, np.nan, "m", "n"]), ["y", "z", None, "m", "n"])

    def test_other_tables_are_refused(self):
        g = pd.DataFrame(dict(date=[T("2027-02-01")], league="LFL"))
        with self.assertRaisesRegex(RuntimeError, "other tables"):
            G.Guesser(g, self.pg, T("2027-02-26"), g, dict(games=2, to=g["date"].max()))


if __name__ == "__main__":
    unittest.main()
