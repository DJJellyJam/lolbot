"""Player props side project (lolbot.player_props). Run: python -m unittest discover tests"""
import unittest

import numpy as np
import pandas as pd

from lolbot import player_props as P


def games(n=300, seed=0):
    g = np.random.default_rng(seed)
    out, gm = [], []
    for i in range(n):
        t, a, b = pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(hours=6 * i), *g.choice(6, 2, replace=False)
        w = g.random() < .5
        gm.append(dict(gameid=str(i), gamelength=1800, blue_key=f"t{a}", red_key=f"t{b}"))
        K = [g.poisson(18 if w else 9), g.poisson(9 if w else 18)]
        k = [g.multinomial(K[s], [.2, .2, .25, .3, .05]) for s in (0, 1)]
        d = [g.multinomial(K[1 - s], [.2] * 5) for s in (0, 1)]
        for s, tm in enumerate((a, b)):
            for r, pos in enumerate(P.POS):
                out.append(dict(gameid=str(i), date=t, league="X", side="Blue" if s == 0 else "Red", position=pos, player_key=f"p{tm}{r}", team_key=f"t{tm}", result=int(w == (s == 0)),
                                kills=k[s][r], deaths=d[s][r], assists=g.binomial(K[s] - k[s][r], .6)))
    return pd.DataFrame(out), pd.DataFrame(gm)


class Props(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pg, gm = games()
        cls.d = P.rows(pg, gm)
        cls.h = P.History(cls.d, P.norms(cls.d), P.Setup())
        x = cls.d.drop_duplicates("game").iloc[50:]
        lu = [[[f"p{t[1:]}{r}" for r in range(5)] for t in (a, b)] for a, b in zip(x["team"], x["opp"])]
        cls.m = pd.DataFrame(dict(u=x["t"] - 1, league="X", blue=x["team"], red=x["opp"], p=.5, best_of=3))
        cls.m["lineups"] = lu
        cls.q = P.features(cls.h, cls.m)
        cube = {k: cls.d[k].to_numpy(float).reshape(-1, 2, 5)[50:] for k in "kda"}
        cls.model = P.Model.fit(cls.q, dict(win=x["win"].to_numpy(), **cube), {3: (1., np.log(20.))})

    def test_later_games_are_never_used(self):
        u = self.m["u"].iloc[100]
        early = P.features(P.History(self.d[self.d["t"] <= u], self.h.nm, P.Setup()), self.m.iloc[[100]])
        for k in ("level", "team", "allow", "sk", "sd", "sa"):
            np.testing.assert_allclose(early[k][0], self.q[k][100])

    def test_simulation_agrees_with_the_expected_counts_and_adds_up(self):
        one = {k: v[:3] for k, v in self.q.items()}
        s, e = P.simulate(self.model, one, 8000, series=False), P.means(self.model, one)
        for k in P.STATS:
            np.testing.assert_allclose(s[k][:, :, 0].mean(1).reshape(3, 2, 5), e[k], rtol=.06, atol=.06)
        k, d = s["kills"][:, :, 0], s["deaths"][:, :, 0]
        self.assertTrue((d[..., 5:].sum(-1) >= k[..., :5].sum(-1)).all())      # every kill is a death of the other side
        self.assertTrue((s["assists"][:, :, 0, :5] <= k[..., :5].sum(-1, keepdims=True) - k[..., :5]).all())

    def test_series_rules_and_unplayed_maps(self):
        s = P.simulate(self.model, {k: v[:1] for k, v in self.q.items()}, 2000)
        n = s["played"][0].sum(1)
        self.assertEqual(set(n), {2, 3})
        self.assertTrue(((s["blue"][0].sum(1) == 2) | (n - s["blue"][0].sum(1) == 2)).all())
        void, played = P.total(s["kills"], 3, "void")[0], P.total(s["kills"], 3, "played")[0]
        self.assertTrue((void[n == 2] == -1).all() and (played >= 0).all() and (void[n == 3] == played[n == 3]).all())
        self.assertRaises(ValueError, P.total, s["kills"], 3, "other")

    def test_over_under_and_ties(self):
        o, u = P.over(np.array([.1, .2, .3, .4]), 2)
        self.assertAlmostEqual(o, .4), self.assertAlmostEqual(u, .3)
        o, u = P.over(np.array([.1, .2, .3, .4]), 1.5)
        self.assertAlmostEqual(o + u, 1.)

    def test_level_correction(self):
        s = P.Level(hl=50, m=500)
        e, v = P.level_history(self.model, self.h, self.d, 0)
        self.assertAlmostEqual(v[:, 0].sum() / v[:, 1].sum(), 1, delta=.08)
        u = np.array([e[0] - 1, e[150], e[-1] + 1])
        f = P.level_at((e, v), u, s)
        np.testing.assert_allclose(f[0], 1)                                              # nothing seen yet: no correction
        np.testing.assert_allclose(P.level_at((e[:151], v[:151]), u[1:2], s)[0], f[1])   # later games don't matter
        hot = P.level_at((e, v * [1.2, 1, 1.2, 1]), u, s)
        self.assertTrue((hot[2] > f[2] * 1.05).all() and (hot[2] < f[2] * 1.2).all())    # moves towards the recent level, not all the way
        a, b = P.means(self.model, self.q), P.means(self.model, P.with_level(self.q, np.tile([1.1, 1.], (len(self.q["p"]), 1))))
        np.testing.assert_allclose(b["kills"], a["kills"] * 1.1)
        self.assertTrue((b["deaths"] > a["deaths"]).all())

    def test_saved_model_is_the_same_model(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as t:
            P.save(self.model, P.Setup(), self.h.nm, P.Level(), Path(t) / "m.json")
            m, s, nm, l = P.load(Path(t) / "m.json")
        self.assertEqual((s, l), (P.Setup(), P.Level()))
        q = {k: v[:2] for k, v in self.q.items()}
        for k, v in P.simulate(self.model, q, 200).items():
            np.testing.assert_array_equal(v, P.simulate(m, q, 200)[k])


if __name__ == "__main__":
    unittest.main()
