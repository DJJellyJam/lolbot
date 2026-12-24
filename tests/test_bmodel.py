"""Model "bavg" and the part N fixes. Run: python -m unittest discover tests"""
import unittest
from unittest import mock
import numpy as np
import pandas as pd
import lolbot.bmodel as B
import lolbot.extra_features as X
import lolbot.lineups as LU

T = lambda s: pd.Timestamp(s, tz="UTC")


def games(n=40, seed=0):
    r = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        a, b = r.choice(4, 2, replace=False)
        d = dict(gameid=f"g{i:03d}", date=T("2026-01-01") + pd.Timedelta(days=i), league="L1" if max(a, b) < 2 else "L2" if min(a, b) >= 2 else "EM",
                 series_id=f"s{i}", game=1, patch="1.1" if i < 20 else "1.2", blue_key=f"t{a}", red_key=f"t{b}", blue_win=float(r.random() < .5), margin=float(r.integers(1, 10)))
        for s, t in (("blue", a), ("red", b)):
            d.update({f"{s}_{p}": f"p{t}{p}" for p in B.POS})
        rows.append(d)
    return pd.DataFrame(rows)


class Ratings(unittest.TestCase):
    def test_upcoming_matches_change_nothing_and_see_everything_before(self):
        g, c = games(), B.MEMBERS["lgb"]
        up = g.tail(3).assign(gameid=["u0", "u1", "u2"], blue_win=np.nan, margin=np.nan, date=T("2027-01-05"))
        both = B.ratings(pd.concat([up, g]), c)
        np.testing.assert_allclose(both[g.gameid].to_numpy(), B.ratings(g, c)[g.gameid].to_numpy())
        one = B.ratings(pd.concat([g, up.head(1)]), c)
        self.assertAlmostEqual(both["u0"], one["u0"], places=9)

    def test_bigger_margin_moves_more(self):
        g = games(1)
        nxt = g.assign(gameid="u", blue_win=np.nan, date=T("2026-02-01"))
        gap = lambda m: abs(B.ratings(pd.concat([g.assign(margin=m), nxt]), B.MEMBERS["lgb"])["u"])
        self.assertGreater(gap(9.), gap(2.))

    def test_league_strength_moves_only_between_leagues(self):
        c = B.MEMBERS["lgb"]
        g = games(40)
        same = g[g.league != "EM"]
        z = lambda d, k: B.ratings(d, {**c, "k_league": k}).to_numpy()
        np.testing.assert_allclose(z(same, 40.), z(same, 0.))
        self.assertGreater(np.abs(z(g, 40.) - z(g, 0.)).max(), 0.1)

    def test_a_lineup_with_an_unknown_player_still_gets_a_rating(self):
        up = games(1).assign(gameid="u", blue_win=np.nan, blue_mid="new:someone", red_top=None, date=T("2026-03-01"))
        self.assertTrue(np.isfinite(B.ratings(pd.concat([games(), up]), B.MEMBERS["logit"])["u"]))


class LiveFixes(unittest.TestCase):
    def test_patch_result_is_known_for_an_upcoming_match(self):
        g = games()
        up = g.tail(1).assign(gameid="u", series_id="u", blue_win=np.nan, date=T("2026-03-01"))
        hp = g[["gameid"]].assign(p_blue=.5)
        with mock.patch.object(X.pd, "read_parquet", return_value=hp):
            f = X.patch_features(pd.concat([g, up], ignore_index=True)).set_index("gameid")
        team = lambda k: sum((r.blue_win if r.blue_key == k else 1 - r.blue_win) - .5 for r in g[(g.patch == "1.2") & ((g.blue_key == k) | (g.red_key == k))].itertuples())
        n = lambda k: ((g.patch == "1.2") & ((g.blue_key == k) | (g.red_key == k))).sum()
        a, b = up.blue_key.iloc[0], up.red_key.iloc[0]
        self.assertAlmostEqual(f.loc["u", "diff_patch_resid"], team(a) / (n(a) + 3) - team(b) / (n(b) + 3))

    def test_lineup_overlap_with_empty_slots(self):
        import lolbot.live as L
        nan = float("nan")
        self.assertEqual(L._overlap([nan] * 5, [None] * 5), 5.0)
        self.assertEqual(L._overlap(["a", "b", nan, "new:x", "c"], ["a", "b", nan, "d", "c"]), 3.0)
        self.assertEqual(L._overlap(["new:x"] + [nan] * 4, [None] * 5), 0.0)

    def test_a_team_with_two_upcoming_matches(self):
        import lolbot.live as L
        m = pd.DataFrame(dict(gameid=["1", "2", "3", "4"], team_a=["a", "c", "a", "b"], team_b=["b", "d", "c", "a"]))
        r = L._rounds(m)
        self.assertEqual(sorted(x for ids in r for x in ids), ["1", "2", "3", "4"])
        for ids in r:
            d = m[m["gameid"].isin(ids)]
            teams = [*d["team_a"], *d["team_b"]]
            self.assertEqual(len(teams), len(set(teams)))

    def test_a_player_who_stays_for_years_is_not_unknown_in_a_backtest(self):
        pg = pd.DataFrame([dict(player_key="k", playername="Star", team_key="t", teamname="Team", date=T(d)) for d in ("2024-01-01", "2026-06-01")])
        rc = pd.DataFrame([dict(date=T("2024-02-01"), player="Star", team="Team", direction="Join", role="Mid", role_modifier="")])
        last = pd.DataFrame([dict(gameid="g", side="Blue", date=T("2024-03-01"), team_key="t", position=p, player_key=None, prev_date=T("2024-01-01")) for p in LU.POS])
        a = LU.roster_adjusted(last, rc, pg, 6.0).set_index("position")["player_key"]
        self.assertEqual(a["mid"], "k")


if __name__ == "__main__":
    unittest.main()
