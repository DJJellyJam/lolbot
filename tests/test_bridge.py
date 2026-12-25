"""Stand-in rows (Leaguepedia) next to OE: no game twice, none lost, OE's patch numbers. Run: python -m unittest discover tests"""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from lolbot import data, lp_bridge as B

CH = list("ABCDEFGHIJ")


def rows(gid, date, champs=CH):
    return pd.DataFrame({"gameid": gid, "date": pd.Timestamp(date, tz="UTC"), "champion": champs, "position": ["top", "jng", "mid", "bot", "sup"] * 2})


class Overlap(unittest.TestCase):
    def test_a_game_oe_also_has_is_found(self):
        br = pd.concat([rows("lp:1", "2027-01-05T10:00"), rows("lp:2", "2027-01-05T12:00", list("KLMNOPQRST"))])
        oe = pd.concat([rows("X", "2027-01-05T10:00:41"), rows("Y", "2027-01-01T12:00", list("KLMNOPQRST"))])
        self.assertEqual(data.in_both(br, oe), {"lp:1"})  # the second one has the same champions four days apart

    def test_earlier_stand_in_rows_are_not_oe_games(self):
        with tempfile.TemporaryDirectory() as d:
            old, B.PROC = B.PROC, Path(d)
            try:
                pg = pd.concat([rows("lp:1", "2027-01-05T10:00"), rows("X", "2027-01-05T10:00:41"), rows("lp:2", "2027-01-06T10:00", list("KLMNOPQRST"))])
                pg.to_parquet(Path(d) / "player_games.parquet")
                pg.drop_duplicates("gameid")[["gameid", "date"]].to_parquet(Path(d) / "games.parquet")
                og = B.oe_games()
            finally:
                B.PROC = old
        self.assertEqual(og["gameid"].tolist(), ["X"])
        lg = pd.DataFrame({"GameId": ["1", "2"], "DateTime_UTC": pd.to_datetime(["2027-01-05T10:00", "2027-01-06T10:00"], utc=True),
                           "champ_key": [B._champ_key(CH), B._champ_key("KLMNOPQRST")]})
        self.assertEqual(B.match_games(lg, og)["GameId"].tolist(), ["1"])  # OE has it: no stand-in; the other one stays

    def test_every_patch_label_is_read(self):
        self.assertEqual([B.patch_number(x) for x in ("26.01", "14.1", "14.10", "25.S1.3", "27.S1.1")], [26.01, 14.01, 14.10, 25.03, 27.01])
        lg = pd.DataFrame({"OverviewPage": ["a", "a", "b"], "DateTime_UTC": pd.to_datetime(["2027-01-10", "2027-01-11", "2027-01-12"], utc=True), "Patch": ["27.1", "", None]})
        self.assertEqual(B.patches(lg).tolist(), [27.01, 27.01, 27.01])

    def test_a_game_with_the_same_player_lines_counts_once(self):
        from lolbot import data
        r = lambda gid, champs, h: pd.DataFrame(dict(gameid=gid, date=f"2027-01-10 {h}:00:00", position="mid", champion=champs, kills=range(10), deaths=3, assists=range(5, 15)))
        a, b = r("lp:x", list("abcdefghij"), 10), r("oe1", list("abcdefghiz"), 11)
        self.assertEqual(data.in_both(a, b), {"lp:x"})
        self.assertEqual(data.in_both(a, b.assign(kills=1)), set())
        self.assertEqual(data.in_both(a.drop(columns="kills"), b), set())

    def test_old_stand_ins_are_kept_only_when_switched_on(self):
        from unittest import mock

        from lolbot import data
        last = pd.Timestamp("2027-02-10", tz="UTC")
        self.assertEqual(data.stand_in_cut(last), pd.Timestamp("2027-02-08", tz="UTC"))
        with mock.patch.object(data, "KEEP_STAND_INS", "2026-12-01"):
            self.assertEqual(data.stand_in_cut(last), pd.Timestamp("2026-12-01", tz="UTC"))

    def test_a_game_oe_has_with_other_champions_is_not_filled_in(self):
        lg = pd.DataFrame([dict(Team1="X", Team2="Y", DateTime_UTC=pd.Timestamp("2027-01-10T10:00", tz="UTC"), N_GameInMatch=n) for n in ("1", "2")])
        og = pd.DataFrame([dict(blue_key="y", red_key="x", date=pd.Timestamp("2027-01-10T14:00", tz="UTC"), game=1)])
        self.assertEqual(B.same_match(lg, og, {"X": "x", "Y": "y"}).tolist(), [True, False])
        self.assertEqual(B.same_match(lg.iloc[:0], og, {"X": "x", "Y": "y"}).tolist(), [])  # nothing to fill in today
        self.assertEqual(B.same_match(lg, og, {}).tolist(), [False, False])

    def test_patch_is_in_oe_numbers(self):
        g = pd.DataFrame([dict(GameId="g", MatchId="m", Tournament="LCK/2027 Season/Cup", OverviewPage="LCK/2027 Season/Cup", Team1="A", Team2="B", Winner="1", Patch="27.01", N_GameInMatch="1",
                               Gamelength_Number="30", DateTime_UTC=pd.Timestamp("2027-01-14", tz="UTC"),
                               **{f"Team{t}{c}": "1" for t in (1, 2) for c in ("Kills", "Dragons", "RiftHeralds", "VoidGrubs", "Barons", "Towers", "Inhibitors", "Bans", "Picks")})])
        p = pd.DataFrame([dict(GameId="g", Link=f"p{s}{r}", Name="n", Side=s, Role=r, Champion="c", Kills=1, Deaths=1, Assists=1, Gold=9000, CS=200, DamageToChampions=9000, VisionScore=20)
                          for s in ("1", "2") for r in B.ROLE])
        og = pd.DataFrame({"date": [], "blue_key": [], "red_key": [], "league": []})
        m = {"earned_gpm": [1, 0], "team": {}, "player": {}, "league": {"lck": "LCK"}}
        self.assertEqual(set(B.to_oe_rows(g, p, m, og)["patch"]), {17.01})
        self.assertEqual(set(B.to_oe_rows(g, p, {**m, "patch_gap": 0.0}, og)["patch"]), {27.01})


class LeagueCuts(unittest.TestCase):
    def test_each_league_from_its_own_newest_game(self):
        import pandas as pd
        from unittest import mock
        from lolbot import data
        T = lambda s: pd.Timestamp(s, tz="UTC")
        last = pd.Series({"LPL": T("2027-01-14"), "LCK": T("2026-09-20"), "LEC": T("2027-01-11")})
        lg = pd.Series(["LPL", "LCK", "LEC", "NEW"], index=[5, 6, 7, 8])
        with mock.patch.object(data, "LEAGUE_CUT_DAYS", 14):  # a finished league and an unknown one: 14 days back, not to September
            self.assertEqual(data.league_cuts(lg, last, last.max()).dt.strftime("%m-%d").tolist(), ["01-12", "12-31", "01-09", "12-31"])
        with mock.patch.object(data, "LEAGUE_CUT_DAYS", None):
            self.assertEqual(set(data.league_cuts(lg, last, last.max())), {T("2027-01-12")})


if __name__ == "__main__":
    unittest.main()
