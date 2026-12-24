"""Joined team names (lolbot.team_ids) and source delays (lolbot.source_lag). Run: python -m unittest discover tests"""
import unittest

import pandas as pd

from lolbot import source_lag as S
from lolbot import team_ids as I
from lolbot.team_ids import joined

T = lambda s: pd.Timestamp(s, tz="UTC")


class Ids(unittest.TestCase):
    def test_only_a_bare_name_is_joined_to_its_id(self):
        r = lambda k, n, d, o="oe:team:z": dict(team_key=k, teamname=n, date=T(d), opp_key=o)
        d = pd.DataFrame([r("name:Bubliki", "Bubliki", "2026-04-29"), r("oe:team:b", "Bubliki", "2026-06-03"),
                          r("name:Old", "Old", "2025-01-01"), r("oe:team:o", "Old", "2026-06-01"),              # too long ago
                          r("name:Two", "Two", "2026-05-01"), r("oe:team:1", "Two", "2026-05-02"), r("oe:team:2", "Two", "2026-05-03"),  # not clear which
                          r("name:Foe", "Foe", "2026-05-01", "oe:team:f"), r("oe:team:f", "Foe", "2026-05-01", "name:Foe"),  # they met
                          r("oe:team:x", "Same", "2026-05-01"), r("oe:team:y", "Same", "2026-05-02")])           # two IDs: never joined
        self.assertEqual(joined(d), {"name:Bubliki": "oe:team:b"})


class Rule(unittest.TestCase):
    """5 starters under the bare name in March, then under the ID in April."""

    def tables(self, first, then):
        tg, pg = [], []
        for g, day, key, five in (("g1", "2026-03-01", "name:Gob", first), ("g2", "2026-04-01", "oe:team:g", then)):
            for side, k, n, names in (("Blue", key, "Gob", five), ("Red", "oe:team:z" + g, "Foe " + g, [f"foe{g}{i}" for i in range(5)])):
                tg.append(dict(gameid=g, side=side, team_key=k, teamname=n, date=T(day), league="X"))
                pg += [dict(gameid=g, side=side, team_key=k, player_key=("name:" if key.startswith("name") else "oe:") + x, playername=x, date=T(day)) for x in names]
        return pd.DataFrame(tg), pd.DataFrame(pg)

    def test_three_shared_players_join_and_a_tag_is_not_a_new_person(self):
        tg, pg = self.tables(["GOB a", "GOB b", "GOB c", "d", "e"], ["a", "GOB b", "c", "x", "y"])
        t, p, e = I.apply(tg, pg, log=False)
        self.assertEqual((e[0]["join"], e[0]["shared"]), (True, ["a", "b", "c"]))
        self.assertNotIn("name:Gob", set(t["team_key"]) | set(p["team_key"]))

    def test_two_shared_players_need_listed_roster_moves(self):
        tg, pg = self.tables(list("abcde"), list("abxyz"))
        self.assertFalse(I.decide(tg, pg)[0]["join"])
        mv = lambda names: pd.DataFrame([dict(date=T("2026-03-20"), player=n, team="Gob", direction="Join") for n in names])
        self.assertFalse(I.decide(tg, pg, mv("xy"))[0]["join"])
        self.assertTrue(I.decide(tg, pg, mv("xyz"))[0]["join"])
        self.assertFalse(I.decide(*self.tables(list("abcde"), list("vwxyz")), mv("vwxyz"))[0]["join"])  # nobody stayed: not the same team

    def test_games_before_a_long_break_are_not_joined(self):
        tg, pg = self.tables(list("abcde"), list("abcxy"))
        o = lambda d: d[d["gameid"] == "g1"].assign(gameid="g0", date=T("2025-05-01"))
        t, p, e = I.apply(pd.concat([tg, o(tg)], ignore_index=True), pd.concat([pg, o(pg)], ignore_index=True), log=False)
        self.assertTrue(e[0]["join"])
        for d in (t, p):
            self.assertEqual(set(d.loc[d["team_key"] == "name:Gob", "gameid"]), {"g0"})
        t, p, e = I.apply(pd.concat([tg, o(tg)], ignore_index=True), pd.concat([pg[pg["gameid"] == "g2"], o(pg)], ignore_index=True), log=False)
        self.assertFalse(e[0]["join"])                       # players of the old games are no evidence

    def test_the_freshness_guard_follows_a_new_join(self):
        import json, tempfile
        from pathlib import Path
        from unittest import mock
        from lolbot import freshguard
        with tempfile.TemporaryDirectory() as t:
            r = Path(t)
            (r / "data/leaguepedia").mkdir(parents=True)
            (r / "data/leaguepedia/bridge_maps.json").write_text(json.dumps({"team": {"Gob": "name:Gob", "Sep": "name:Sep", "Foe": "oe:team:z"}}), encoding="utf-8")
            (r / "joins.json").write_text(json.dumps([dict(name="name:Gob", id="oe:team:g", join=True), dict(name="name:Sep", id="oe:team:s", join=False)]), encoding="utf-8")
            with mock.patch.object(freshguard, "ROOT", r), mock.patch.object(I, "STATE", r / "joins.json"):
                self.assertEqual(freshguard.bridge_names(), {"Gob": "oe:team:g", "Sep": "name:Sep", "Foe": "oe:team:z"})


class Lag(unittest.TestCase):
    def test_first_sight_of_each_source(self):
        sched = pd.DataFrame([dict(MatchId="m", start=T("2027-01-10T10:00"), tournament="x", Winner="1", Team1Score="1", Team2Score="0", BestOf="1", Team1="A", Team2="B")])
        sb = pd.DataFrame([dict(GameId="g", MatchId="m", DateTime_UTC=T("2027-01-10T10:05"), Gamelength_Number="30")])
        st, ok = {"other": {}}, lambda t: True
        S.note(st, sched, sb.iloc[:0], set(), T("2027-01-10T11:00"), ok)
        S.note(st, sched, sb, set(), T("2027-01-10T12:00"), ok)
        S.note(st, sched, sb, {"g"}, T("2027-01-11T12:00"), ok)
        S.note(st, sched, sb, {"g"}, T("2027-01-12T12:00"), ok)
        self.assertEqual({k: v[8:13] for k, v in st["m"]["seen"].items()}, {"schedule": "10T11", "scoreboard": "10T12", "oe": "11T12"})
        self.assertTrue(st["m"]["end"].startswith("2027-01-10T10:35"))
        first = {}
        S.note(first, sched, sb, {"g"}, T("2027-01-10T12:00"), ok)
        self.assertEqual(set(first["m"]["seen"].values()), {None})  # already there when we started: unknown


if __name__ == "__main__":
    unittest.main()
