"""Joined team names (lolbot.team_ids) and source delays (lolbot.source_lag). Run: python -m unittest discover tests"""
import unittest

import pandas as pd

from lolbot import source_lag as S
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
