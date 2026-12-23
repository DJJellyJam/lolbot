"""Guards, logs and pick fields of lolbot.live (review items A2, A3, B2). Run: python -m unittest discover tests"""
import unittest
import pandas as pd
import lolbot.live as L
from lolbot.freshguard import missing

T = lambda s: pd.Timestamp(s, tz="UTC")
NOW = T("2027-03-10 12:00")
KEY = {"A": "a", "B": "b", "C": "c", "D": "d"}.get


def sched(*rows):
    c = ["Team1", "Team2", "start", "BestOf", "Winner", "Team1Score", "Team2Score", "FF", "IsNullified", "tournament"]
    return pd.DataFrame([(*r, *(["", "0", "LFL"][len(r) - 7:])) for r in rows], columns=c).assign(start=lambda d: pd.to_datetime(d.start, utc=True))


def games(*rows):
    return pd.DataFrame([(T(d), b, r) for d, b, r in rows], columns=["date", "blue_key", "red_key"])


def late(s, g, **k):
    m = missing(s, g, KEY, NOW, **k)
    return {k for k in (*m.k1, *m.k2) if isinstance(k, str)}


class Freshness(unittest.TestCase):
    AB = ("A", "B", "2027-03-09 18:00", "3", "1", "2", "0")

    def test_newer_game_of_another_league_does_not_hide_a_missing_match(self):
        s = sched(self.AB, ("C", "D", "2027-03-10 08:00", "1", "2", "0", "1"))
        g = games(("2027-03-10 08:05", "c", "d"))
        old_rule = s[(s.Winner != "") & (s.start > g.date.max()) & (s.start < NOW)]
        self.assertEqual(len(old_rule), 0)              # the global rule saw nothing wrong
        self.assertEqual(late(s, g), {"a", "b"})        # per team: A and B are blocked, C and D are not

    def test_complete_partial_and_delayed_series(self):
        g1, g2 = ("2027-03-09 20:10", "a", "b"), ("2027-03-09 21:00", "b", "a")
        self.assertEqual(late(sched(self.AB), games(g1, g2)), set())       # two hours late, sides swapped
        self.assertEqual(late(sched(self.AB), games(g1)), {"a", "b"})      # only game 1 has arrived
        self.assertEqual(late(sched(self.AB), games(("2027-03-07 20:10", "a", "b"), ("2027-03-07 21:00", "a", "b"))), {"a", "b"})

    def test_double_header_needs_the_games_of_both_matches(self):
        s = sched(("A", "B", "2027-03-09 15:00", "1", "1", "1", "0"), ("A", "B", "2027-03-09 17:00", "1", "2", "0", "1"))
        self.assertEqual(late(s, games(("2027-03-09 15:05", "a", "b"))), {"a", "b"})
        self.assertEqual(late(s, games(("2027-03-09 15:05", "a", "b"), ("2027-03-09 17:05", "b", "a"))), set())

    def test_not_finished_forfeited_or_annulled_matches_do_not_block(self):
        self.assertEqual(late(sched(("A", "B", "2027-03-10 11:00", "3", "", "1", "0")), games()), set())
        self.assertEqual(late(sched(self.AB + ("1",)), games()), set())
        self.assertEqual(late(sched(self.AB + ("", "1")), games()), set())

    def test_drawn_bo2_and_unknown_opponent(self):
        self.assertEqual(late(sched(("A", "B", "2027-03-09 18:00", "2", "0", "1", "1")), games()), {"a", "b"})
        s = sched(("A", "Mystery", "2027-03-09 18:00", "1", "1", "1", "0"))
        self.assertEqual(late(s, games()), {"a"})
        self.assertEqual(late(s, games(("2027-03-09 18:05", "a", "zz"))), set())

    def test_unknown_opponent_next_to_known_ones(self):
        # Known and unknown names in one table: pandas stores the unknown one as NaN, not None.
        s = sched(self.AB, ("A", "Mystery", "2027-03-09 15:00", "1", "1", "1", "0"), ("Mystery", "C", "2027-03-09 15:00", "1", "1", "1", "0"))
        ab = [("2027-03-09 18:10", "a", "b"), ("2027-03-09 19:00", "b", "a")]
        self.assertEqual(late(s, games(*ab, ("2027-03-09 15:05", "a", "zz"), ("2027-03-09 15:05", "c", "zz"))), set())
        self.assertEqual(late(s, games(*ab, ("2027-03-09 15:05", "c", "zz"))), {"a"})  # its games against B don't hide the missing one

    def test_uncovered_competitions_block_for_four_days_only(self):
        s = sched(("A", "B", "2027-03-05 18:00", "1", "1", "1", "0"), ("C", "D", "2027-03-09 18:00", "1", "1", "1", "0"))
        self.assertEqual(late(s, games(), covered=lambda t: False), {"c", "d"})
        self.assertEqual(late(s, games(), covered=lambda t: True), {"a", "b", "c", "d"})


class Busy(unittest.TestCase):
    def busy(self, *rows, start="2027-03-10 20:00"):
        return L.is_busy(L.busy_matches(sched(*rows), NOW, KEY), "a", "b", T(start))

    def test_other_match_ahead_running_or_done(self):
        self.assertTrue(self.busy(("A", "C", "2027-03-10 15:00", "3", "", "", "")))
        self.assertTrue(self.busy(("A", "C", "2027-03-10 07:30", "5", "", "2", "2")))    # a long Bo5 still on (old rule: 3 h only)
        self.assertFalse(self.busy(("A", "C", "2027-03-10 10:00", "3", "1", "2", "0")))  # finished: freshness guard's business
        self.assertFalse(self.busy(("A", "B", "2027-03-10 20:00", "3", "", "", "")))     # the match itself
        self.assertFalse(self.busy(("A", "C", "2027-03-11 20:00", "3", "", "", "")))     # later


def rec(lead, pick=False, venue="kalshi", event="E1", market="M1", team="A", edge=0.1):
    return dict(lead_h=lead, pick=pick, venue=venue, event=event, market=market, team=team, edge=edge)


class Considered(unittest.TestCase):
    def test_any_run_in_the_window_logs_once(self):
        log = []
        for lead in (6.6, 6.43, 6.27, 5.9, 5.6, 5.4):  # the run at the top of the hour is missing
            log += L.rows_to_log([rec(lead), rec(lead, market="M2", team="B")], log)
        self.assertEqual([(d["kind"], d["market"], d["lead_h"]) for d in log], [("all_series", "M1", 6.43), ("all_series", "M2", 6.43)])

    def test_repeated_pick_rows_are_written_once(self):
        log = []
        for lead in (30, 29.8, 6.2, 6.0):
            log += L.rows_to_log([rec(lead, True), rec(lead, True, market="M2", team="B", edge=0.07)], log)
        self.assertEqual([(d["kind"], d["market"]) for d in log], [("pick", "M1"), ("all_series", "M1"), ("all_series", "M2")])
        self.assertEqual(len(L.rows_to_log([rec(30, True, venue="polyus")], log)), 1)  # another venue is its own series


class PickFields(unittest.TestCase):
    K = pd.DataFrame([dict(team_key="a", opp_key="b", bid=0.01, ask=0.99, start=NOW), dict(team_key="b", opp_key="a", bid=0.40, ask=0.44, start=NOW)])

    def test_kalshi_view(self):
        self.assertEqual(L.kalshi_view(self.K, "a", "b", NOW), (True, 0.58))  # from the opponent's contract
        self.assertEqual(L.kalshi_view(self.K[:1], "a", "b", NOW), (False, None))
        self.assertEqual(L.kalshi_view(self.K, "a", "c", NOW), (False, None))
        self.assertEqual(L.kalshi_view(self.K, "a", "b", NOW + pd.Timedelta(days=2)), (False, None))
        self.assertEqual(L.kalshi_view(None, "a", "b", NOW), (None, None))    # Kalshi down is not "not quoting"

    def test_depth_on_every_side_and_route(self):
        book = {"marketData": {"bids": [{"px": {"value": "0.38"}, "qty": "10"}, {"px": {"value": "0.40"}, "qty": "100"}],
                               "offers": [{"px": {"value": "0.45"}, "qty": "10"}, {"px": {"value": "0.44"}, "qty": "20"}]}}
        kb = {"orderbook_fp": {"yes_dollars": [["0.30", "5"], ["0.40", "50"]], "no_dollars": [["0.55", "10"], ["0.56", "20"]]}}
        get0 = L._get
        self.addCleanup(setattr, L, "_get", get0)
        L._get = lambda url, params=None: kb if "orderbook" in url else book
        d = lambda **k: [L.add_depth(k)[f"usd_{c}c"] for c in (0, 1, 2)]
        self.assertEqual(d(venue="polyus", market="m", outcome_index=0, price=0.44), [8.8, 13.3, 13.3])
        self.assertEqual(d(venue="polyus", market="m", outcome_index=1, price=0.60), [60.0, 60.0, 66.2])
        self.assertEqual(d(venue="kalshi", route="direct", route_market="k", price=0.44), [8.8, 13.3, 13.3])
        self.assertEqual(d(venue="kalshi", route="no_opponent", route_market="k", price=0.60), [30.0, 30.0, 30.0])
        L._get = lambda *a, **k: 1 / 0
        self.assertIn("book_error", L.add_depth(dict(venue="polyus", market="m", outcome_index=0, price=0.4)))


class Settlement(unittest.TestCase):
    def test_shadow_book_settles_once_and_reports_groups_apart(self):
        import contextlib, io, tempfile
        from pathlib import Path
        for n in ("_get", "PAPER"):
            self.addCleanup(setattr, L, n, getattr(L, n))
        with tempfile.TemporaryDirectory() as tmp:
            L.PAPER, L._get = Path(tmp), lambda url, params=None: {"settlement": "1"}
            row = lambda m, live, op, i: dict(ts="t", venue="polyus", market=m, team="A", outcome_index=i, cost=0.5, stake=0.0,
                                              kalshi_live=live, opener=op, usd_1c=80.0 if live is False else None)
            L.append_jsonl(L.PAPER / "shadow_picks.jsonl", [row("m1", False, False, 0), row("m2", True, False, 1), row("m3", False, True, 0)])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                L.settle("shadow_picks", "shadow_settled")
                L.settle("shadow_picks", "shadow_settled")
            done = L.read_jsonl(L.PAPER / "shadow_settled.jsonl")
            self.assertEqual([d["won"] for d in done], [1.0, 0.0, 1.0])
            self.assertFalse((L.PAPER / "settled.jsonl").exists())  # never mixed with the picks
        s = buf.getvalue()
        self.assertIn("polyus | Kalshi not quoting (early): 1, flat-stake ROI +100.0%, median $80 within 1c, 100% with $50 or more", s)
        self.assertIn("polyus | Kalshi quoting: 1, flat-stake ROI -100.0%, median $0", s)
        self.assertIn("(early) | season opener: 1", s)


if __name__ == "__main__":
    unittest.main()
