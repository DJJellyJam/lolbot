"""What the live paper picks do when something breaks (user, 2026-12-24, item B): no wrong pick and a clear error. Everything runs in a
temporary folder, without network. One match, FlyQuest Academy vs Zeta Kings, with an edge far above 6c, so a missing guard shows as a pick."""
import contextlib
import io
import json
import shutil
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import lolbot.live as L
from lolbot import alerts, fsio, leaguepedia as LP, price_logger as PL

T = lambda s: pd.Timestamp(s, tz="UTC")
NOW, START = T("2027-03-10 12:00"), T("2027-03-10 20:00")
A, B, C = "Alpha Wolves", "Zeta Kings", "Crimson Otters"
KEY = {A: "ta", B: "tb", C: "tc"}


def sched_row(a=A, b=B, start=START, bo="3", winner=None, s1=None, s2=None, ff=None, mid="m1"):
    return dict(Team1=a, Team2=b, start=pd.Timestamp(start), BestOf=bo, tournament="LFL/2027 Season/Spring", Winner=winner, Team1Score=s1, Team2Score=s2,
                MatchId=mid, FF=ff, IsNullified=None)


def kalshi_market(a, b, ask, start="Mar 10, 2027 at 4:00 PM EDT", **kw):
    return {"ticker": f"K-{a}", "event_ticker": "K1", "yes_sub_title": a, "yes_bid_dollars": f"{ask - .02:.4f}", "yes_ask_dollars": f"{ask:.4f}", "open_time": "2027-03-08T00:00:00Z",
            "rules_primary": f"If {a} wins the LFL: {A} vs {B} League of Legends match originally scheduled for {start}, then ...", **kw}


class Box(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="lolbot_fail_"))
        self.addCleanup(shutil.rmtree, self.d, True)
        lp = self.lp = self.d / "data/leaguepedia"
        for x in ("data/leaguepedia", "data/processed", "data/paper", "data/status"):
            (self.d / x).mkdir(parents=True)
        v = {"w_market": .64, "w_model": .40, "scope": "minor", "min_edge": .06}
        (self.d / "data/paper/strategy.json").write_text(json.dumps({"model": "bavg", "venues": {"kalshi": v, "polyus": v}}))
        (lp / "bridge_maps.json").write_text(json.dumps({"team": KEY, "league": {}}))
        (lp / "team_aliases.json").write_text("{}")
        g = [(T("2027-01-20") + pd.Timedelta(days=i), a, b) for i in range(30) for a, b in ((A, B),)] + [(T("2027-03-01"), C, A)]
        games = pd.DataFrame([dict(gameid=f"g{i}", date=t, league="LFL", blue_key=KEY[a], red_key=KEY[b]) for i, (t, a, b) in enumerate(g)])
        tg = pd.DataFrame([dict(gameid=f"g{i}", date=t, league="LFL", team_key=KEY[n], teamname=n) for i, (t, a, b) in enumerate(g) for n in (a, b)])
        for n, x in (("games", games), ("team_games", tg), ("player_games", games[["gameid", "date"]])):
            x.to_parquet(self.d / f"data/processed/{n}.parquet")
        self.now = [NOW]
        self.kalshi = {"markets": [kalshi_market(A, B, .40), kalshi_market(B, A, .62)], "cursor": ""}
        self.events = {"events": [{"slug": "e1", "startTime": START.isoformat(), "createdAt": "2027-03-08T00:00:00Z", "markets": [
            {"slug": "u1", "sportsMarketType": "moneyline", "marketSides": [{"long": True, "description": A}, {"long": False, "description": B}]}]}]}
        self.bbo = {"marketData": {"bestBid": {"value": "0.38"}, "bestAsk": {"value": "0.40"}}}
        self.down, self.asked = {}, []
        self.schedule(sched_row())
        model = lambda m, mk, mu, now, *a: ([.75 if k == "ta" else .25 for k in mk["team_key"]], [], {})
        for obj, n, val in ((L, "ROOT", self.d), (L, "PROC", self.d / "data/processed"), (L, "PAPER", self.d / "data/paper"), (L, "_clock", lambda: self.now[0]),
                            (L, "_get", self.get), (L, "model_probs", model), (LP, "OUT", lp), (LP, "TURNS", self.d / "data/status")):
            p = mock.patch.object(obj, n, val)
            p.start()
            self.addCleanup(p.stop)
        from lolbot import freshguard
        p = mock.patch.object(freshguard, "ROOT", self.d)
        p.start()
        self.addCleanup(p.stop)

    def get(self, url, params=None):
        self.asked.append(url)
        for k, v in self.down.items():
            if k in url:
                raise v
        if "gamma" in url:
            return []
        if url.endswith("/book"):
            return {"marketData": {"bids": [{"px": {"value": "0.38"}, "qty": "100"}], "offers": [{"px": {"value": "0.40"}, "qty": "100"}]}}
        if url.endswith("/orderbook"):
            return {"orderbook_fp": {"yes_dollars": [["0.38", "100"]], "no_dollars": [["0.60", "100"]]}}
        if url.endswith("/bbo"):
            return self.bbo
        return self.events if "polymarket.us" in url else self.kalshi

    def schedule(self, *rows, age_h=0.5):
        d = pd.DataFrame(rows)
        d["start"] = pd.to_datetime(d["start"], utc=True)
        d.to_parquet(self.lp / "schedule_recent.parquet")
        (self.lp / "schedule_recent.json").write_text(json.dumps({"refreshed": (NOW - pd.Timedelta(hours=age_h)).isoformat()}))

    def run_picks(self):
        with contextlib.redirect_stdout(io.StringIO()) as o:
            r = L.picks(.5, 48, 100.0)
        self.out = o.getvalue()
        return r

    def logged(self, name="picks"):
        return fsio.read_jsonl(self.d / f"data/paper/{name}.jsonl")

    @property
    def errors(self):
        f = self.d / "logs/ERRORS.txt"
        return f.read_text(encoding="utf-8") if f.exists() else ""

    def no_pick(self, says=None, rows=True):
        r = self.run_picks()
        self.assertEqual(self.logged(), [])
        self.assertEqual(self.logged("shadow_picks"), [])
        if rows:
            self.assertGreater(len(r), 0)       # the match is still evaluated and can be logged
            self.assertFalse(r["pick"].any())
        if says:
            self.assertIn(says, self.errors)
        return r


class Baseline(Box):
    def test_a_healthy_run_picks_on_both_venues(self):
        self.run_picks()
        self.assertEqual({(d["venue"], d["team"]) for d in self.logged()}, {("kalshi", A), ("polyus", A)})
        self.assertEqual(self.errors, "")


class Schedule(Box):
    def test_old_schedule(self):
        self.schedule(sched_row(), age_h=3.2)
        self.no_pick("last refreshed 3.2 h ago")
        self.schedule(sched_row(), age_h=2.9)
        self.run_picks()
        self.assertEqual(len(self.logged()), 2)

    def test_missing_time_file_and_clock_running_ahead(self):
        (self.lp / "schedule_recent.json").unlink()
        self.no_pick("time of the last successful schedule refresh is missing")
        self.schedule(sched_row(), age_h=-5)
        self.no_pick()

    def test_matches_are_still_logged_without_a_schedule(self):
        self.schedule(sched_row(), age_h=20)
        self.now[0] = NOW + pd.Timedelta(hours=2)  # 6 h before the start
        r = self.no_pick("NO PICKS in this run")
        self.assertTrue(r["guard_failed"].all())
        self.assertEqual({d["kind"] for d in self.logged("considered")}, {"all_series"})

    def test_missing_half_written_or_changed_schedule(self):
        f = self.lp / "schedule_recent.parquet"
        whole = f.read_bytes()
        for what in (None, whole[:len(whole) // 2], b""):
            f.unlink() if what is None else f.write_bytes(what)
            self.no_pick("schedule can't be read")
        for c in ("Winner", "start", "BestOf"):
            pd.DataFrame([sched_row()]).rename(columns={c: "New" + c}).to_parquet(f)
            self.no_pick("schedule can't be read")

    def test_every_guard_that_crashes_blocks(self):
        from lolbot import freshguard
        for obj, n in ((freshguard, "missing"), (L, "busy_matches"), (L, "opener_flags"), (L, "schedule_best_of"), (L, "playoff_flags"), (L, "schedule_league"), (L, "to_play"), (L, "load_schedule")):
            with self.subTest(n), mock.patch.object(obj, n, side_effect=KeyError("boom")):
                shutil.rmtree(self.d / "logs", True)
                (self.d / "data/status/live_errors.jsonl").unlink(missing_ok=True)
                self.no_pick("NO PICKS in this run")

    def test_unreadable_name_maps(self):
        (self.lp / "bridge_maps.json").write_text('{"team": {"Alp')
        self.no_pick("NO PICKS in this run")

    def test_finished_match_unseen_during_an_outage(self):
        # The reviewer's case: Alpha played Otters at 13:00 the day before; the schedule was last read before it ended.
        self.schedule(sched_row(), sched_row(A, C, NOW - pd.Timedelta(hours=14), mid="m0"), age_h=13)
        self.no_pick("last refreshed 13.0 h ago")

    def test_result_not_entered(self):
        self.schedule(sched_row(), sched_row(A, C, NOW - pd.Timedelta(hours=14), mid="m0"))
        self.assertTrue(self.no_pick()["busy_team"].all())

    def test_moved_match(self):
        self.schedule(sched_row(start=START - pd.Timedelta(hours=8, minutes=-20)))  # now at 12:20, the market still says 20:00
        self.no_pick()
        self.schedule(sched_row(start=NOW - pd.Timedelta(minutes=40)))
        with mock.patch.dict(self.kalshi, {"markets": [kalshi_market(A, B, .40, "Mar 10, 2027 at 11:00 AM EDT"), kalshi_market(B, A, .62, "Mar 10, 2027 at 11:00 AM EDT")]}):
            self.events["events"][0]["startTime"] = "2027-03-10T15:00:00Z"
            self.assertTrue(self.no_pick()["started"].all())  # being played, the markets still say 15:00
        self.schedule(sched_row(start=START + pd.Timedelta(days=2)))
        self.no_pick()

    def test_moved_after_the_pick_is_not_picked_twice(self):
        self.run_picks()
        self.schedule(sched_row(start=START + pd.Timedelta(days=1)))
        self.kalshi["markets"] = [kalshi_market(A, B, .35, "Mar 11, 2027 at 4:00 PM EDT"), kalshi_market(B, A, .67, "Mar 11, 2027 at 4:00 PM EDT")]
        self.events["events"][0]["startTime"] = "2027-03-11T20:00:00Z"
        self.run_picks()
        self.assertEqual(len(self.logged()), 2)

    def test_cancelled_forfeited_or_finished_match(self):
        self.schedule(sched_row(C, B, mid="x"))
        self.no_pick()
        self.schedule(sched_row(ff="1"))
        self.no_pick()
        self.schedule(sched_row(start=NOW - pd.Timedelta(hours=1), winner="1", s1="2", s2="0"))
        self.no_pick()

    def test_best_of_unknown(self):
        self.schedule(sched_row(bo=None))
        self.assertTrue(self.no_pick()["bo_unknown"].all())


class Refresh(Box):
    """leaguepedia.recent_schedule: a failed or incomplete answer never replaces the schedule or its time."""
    OLD = [sched_row(mid=f"m{i}", start=NOW + pd.Timedelta(hours=i)) for i in range(20)]

    def setUp(self):
        super().setUp()
        self.schedule(*self.OLD, age_h=2)
        self.before = [(self.lp / n).read_bytes() for n in ("schedule_recent.parquet", "schedule_recent.json")]

    def rows(self, n=20, **drop):
        r = [{**{k: v for k, v in x.items() if k not in ("start", "tournament")}, "DateTime UTC": f"{x['start']:%Y-%m-%d %H:%M:%S}", "OverviewPage": x["tournament"]} for x in self.OLD[:n]]
        return [{k: v for k, v in x.items() if k not in drop} for x in r]

    def refused(self, answer):
        with mock.patch.object(LP, "cargo", side_effect=answer), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(Exception):
                LP.recent_schedule(NOW)
        self.assertEqual(self.before, [(self.lp / n).read_bytes() for n in ("schedule_recent.parquet", "schedule_recent.json")])

    def test_good_answer_is_stamped(self):
        with mock.patch.object(LP, "cargo", return_value=self.rows()), contextlib.redirect_stdout(io.StringIO()):
            LP.recent_schedule(NOW)
        self.assertEqual(L.load_schedule(NOW)[1], None)
        self.assertEqual(json.loads((self.lp / "schedule_recent.json").read_text())["refreshed"], NOW.isoformat())

    def test_down_empty_renamed_unreadable(self):
        down = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Leaguepedia request failed"))
        self.refused(down)
        self.refused(lambda *a, **k: [])
        self.refused(lambda *a, **k: self.rows(Winner=1))
        self.refused(lambda *a, **k: self.rows(MatchId=1))
        self.refused(lambda *a, **k: [{**x, "DateTime UTC": "soon"} for x in self.rows()])

    def test_partial_answer(self):
        few = iter([self.rows(4), self.rows(9)])
        self.refused(lambda *a, **k: next(few))                       # two different partial answers
        with mock.patch.object(LP, "cargo", side_effect=lambda *a, **k: self.rows(4)), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(len(LP.recent_schedule(NOW)), 4)         # the same twice: matches really were removed

    def test_slow_or_rate_limited_answers_leave_time_for_the_picks(self):
        slept = []
        clock = [0.0]
        op = mock.Mock()
        op.open.side_effect = lambda *a, **k: io.BytesIO(b'{"error": {"code": "ratelimited", "info": "ratelimited"}}')
        with mock.patch.object(LP, "_opener", return_value=op), mock.patch.object(LP, "take_turn"), mock.patch.object(LP.time, "monotonic", lambda: clock[0]), \
                mock.patch.object(LP.time, "sleep", lambda s: (slept.append(s), clock.__setitem__(0, clock[0] + s))):
            self.refused_live()
            self.assertLessEqual(sum(slept), LP.RECENT_BUDGET_S)
            slept.clear()
            op.open.side_effect = lambda *a, timeout=60, **k: (clock.__setitem__(0, clock[0] + timeout), (_ for _ in ()).throw(TimeoutError("slow")))[1]
            t0 = clock[0]
            self.refused_live()
            self.assertLessEqual(clock[0] - t0, LP.RECENT_BUDGET_S + 1)
        self.assertIsNone(LP.DEADLINE)

    def refused_live(self):
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
            LP.recent_schedule(NOW)


class Venues(Box):
    def test_one_venue_down(self):
        self.down = {"kalshi.com": urllib.error.URLError("down")}
        self.run_picks()
        self.assertEqual([(d["venue"], d["kalshi_live"]) for d in self.logged()], [("polyus", None)])  # unknown, not "Kalshi isn't quoting"
        self.assertIn("kalshi could not be read", self.errors)

    def test_other_venue_down(self):
        self.down = {"polymarket.us": TimeoutError("slow")}
        self.run_picks()
        self.assertEqual([d["venue"] for d in self.logged()], ["kalshi"])
        self.assertIn("polymarket_us could not be read", self.errors)

    def test_both_down(self):
        self.down = {"kalshi.com": TimeoutError(), "polymarket": TimeoutError()}
        self.no_pick("no picks there in this run", rows=False)

    def test_kalshi_second_page_fails(self):
        first = {**self.kalshi, "cursor": "p2"}
        L._get.__self__.kalshi = first
        get = self.get

        def paged(url, params=None):
            if params and params.get("cursor"):
                raise TimeoutError("second page")
            return get(url, params)
        with mock.patch.object(L, "_get", paged):
            self.run_picks()
        self.assertEqual([d["venue"] for d in self.logged()], ["polyus"])
        self.assertIn("kalshi could not be read", self.errors)

    def test_changed_fields(self):
        good = self.kalshi["markets"]
        for bad in ({"data": good}, {"markets": [{k.replace("_dollars", "_usd"): v for k, v in m.items()} for m in good]}, {"markets": [{**m, "yes_bid_dollars": "38", "yes_ask_dollars": "40"} for m in good]},
                    {"markets": [{**m, "rules_primary": "changed"} for m in good]}, {"markets": [{**m, "yes_ask_dollars": "forty"} for m in good]}, []):
            self.kalshi = bad
            (self.d / "data/status/live_errors.jsonl").unlink(missing_ok=True)
            shutil.rmtree(self.d / "logs", True)
            for f in (self.d / "data/paper").glob("*picks*"):
                f.unlink()
            self.run_picks()
            self.assertEqual([d["venue"] for d in self.logged()], ["polyus"])
            self.assertIn("kalshi could not be read", self.errors)

    def test_changed_fields_polymarket_us(self):
        for ev, bbo in (({"items": []}, self.bbo), (self.events, {"data": {}}), (self.events, {"marketData": {"bestBid": {"value": "38"}, "bestAsk": {"value": "40"}}})):
            self.events, self.bbo = ev, bbo
            (self.d / "data/status/live_errors.jsonl").unlink(missing_ok=True)
            for f in (self.d / "data/paper").glob("*picks*"):
                f.unlink()
            self.run_picks()
            self.assertEqual([d["venue"] for d in self.logged()], ["kalshi"])
            self.assertIn("polymarket_us could not be read", self.errors)

    def test_empty_and_one_sided_books(self):
        self.kalshi["markets"] = [{**m, "yes_bid_dollars": None, "yes_ask_dollars": None} for m in self.kalshi["markets"]]
        self.bbo = {"marketData": {}}
        self.no_pick(rows=False)
        self.kalshi["markets"] = [{**m, "yes_bid_dollars": "0.0000", "yes_ask_dollars": "0.9900"} for m in self.kalshi["markets"]]
        self.bbo = {"marketData": {"bestAsk": {"value": "0.40"}}}
        self.no_pick(rows=False)

    def test_blips_and_rate_limits_are_tried_again(self):
        got = L._get
        real = L.__dict__["_get"]
        L_get = self._real_get
        codes = iter([urllib.error.HTTPError("u", 429, "too many", {}, None), urllib.error.URLError("blip"), io.BytesIO(b'{"a": 1}')])

        def urlopen(*a, **k):
            x = next(codes)
            if isinstance(x, Exception):
                raise x
            return x
        with mock.patch("urllib.request.urlopen", urlopen), mock.patch.object(L.time, "sleep") as z:
            self.assertEqual(L_get("https://x"), {"a": 1})
            self.assertEqual(z.call_count, 2)
        n = []
        with mock.patch("urllib.request.urlopen", side_effect=lambda *a, **k: n.append(1) or (_ for _ in ()).throw(urllib.error.HTTPError("u", 404, "no", {}, None))):
            with self.assertRaises(urllib.error.HTTPError):
                L_get("https://x")
        self.assertEqual(len(n), 1)
        self.assertIs(got, real)

    _real_get = staticmethod(L._get)


class Machine(Box):
    def test_waking_in_the_middle_of_a_run(self):
        ticks = iter([NOW] + [NOW + pd.Timedelta(hours=3)] * 50)  # the lid was closed after the prices were read
        with mock.patch.object(L, "_clock", lambda: next(ticks)):
            r = self.run_picks()
        self.assertEqual(self.logged(), [])
        self.assertFalse(r["pick"].any())
        self.assertIn("prices were 180 minutes old", self.errors)

    def test_overlapping_runs(self):
        lock = self.d / "data/status/picks.lock"
        with fsio.only_one(lock) as first:
            self.assertTrue(first)
            with contextlib.redirect_stdout(io.StringIO()) as o:
                self.assertEqual(L.main(["picks"]), 0)
            self.assertIn("still going", o.getvalue())
            with fsio.only_one(self.d / "data/status/settle.lock"), contextlib.redirect_stdout(io.StringIO()) as o:
                L.main(["settle"])
            self.assertIn("still going", o.getvalue())
        self.assertEqual(self.logged(), [])
        self.run_picks()
        self.run_picks()
        self.assertEqual(len(self.logged()), 2)

    def crash(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), mock.patch.object(L.sys, "argv", ["live", "picks"]), mock.patch.object(L, "fill_check"):
            return L.guarded_main()

    def test_full_disk(self):
        with mock.patch.object(L, "append_jsonl", side_effect=OSError(28, "No space left on device")):
            self.assertEqual(self.crash(), 1)
        self.assertIn("No space left on device", self.errors)
        self.assertEqual(self.logged(), [])
        with mock.patch.object(L, "append_jsonl", side_effect=OSError(28, "full")), mock.patch.object(alerts, "append_jsonl", side_effect=OSError(28, "full")):
            self.assertEqual(self.crash(), 1)  # even the error can't be written: still a clean stop
        # A parquet or JSON file that can't be finished leaves the old one in place and no debris.
        f = self.d / "data/x.parquet"
        fsio.write_parquet(pd.DataFrame({"a": [1]}), f)
        with mock.patch.object(pd.DataFrame, "to_parquet", side_effect=lambda p, **k: (Path(p).write_bytes(b"half"), (_ for _ in ()).throw(OSError(28, "full")))):
            with self.assertRaises(OSError):
                fsio.write_parquet(pd.DataFrame({"a": [2]}), f)
        self.assertEqual((pd.read_parquet(f)["a"].tolist(), [p.name for p in f.parent.glob("*.tmp")]), ([1], []))

    def test_half_written_files(self):
        f = self.d / "data/paper/picks.jsonl"
        self.run_picks()
        whole = f.read_text(encoding="utf-8")
        f.write_text(whole[:-40], encoding="utf-8")   # the last line is cut off
        self.run_picks()                              # that pick is written again on its own line, the other is not repeated
        self.assertEqual(sorted(d["venue"] for d in self.logged()), ["kalshi", "polyus"])
        for n in ("data/processed/games.parquet", "data/processed/team_games.parquet", "data/paper/strategy.json"):
            p, keep = self.d / n, (self.d / n).read_bytes()
            f.unlink(missing_ok=True)
            (self.d / "data/status/live_errors.jsonl").unlink(missing_ok=True)
            p.write_bytes(keep[:len(keep) // 2])
            self.assertEqual(self.crash(), 1)
            self.assertEqual(self.logged(), [])
            self.assertIn("stopped with", self.errors)
            p.write_bytes(keep)

    def test_the_same_error_is_written_once_in_three_hours(self):
        self.schedule(sched_row(), age_h=5)
        for h in (0, 1, 2, 3.1):
            self.now[0] = NOW + pd.Timedelta(hours=h)
            self.run_picks()
        self.assertEqual(self.errors.count("NO PICKS"), 2)
        self.assertEqual(len(alerts.recent(NOW + pd.Timedelta(hours=4), self.d)), 2)


class Fills(Box):
    def nap(self, s):
        self.slept.append(s)
        self.now[0] += pd.Timedelta(seconds=s)

    def setUp(self):
        super().setUp()
        self.slept = []

    def fills(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return L.fill_check(self.nap)

    def test_second_look_two_minutes_later(self):
        self.run_picks()
        book = {"marketData": {"bids": [], "offers": [{"px": {"value": "0.43"}, "qty": "10"}, {"px": {"value": "0.44"}, "qty": "10"}]}}
        get = self.get
        with mock.patch.object(L, "_get", lambda u, p=None: book if u.endswith("/book") else get(u, p)):
            self.assertEqual(self.fills(), 2)
        f = {d["venue"]: d for d in self.logged("picks_fills")}
        self.assertEqual((f["polyus"]["price_2m"], f["polyus"]["usd_0c_2m"], f["polyus"]["usd_1c_2m"], f["polyus"]["usd_signal_1c_2m"]), (.43, 4.3, 8.7, 0))
        self.assertEqual((f["kalshi"]["price_2m"], f["kalshi"]["cost_2m"]), (.40, .42))
        self.assertAlmostEqual(sum(self.slept), 120)
        self.assertEqual([d["delay_s"] for d in f.values()], [120, 120])
        self.assertEqual(self.fills(), 0)

    def test_unreadable_book_is_tried_again_then_given_up(self):
        self.run_picks()
        self.down = {"book": TimeoutError("slow")}
        self.assertEqual(self.fills(), 0)
        self.now[0] = NOW + pd.Timedelta(minutes=10)
        self.down = {"orderbook": TimeoutError("slow")}
        self.assertEqual(self.fills(), 1)
        self.now[0] = NOW + pd.Timedelta(minutes=30)
        self.assertEqual(self.fills(), 1)
        f = {d["venue"]: d for d in self.logged("picks_fills")}
        self.assertEqual((f["polyus"]["status"], f["polyus"]["late"], f["kalshi"]["status"]), ("ok", True, "not read"))

    def test_main_result_uses_the_later_price(self):
        self.run_picks()
        self.fills()
        get = self.get
        done = lambda u, p=None: {"settlement": "1"} if u.endswith("/settlement") else {"market": {"result": "yes"}} if "/markets/K-" in u else get(u, p)
        self.now[0] = START + pd.Timedelta(hours=5)
        with mock.patch.object(L, "_get", done), contextlib.redirect_stdout(io.StringIO()) as o:
            L.settle()
        s = self.logged("settled")
        self.assertTrue(all(abs(d["pnl_per_contract_2m"] - (1 - d["cost_2m"])) < 1e-9 for d in s) and len(s) == 2)
        self.assertLess(o.getvalue().index("MAIN RESULT"), o.getvalue().index("At the signal price"))


class ClockChanges(unittest.TestCase):
    """March 14 and November 7, 2027 in the US; March 28 and October 31 in Europe. Everything is stored in UTC."""

    def test_kalshi_start_times(self):
        m = lambda t: PL.kalshi_start({"rules_primary": f"originally scheduled for {t}, then"})[0]
        self.assertEqual(pd.Timestamp(m("Mar 13, 2027 at 1:00 PM EST")), T("2027-03-13 18:00"))
        self.assertEqual(pd.Timestamp(m("Mar 14, 2027 at 1:00 PM EDT")), T("2027-03-14 17:00"))
        self.assertEqual(pd.Timestamp(m("Nov 7, 2027 at 12:30 AM EDT")), T("2027-11-07 04:30"))
        self.assertEqual(pd.Timestamp(m("Nov 7, 2027 at 1:30 AM EST")), T("2027-11-07 06:30"))

    def test_daily_update_slots(self):
        import os
        from datetime import datetime, timezone
        from lolbot import watch
        if datetime(2027, 1, 1, 12).astimezone().utcoffset().total_seconds() != -6 * 3600 or datetime(2027, 7, 1, 12).astimezone().utcoffset().total_seconds() != -5 * 3600:
            self.skipTest("only on a machine set to US Central time")
        U = lambda *a: datetime(*a, tzinfo=timezone.utc)
        self.assertEqual(watch.last_slot(U(2027, 3, 13, 20)), U(2027, 3, 13, 13, 30))
        self.assertEqual(watch.last_slot(U(2027, 3, 14, 20)), U(2027, 3, 14, 12, 30))   # 07:30 local is an hour earlier in UTC now
        self.assertEqual(watch.last_slot(U(2027, 11, 7, 20)), U(2027, 11, 7, 13, 30))
        self.assertEqual(watch.last_slot(U(2027, 11, 7, 12, 40)), U(2027, 11, 7, 0, 30))

    def test_runs_across_the_change(self):
        from datetime import datetime, timedelta, timezone
        from lolbot import runs
        with tempfile.TemporaryDirectory() as d:
            for a in (datetime(2027, 3, 14, 6, tzinfo=timezone.utc), datetime(2027, 11, 7, 4, tzinfo=timezone.utc)):
                p = Path(d) / "r.jsonl"
                p.write_text("".join(json.dumps({"task": "paper-picks", "start": (a + timedelta(minutes=10 * i)).isoformat(), "ok": True}) + "\n" for i in range(37)))
                self.assertEqual(runs.missed(6, a + timedelta(hours=6), p)["paper-picks"]["gaps"], [])


if __name__ == "__main__":
    unittest.main()
