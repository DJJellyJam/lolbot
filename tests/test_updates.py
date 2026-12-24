"""Daily update, watcher and price logger (review items A1, A4, A5). No network. Run: python -m unittest discover tests"""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from lolbot import daily, fsio, price_logger as P, watch


class Network(unittest.TestCase):
    def test_waits_until_the_network_is_back(self):
        t, seen = [0.0], iter([False, False, False, True])
        self.assertTrue(daily.wait_for_network(1800, lambda: next(seen), lambda s: t.__setitem__(0, t[0] + s), lambda: t[0]))
        self.assertGreater(t[0], 10)
        self.assertFalse(daily.wait_for_network(600, lambda: False, lambda s: t.__setitem__(0, t[0] + s), lambda: t[0]))

    def test_getaddrinfo_failure_counts_as_offline(self):
        self.assertFalse(daily.online(hosts=("no-such-host.invalid",)))

    def go(self, name, codes):
        calls, slept = [], []
        def step(n, a, log):
            calls.append(n)
            return {"step": n, "exit": codes[min(len(calls), len(codes)) - 1], "seconds": 0}
        r = daily.run_retry(name, [], io.StringIO(), step=step, wait_net=lambda: True, sleep=slept.append)
        return r["exit"], len(calls), slept

    def test_downloads_are_retried_with_backoff_and_other_steps_are_not(self):
        self.assertEqual(self.go("OE download 2026", [1, 1, 0]), (0, 3, [30, 120]))
        self.assertEqual(self.go("OE download 2026", [1]), (1, 4, [30, 120, 300]))
        self.assertEqual(self.go("processed tables", [1]), (1, 1, []))


class Folder(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        p = Path(self.d.name)
        for m, k, v in ((daily, "STATUS", p), (daily, "STATE", p / "s.json"), (daily, "LOGS", p), (daily, "ERRORS", p / "E.txt")):
            self.addCleanup(setattr, m, k, getattr(m, k))
            setattr(m, k, v)

    def swap(self, k, v):
        self.addCleanup(setattr, daily, k, getattr(daily, k))
        setattr(daily, k, v)

    def test_offline_and_failed_updates_are_recorded(self):
        self.swap("wait_for_network", lambda *a: False)
        self.assertEqual(daily.main([]), 1)
        self.assertEqual(daily.read_state()["full"]["state"], "offline")
        self.assertIn("no network", daily.ERRORS.read_text())
        self.swap("wait_for_network", lambda *a: True)
        self.swap("freshness", list)
        self.swap("steps", lambda now: [("tables", ["x"], True), ("side", ["y"], False)])
        for codes, state in (({"tables": 1, "side": 0}, "failed"), ({"tables": 0, "side": 1}, "ok"), ({"tables": 0, "side": 0}, "ok")):
            self.swap("run_step", lambda n, a, log: {"step": n, "exit": codes[n], "seconds": 0})
            daily.main([])
            self.assertEqual(daily.read_state()["full"]["state"], state)
        self.assertFalse(daily.ERRORS.exists())  # a clean run clears it

    def test_a_killed_update_stays_running_and_frees_the_lock(self):
        code = ("import sys,pathlib,os;from lolbot import daily as d;d.STATUS=pathlib.Path(sys.argv[1]);d.STATE=d.STATUS/'s.json'\n"
                "c=d.update_lock();assert c.__enter__();d.set_state('full',state='running',started='2027-01-05T13:30:00Z');print(os.getpid(),flush=True);input()")
        q = subprocess.Popen([sys.executable, "-c", code, self.d.name], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=dict(os.environ))
        pid = int(q.stdout.readline())  # not q.pid: a venv's python.exe only launches the real one
        with daily.update_lock() as mine:
            self.assertFalse(mine)
        os.kill(pid, 9); q.wait(); q.stdin.close(); q.stdout.close()
        with daily.update_lock() as mine:
            self.assertTrue(mine)
        self.assertEqual(daily.read_state()["full"]["state"], "running")

    def test_torn_log_line_is_survived(self):
        f = Path(self.d.name) / "x.jsonl"
        f.write_text('{"a": 1}\n{"a": 2', encoding="utf-8")
        fsio.append_jsonl(f, [{"a": 3}])
        self.assertEqual([d["a"] for d in fsio.read_jsonl(f)], [1, 3])


class Watch(unittest.TestCase):
    slot = datetime(2027, 3, 9, 7, 30).astimezone().astimezone(timezone.utc)
    at = lambda self, m: self.slot + timedelta(minutes=m)
    z = lambda self, m: self.at(m).strftime("%Y-%m-%dT%H:%M:%SZ")

    def test_reruns_failed_killed_and_missed_updates(self):
        due = lambda s, now, tries=0: watch.full_due(s, {"slot": self.slot.isoformat(), "tries": tries}, self.at(now))
        self.assertIsNone(due({"state": "ok", "started": self.z(0)}, 60))
        self.assertIsNone(due({"state": "failed", "started": self.z(0)}, 10))         # too soon
        self.assertIn("failed", due({"state": "failed", "started": self.z(0)}, 25))
        self.assertIn("killed", due({"state": "running", "started": self.z(0)}, 25))
        self.assertIn("no network", due({"state": "offline", "started": self.z(0)}, 45))
        self.assertIn("never ran", due({"state": "ok", "started": self.z(-700)}, 10))  # laptop was asleep
        self.assertIsNone(due({"state": "failed", "started": self.z(60)}, 90, 3))      # 4th try: 3 h apart
        self.assertIsNotNone(due({"state": "failed", "started": self.z(60)}, 245, 3))

    def test_missing_match_is_tried_again_with_spacing(self):
        import pandas as pd
        m = pd.DataFrame({"MatchId": ["x", "y"], "Team1": "A", "Team2": "B", "start": "s"})
        mem = {"x": {"tries": 1, "last": self.at(0).isoformat()}}
        self.assertEqual(watch.new_matches(m, mem, self.at(10)), ["y"])
        self.assertEqual(watch.new_matches(m, mem, self.at(21)), ["x", "y"])


class Logger(unittest.TestCase):
    def test_first_seen_and_first_two_sided(self):
        ix = {}
        row = lambda b, a: [{"venue": "kalshi", "market": "K", "yes_bid": b, "yes_ask": a}, {"venue": "polymarket", "market": "p"}]
        for ts, b, a in (("t1", 0.0, 1.0), ("t2", None, 0.4), ("t3", 0.3, 0.4), ("t4", 0.2, 0.4)):
            r = row(b, a)
            P.update_index(r, ix, ts)
        self.assertEqual(ix, {"kalshi|K": {"first_seen": "t1", "first_two_sided": "t3"}})
        self.assertEqual((r[0]["first_seen"], r[0]["first_two_sided"]), ("t1", "t3"))

    def test_full_books_far_ahead_in_batches(self):
        calls = []
        def get(url, params=None, retries=2):
            calls.append(url)
            if "orderbooks" in url:
                tk = [x.split("=")[1] for x in url.split("?")[1].split("&")]
                lv = [[f"{i / 100:.2f}", "5"] for i in range(1, 31)]
                return {"orderbooks": [{"ticker": k, "orderbook_fp": {"yes_dollars": lv, "no_dollars": lv}} for k in tk]}
            s = params["series_ticker"]
            return {"markets": [{"ticker": f"{s}-{i}", "event_ticker": "e", "rules_primary": "originally scheduled for Mar 30, 2027 at 3:00 AM EDT"}
                                for i in range(150)] if s == "KXLOLGAME" else []}
        self.addCleanup(setattr, P, "get_json", P.get_json)
        P.get_json = get
        rows = P.kalshi_snapshot("2027-03-01T00:00:00Z")  # a month ahead of the match
        self.assertEqual((len(rows), sum("orderbooks" in c for c in calls)), (150, 2))
        self.assertTrue(all(len(r["depth"]["yes_bids"]) == 30 and r["depth"]["yes_bids"][0][0] == 0.30 for r in rows))
        P.get_json = lambda *a, **k: 1 / 0
        self.assertIn("error", P.kalshi_books(["a"])["a"])


class LeaguepediaTurns(unittest.TestCase):
    def test_background_download_waits_for_scheduled_tasks(self):
        import os, tempfile, time
        from pathlib import Path
        from unittest import mock
        from lolbot import leaguepedia as LP
        with tempfile.TemporaryDirectory() as tmp:
            f, naps = Path(tmp) / "leaguepedia_scheduled", []

            def nap(s):  # sleeping makes the stamps older
                naps.append(s)
                for p in Path(tmp).iterdir():
                    os.utime(p, (p.stat().st_mtime - s,) * 2)
            with mock.patch.multiple(LP, TURNS=Path(tmp), BACKGROUND=False, _session={"pace": 0.0}, _last=[-1e9]), mock.patch.object(LP.time, "sleep", nap):
                LP.take_turn()
                self.assertTrue(f.exists())
                self.assertEqual(naps, [])
                LP.BACKGROUND = True
                LP.take_turn()
                self.assertGreaterEqual(sum(naps), LP.YIELD_S - 5)
                os.utime(f, (time.time() - 1000,) * 2)
                t = f.stat().st_mtime
                LP.take_turn()
                self.assertEqual(f.stat().st_mtime < time.time() - 900, True)  # the background job leaves no scheduled stamp


if __name__ == "__main__":
    unittest.main()
