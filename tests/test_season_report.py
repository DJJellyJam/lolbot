"""H42 reads, price-file compression and the season report's helpers (part M). Run: python -m unittest discover tests"""
import gzip, json, tempfile, unittest
from pathlib import Path
import numpy as np, pandas as pd
from lolbot import h42, season_report as R
from lolbot.polyus import taker_fee

T0 = pd.Timestamp("2027-04-01 12:00", tz="UTC")


def pk(n, clv=0.05, usd=80.0, live=False, sd=0.01, seed=0):
    r = np.random.default_rng(seed); out = []
    for i in range(n):
        lad = [[0.40, usd / 0.40]] if usd else None
        cost = 0.40 + taker_fee(0.40)
        out.append(dict(venue="polyus", kalshi_live=live, ts=T0, start=T0 + pd.Timedelta(days=i // 2, hours=i % 2), price=0.40, cost=cost,
                        ladder=lad, usd_1c=usd or None, close_mid=cost + clv + r.normal(0, sd)))
    return pd.DataFrame(out)


class H42(unittest.TestCase):
    def test_fill_cost_walks_the_book_with_the_fee(self):
        usd, c = h42.fill_cost([[0.40, 100], [0.41, 100], [0.42, 1000]], 0.40)
        self.assertAlmostEqual(usd, 81.0); self.assertAlmostEqual(c, (0.40 + taker_fee(0.40) + 0.41 + taker_fee(0.41)) / 2)  # 0.42 is too far
        usd, c = h42.fill_cost([[0.40, 100], [0.41, 1000]], 0.40)
        self.assertAlmostEqual(usd, 100.0); n2 = 60 / 0.41  # $40 at 0.40, then $60 at 0.41
        self.assertAlmostEqual(c, (100 * (0.40 + taker_fee(0.40)) + n2 * (0.41 + taker_fee(0.41))) / (100 + n2))
        self.assertEqual(h42.fill_cost(None, 0.40)[0], 0.0)

    def test_two_reads_each_stored_once(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "r.json"
            self.assertEqual(len(h42.read(pk(39), f, T0)), 1); self.assertFalse(f.exists())
            h42.read(pk(41), f, T0); a = json.loads(f.read_text()); self.assertEqual((list(a), a["interim"]["n"], a["interim"]["pass"]), (["interim"], 40, True))
            h42.read(pk(80, clv=-0.2), f, T0); self.assertEqual(json.loads(f.read_text()), a)  # no other read, nothing recomputed
            h42.read(pk(130), f, T0); b = json.loads(f.read_text()); self.assertEqual((b["interim"], b["final"]["n"], b["final"]["level"]), (a["interim"], 100, 0.94))

    def test_good_prices_without_money_do_not_pass(self):
        d = pd.concat([pk(20, clv=0.30, usd=2.0), pk(20, clv=-0.03, usd=90.0, seed=1)], ignore_index=True)
        r = h42.evaluate(h42.prepare(d), 0.99)
        self.assertGreater(r["clv_unweighted"], 10); self.assertLess(r["clv_weighted"], 0); self.assertFalse(r["pass"])

    def test_sample(self):
        d = pd.concat([pk(3), pk(2, live=True), pk(2, live=None), pk(2, usd=0)], ignore_index=True)
        p = h42.prepare(d); self.assertEqual(len(p), 5)                 # quoting and unknown are left out
        self.assertEqual(sorted(p.w > 0), [False] * 2 + [True] * 3)      # an unreadable book has weight 0
        self.assertAlmostEqual(h42.evaluate(p, 0.94)["share_50usd"], 0.6)


class SecondLook(unittest.TestCase):
    """The price about 2 minutes after the pick is the main result (the user, 2026-12-24)."""

    def test_the_later_price_replaces_the_signal_price(self):
        d = pd.DataFrame([dict(venue="polyus", market=m, team="A", ts=T0, cost=.42, price=.40, usd_0c=5., usd_1c=90., usd_2c=95., ladder=[[.40, 9]]) for m in "abc"])
        ok = dict(venue="polyus", market="a", team="A", ts=T0.isoformat(timespec="seconds"), status="ok", price_2m=.45, cost_2m=.47, usd_0c_2m=1., usd_1c_2m=20., usd_2c_2m=30., ladder_2m=[[.45, 44]], delay_s=121)
        x = R.with_fills(d, [ok, {**ok, "market": "b", "status": "no offer", "price_2m": None, "cost_2m": None}])
        self.assertEqual(x["fill"].tolist(), ["ok", "no offer", "not read"])
        m = R.at_fill(x)
        self.assertEqual((len(m), m["cost"].iloc[0], m["price"].iloc[0], m["usd_1c"].iloc[0], m["ladder"].iloc[0]), (1, .47, .45, 20., [[.45, 44]]))
        self.assertEqual(m["cost_signal"].iloc[0], .42)
        self.assertEqual(len(d.columns), 10)  # the signal rows are left as they were


class Files(unittest.TestCase):
    def test_compress_keeps_every_byte(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "2027-01-05.jsonl"; raw = b'{"a": 1}\n' * 5000; p.write_bytes(raw); R.compress(p)
            self.assertFalse(p.exists()); self.assertEqual(gzip.open(Path(t) / "2027-01-05.jsonl.gz").read(), raw)

    def test_condense_both_venues(self):
        k = R.condense(dict(ts="t", venue="kalshi", series="KXLOLGAME", market="m", yes_bid=.4, yes_ask=.44, depth={"yes_bids": [[.4, 10]], "no_bids": [[.56, 10], [.55, 10], [.54, 10]]}))
        self.assertEqual((k["yes_1c"], k["yes_2c"], k["no_1c"]), (8.9, 13.5, 6.0))
        u = R.condense(dict(ts="t", venue="polymarket_us", market_type="moneyline", market="m", best_bid=.4, best_ask=.44, depth={"error": "x"}))
        self.assertIsNone(u["yes_1c"]); self.assertEqual(u["venue"], "polyus")
        self.assertIsNone(R.condense(dict(venue="polymarket_us", market_type="futures")))


class Paired(unittest.TestCase):
    def test_better_model_is_named_and_picks_are_split(self):
        rng = np.random.default_rng(0)
        n = 200
        d = pd.DataFrame(dict(venue="kalshi", market=[f"m{i}" for i in range(n)], event=[f"e{i}" for i in range(n)], team="A", major=False, opener=False,
                              start=pd.date_range("2027-03-01", periods=n, freq="6h", tz="UTC"), p_model=.7, p_blend=.7, won=(rng.random(n) < .7).astype(float),
                              cost=.5, close_mid=.55, close_bid=.54, usd_1c=60.))
        r = d.assign(p_model=.3, p_blend=.7)
        out = "\n".join(R.paired(d, r, d.head(3), d.iloc[1:5]))
        row = next(x for x in out.splitlines() if x.startswith("| kalshi | minor"))
        self.assertIn("| 200 |", row)
        self.assertRegex(row, r"\| \+0\.\d+ \[\+")           # the primary is better, interval above 0
        self.assertIn("+0.0000 [+0.0000, +0.0000]", row)        # equal blends
        self.assertIn("| kalshi, primary: only this model picked it | 1 (", out)
        self.assertIn("| kalshi, reference: only this model picked it | 2 (", out)


if __name__ == "__main__":
    unittest.main()
