"""Replay test of lolbot.season_report: three weeks of August 2026 written in the format of the 2027 logs
(price log every 10 minutes, picks, considered, settled), run through the report and compared with values
computed separately. Order-book sizes are made up. Everything goes to a temporary folder. No new look at
2026: the picks and their results are the known H35 bets.

    python scripts/replay_report.py [--keep]
"""
import json, shutil, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent / "research"))
from partj_common import live_preds
from lolbot import season_report as R
from lolbot.backtest import build_rows, kalshi_fee
from lolbot.evaluate import MAJOR_LEAGUES
from lolbot.polyus import taker_fee

A, B = pd.Timestamp("2026-08-01", tz="UTC"), pd.Timestamp("2026-08-22", tz="UTC")
rng = np.random.default_rng(1); bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {name} {info}")


m = live_preds(); rows = build_rows(m, "2026-08-01", 6, 6, 0.11)
rows = rows[rows.venue.isin(["kalshi", "polyus"]) & (rows.start >= A + pd.Timedelta(days=2)) & (rows.start < B)]
pk = pd.read_parquet("data/processed/entry_check_h35.parquet"); pk = pk[(pk.rule == "timing") & (pk["T"] >= A + pd.Timedelta(days=2)) & (pk["T"] < B)]
early = pd.read_parquet("data/processed/early_listing_h35.parquet").set_index("series_id").kalshi_live
teams = pd.read_parquet("data/processed/series.parquet").set_index("series_id")[["team_a", "team_b"]]
info = pd.concat([rows[["market", "series_id", "venue", "x_is_a", "event"]], ]).drop_duplicates("market").set_index("market")
T = pd.concat([rows.set_index("market").start, pk.set_index("market")["T"]]); T = T[~T.index.duplicated()]
kc = pd.read_parquet("data/markets/kalshi_game_minute.parquet").rename(columns={"ticker": "market"})
up = pd.read_parquet("data/markets/polyus_prices.parquet"); up = up.assign(bid=1 - up.no_ask, ask=up.yes_ask)
grid = pd.DataFrame({"ts": pd.date_range(A, B, freq="10min")}); grid["ts"] = grid.ts.astype(kc.ts.dtype)
tmp = Path(tempfile.mkdtemp(prefix="lolbot_report_")); (tmp / "prices").mkdir(); (tmp / "paper").mkdir()
days: dict = {}
size = {}
for ven, src in (("kalshi", kc), ("polymarket_us", up)):
    src = src[src.market.isin(T.index) & (src.ts >= A) & (src.ts < B)][["market", "ts", "bid", "ask"]]
    for k, d in src.groupby("market"):
        s = pd.merge_asof(grid[(grid.ts > T[k] - pd.Timedelta(hours=49)) & (grid.ts < T[k] + pd.Timedelta(minutes=40))], d.sort_values("ts"), on="ts", tolerance=pd.Timedelta(minutes=60))
        z = size[k] = float(np.exp(rng.normal(5, 1)))
        two = None
        for t, b, a in zip(s.ts, s.bid, s.ask):
            ok = b == b and a == a and b > 0 and a < 1
            if not ok:
                continue
            ts = t.strftime("%Y-%m-%dT%H:%M:%SZ"); two = two or ts
            lv = lambda p, sg: [[round(p + sg * i / 100, 4), round(z / (i + 1), 2)] for i in range(3)]
            r = {"ts": ts, "venue": ven, "market": k, "event": info.event.get(k), "start_time": T[k].isoformat(), "open_time": str(d.ts.iloc[0].isoformat()), "first_seen": two, "first_two_sided": two, "volume": 1.0}
            r |= ({"series": "KXLOLGAME", "yes_bid": b, "yes_ask": a, "depth": {"yes_bids": lv(b, -1), "no_bids": lv(1 - a, -1)}} if ven == "kalshi" else
                  {"market_type": "moneyline", "best_bid": b, "best_ask": a, "fee_coefficient": 0.11, "depth": {"bids": lv(b, -1), "asks": lv(a, 1)}})
            days.setdefault(ts[:10], []).append(json.dumps(r))
for d, x in days.items():
    (tmp / "prices" / f"{d}.jsonl").write_text("\n".join(x) + '\n{"ts": "cut off', encoding="utf-8")
W = {"kalshi": (0.710, 0.363), "polyus": (0.736, 0.328)}
sig, lo = (lambda x: 1 / (1 + np.exp(-x))), (lambda p: np.log(np.clip(p, .01, .99) / (1 - np.clip(p, .01, .99))))
cons, cset = [], []
for r in rows.itertuples():
    ta, tb = teams.loc[r.series_id]; a = bool(r.x_is_a); b = float(sig(W[r.venue][0] * lo(r.p_mkt) + W[r.venue][1] * lo(r.p_model)))
    for i in (0, 1) if r.venue == "polyus" else (0,):
        f = (lambda x: x) if i == 0 else (lambda x: 1 - x)
        ask = r.ask if i == 0 else 1 - r.bid
        cost = ask + (float(kalshi_fee(np.array([ask]))[0]) if r.venue == "kalshi" else taker_fee(ask))
        d = dict(kind="all_series", ts=(r.start - pd.Timedelta(hours=6)).isoformat(), venue=r.venue, market=r.market, event=str(r.event), team=f"{r.market}:{i}", start=r.start.isoformat(),
                 team_key=(ta if a else tb) if i == 0 else (tb if a else ta), opp_key=(tb if a else ta) if i == 0 else (ta if a else tb), league=r.league, major=r.league in MAJOR_LEAGUES,
                 p_model=f(r.p_model), market_mid=f(r.p_mkt), p_blend=f(b), cost=cost, yes_cost=cost, edge=f(b) - cost, outcome_index=i, lead_h=6.0, **{g: False for g in ("opener", "reg_bo5", "busy_team", "stale_team", "bo2", "unconfirmed")})
        cons.append(d); cset.append({**d, "won": float(f(r.won))})
P, PS = [], []
for r in pk.itertuples():
    i = int(r.side == "no"); s = size.get(r.market, 0); price = r.cost  # refined below: the price before the fee
    g = np.linspace(.005, .995, 991); c = g + (kalshi_fee(g) if r.venue == "kalshi" else 0.0695 * g * (1 - g)); price = float(g[np.argmin(abs(c - r.cost))])
    lad = [[round(price + k / 100, 4), round(s / (k + 1), 2)] for k in range(3)]
    d = dict(ts=r.t.isoformat(), venue=r.venue, market=r.market, event=r.series_id, team=str(i), start=r.T.isoformat(), cost=r.cost, price=price, route="direct", route_market=r.market, outcome_index=i,
             lead_h=r.h, kalshi_live=True if r.venue == "kalshi" else bool(early[r.series_id]), stake=1.0, opener=False, ladder=lad, **{f"usd_{k}c": round(sum(p * q for p, q in lad[:k + 1]), 2) for k in range(3)})
    P.append(d); PS.append({**d, "won": r.won})
for n, x in (("picks", P), ("settled", PS), ("considered", cons), ("considered_settled", cset)):
    (tmp / "paper" / f"{n}.jsonl").write_text("\n".join(map(json.dumps, x)) + "\n", encoding="utf-8")
R.PAPER, R.PRICES, R.h42.END = tmp / "paper", tmp / "prices", pd.Timestamp("2026-12-01", tz="UTC")
text, o = R.report(B + pd.Timedelta(hours=2), A)
text2, _ = R.report(B + pd.Timedelta(hours=2), A)  # again, now from condensed and gzipped files
print(text)
p = o["P"].merge(pk[["market", "side", "close_mid"]].assign(outcome_index=(pk.side == "no").astype(int)), on=["market", "outcome_index"], suffixes=("", "_known"))
z = p[p.close_mid.notna() & p.close_mid_known.notna()]
check("every pick read back", len(o["P"]) == len(pk), f"{len(pk)} picks")
check("closing prices match the backtest's 1-minute ones", len(z) > .9 * len(p) and (z.close_mid - z.close_mid_known).abs().median() < .006 and abs((z.close_mid - z.close_mid_known).mean()) < .006,
      f"{len(z)} of {len(p)} have both; mean difference {100 * (z.close_mid - z.close_mid_known).mean():+.2f}c")
from sklearn.linear_model import LogisticRegression
for (v, mj, op), s in o["stats"].items():
    x = rows[(rows.venue == v) & (rows.league.isin(MAJOR_LEAGUES) == mj)].sort_values("x_is_a", ascending=False).drop_duplicates("series_id")
    if s["n"] < 20:
        continue
    lr = LogisticRegression(C=1e9, fit_intercept=False, tol=1e-9).fit(np.c_[lo(x.p_mkt), lo(x.p_model)], x.won.astype(int))
    check(f"model weight, {v} {'major' if mj else 'minor'}", s["n"] == len(x) and abs(lr.coef_[0][1] - s["weight_model"][0]) < .02, f"{s['n']} series, {s['weight_model'][0]:.3f} vs {lr.coef_[0][1]:.3f}")
check("price files condensed and compressed, second run identical", text == text2 and len(list((tmp / "prices").glob("*.gz"))) > 15 and (tmp / "prices/compact").exists())
h = json.loads((tmp / "paper/h42_reads.json").read_text()) if (tmp / "paper/h42_reads.json").exists() else {}
d = R.h42.prepare(o["P"]); n = len(d)
check("H42 read only when due", ("interim" in h) == (n >= 40) and ("final" in h) == (n >= 100), f"{n} early picks")
if tmp.exists() and "--keep" not in sys.argv:
    shutil.rmtree(tmp)
print("\nREPLAY", "PASSED" if not bad else f"FAILED ({bad})"); sys.exit(1 if bad else 0)
