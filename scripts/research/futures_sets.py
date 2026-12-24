"""M2, H43 on Kalshi and Polymarket US: cost of buying or selling the complete set of winner contracts, real quotes, fees included."""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from lolbot.market_history import KALSHI, get
from lolbot.polyus import BASE, taker_fee
from lolbot.backtest import kalshi_fee
def book(name, q, fee, nm):
    """q: market, ts, bid, ask. Hourly grid, quotes at most 3 h old; a missing ask costs $1, a missing bid brings nothing."""
    g = pd.date_range(q.ts.min().ceil("h"), q.ts.max(), freq="h"); A, B = [], []
    for m, d in q.sort_values("ts").groupby("market"):
        x = d.drop_duplicates("ts", keep="last").set_index("ts").reindex(g, method="ffill", tolerance=pd.Timedelta(hours=3)); a, b = x.ask.where(x.ask.between(.001, .999)), x.bid.where(x.bid.between(.001, .999))
        A.append((a + fee(a)).fillna(1.0)); B.append((b - fee(1 - b)).fillna(0.0).clip(lower=0))
    buy, sell = sum(A), sum(B); dead = pd.concat(B, axis=1).max(axis=1) > .97; buy, sell = buy[~dead], sell[~dead]
    run = lambda c: int(c.astype(int).groupby((~c).cumsum()).sum().max()) if len(c) else 0
    print(f"{name}: {nm} contracts, {len(buy)} hours | buy all, after fees: median {buy.median():.3f}, lowest {buy.min():.3f}, below $1 {(buy < 1).mean():.1%} (longest {run(buy < 1)} h) | sell all: median {sell.median():.3f}, highest {sell.max():.3f}, above $1 {(sell > 1).mean():.1%} (longest {run(sell > 1)} h, first {sell.index[sell > 1].min() if (sell > 1).any() else '-'})")
f = lambda v: pd.to_numeric(v, errors="coerce")
for ev in ("KXLOL-WORLDS26", "KXLOL-MSI26", "KXLOL-DCGI26") if len(sys.argv) < 2 else ():
    hist, d = False, get(f"{KALSHI}/markets", {"event_ticker": ev, "limit": 200}).get("markets", [])
    if not d: hist, d = True, get(f"{KALSHI}/historical/markets", {"event_ticker": ev, "limit": 200}).get("markets", [])
    rows = []
    for m in d:
        a, b = int(pd.Timestamp(m["open_time"]).timestamp()), int(pd.Timestamp(m["close_time"]).timestamp()); base = f"{KALSHI}/historical/markets/{m['ticker']}" if hist else f"{KALSHI}/series/KXLOL/markets/{m['ticker']}"
        for s in range(a, b, 3600 * 4000):
            for c in (get(f"{base}/candlesticks", {"start_ts": s, "end_ts": min(b, s + 3600 * 4000), "period_interval": 60}) or {}).get("candlesticks", []):
                y, z = c.get("yes_bid") or {}, c.get("yes_ask") or {}; rows.append((m["ticker"], c["end_period_ts"], y.get("close_dollars", y.get("close")), z.get("close_dollars", z.get("close"))))
    if not rows: print(ev, "no candles,", len(d), "markets"); continue
    q = pd.DataFrame(rows, columns=["market", "ts", "bid", "ask"]); q["ts"] = pd.to_datetime(q.ts, unit="s", utc=True); q["bid"], q["ask"] = f(q.bid), f(q.ask)
    book("Kalshi " + ev[6:], q, lambda p: .07 * p * (1 - p), len(d))
E = json.load(open("data/markets/cache/polyus/events.json", encoding="utf-8"))
def day(a):
    s, t = a
    d = get(f"{BASE}/v1/price-history", {"symbol": s, "fidelity": 60, "timestamp.startTimestamp": t, "timestamp.endTimestamp": t + 86400}) or {}
    v = next((x for x in d.values() if isinstance(x, list)), []); return [(s, json.dumps(x)) for x in v]
for e in E:
    if e["title"] not in ("League of Legends EWC Winner", "2026 League of Legends World Championship Winner"): continue
    a, b = int(pd.Timestamp(e["createdAt"]).timestamp()), int(pd.Timestamp(e["endDate"]).timestamp())
    with ThreadPoolExecutor(3) as ex: r = [x for y in ex.map(day, [(m["slug"], t) for m in e["markets"] for t in range(a, b, 86400)]) for x in y]
    if not r: print(e["title"], "no history"); continue
    x = pd.DataFrame([json.loads(z) for _, z in r]); k = next(c for c in x.columns if "time" in c.lower() or c == "t"); ts = pd.to_datetime(x[k], unit="s", utc=True) if pd.api.types.is_numeric_dtype(x[k]) else pd.to_datetime(x[k], utc=True, format="mixed")
    val = lambda c: f(x[c].map(lambda v: v.get("value") if isinstance(v, dict) else v))
    q = pd.DataFrame(dict(market=[s for s, _ in r], ts=ts, ask=val("longPrice"), bid=1 - val("shortPrice")))
    q.loc[(q.bid - .5).abs() < 1e-9, "bid"] = np.nan; q.loc[(q.ask - .5).abs() < 1e-9, "ask"] = np.nan  # exactly 0.50 is shown when nobody quotes
    book("Polymarket US " + e["title"], q, lambda p: .11 * p * (1 - p), len(e["markets"]))
