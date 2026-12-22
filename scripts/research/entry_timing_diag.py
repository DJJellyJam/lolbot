"""Diagnostics for H27 (not registered): quote freshness and market age at entry, by month
and league. Reads data/processed/entry_timing.parquet."""
import numpy as np, pandas as pd
from lolbot.backtest import _roi, _roi_ci

d = pd.read_parquet("data/processed/entry_timing.parquet")
kc = pd.read_parquet("data/markets/kalshi_game_minute.parquet").rename(columns={"ticker": "market"})
up = pd.read_parquet("data/markets/polyus_prices.parquet")
first = pd.concat([kc.groupby("market").ts.min(), up.groupby("market").ts.min()])

def last_change(df, cols, mk, t):
    x = df[(df.market == mk) & (df.ts <= t)].sort_values("ts")
    if x.empty:
        return pd.NaT
    ch = x[cols].diff().abs().sum(axis=1) > 0
    return x.ts[ch].max() if ch.any() else x.ts.iloc[0]

def show(name, x):
    y = pd.DataFrame({"won": x.won24, "cost": x.cost24})
    lo, hi = _roi_ci(y)
    print(f"  {name:40s} {len(y):4d} bets  ROI {_roi(y):+6.1%} [{lo:+.1%}, {hi:+.1%}]  units {(y.won - y.cost).sum():+6.2f}")

for venue, df, cols in (("kalshi", kc, ["bid", "ask"]), ("polyus", up, ["yes_ask", "no_ask"])):
    b = d[(d.venue == venue) & d.b24.fillna(False).astype(bool)].copy()
    b["age_mkt_h"] = [(t - first.get(m)).total_seconds() / 3600 for t, m in zip(b.t24, b.mk24)]
    b["since_change_h"] = [(t - last_change(df, cols, m, t)).total_seconds() / 3600 for t, m in zip(b.t24, b.mk24)]
    print(f"\n{venue} (first edge from T-24h):")
    show("all", b)
    for lo, hi in ((0, 2), (2, 12), (12, 48), (48, 1e9)):
        show(f"market listed {lo}-{hi if hi < 1e9 else 'inf'} h before entry", b[(b.age_mkt_h >= lo) & (b.age_mkt_h < hi)])
    for lo, hi in ((0, 1), (1, 6), (6, 1e9)):
        show(f"quote last changed {lo}-{hi if hi < 1e9 else 'inf'} h before entry", b[(b.since_change_h >= lo) & (b.since_change_h < hi)])
    for m, g in b.groupby("month"):
        show(f"month {m}", g)
    top = b.groupby("league").size().sort_values(ascending=False).head(8).index
    for lg in top:
        show(f"league {lg}", b[b.league == lg])
    print(f"  edge at entry: median {b.edge24.median():.3f}, p90 {b.edge24.quantile(.9):.3f}; cost median {b.cost24.median():.2f}")
