"""Part L (review item B1): Polymarket US bets split by whether Kalshi had a usable quote at entry.

Usable = both sides quoted, spread <= 15c, at most 10 minutes old, on either of the series' Kalshi
markets (either contract prices the match). Quotes are read at the signal time and at the fill
(+2 min). Research only; about 60 looks at 2026 including the outside review.

    python scripts/research/early_listing.py [--files h35 major2]
"""
import argparse
import numpy as np, pandas as pd
from lolbot.backtest import _roi, _roi_ci, kalshi_fee

ap = argparse.ArgumentParser(); ap.add_argument("--files", nargs="*", default=["h35", "major2"])
a = ap.parse_args()
mt = pd.read_parquet("data/markets/matched.parquet")
mt = mt[(mt.venue == "kalshi") & mt.series_id.notna() & mt.market.str.startswith("KXLOLGAME")]
tick = mt.groupby("series_id").market.agg(lambda s: sorted(set(s))).to_dict()
raw = pd.read_parquet("data/markets/kalshi_game_minute.parquet").sort_values("ts")
G = {k: g.reset_index(drop=True) for k, g in raw[raw.ticker.isin({t for v in tick.values() for t in v})].groupby("ticker")}
up = pd.read_parquet("data/markets/polyus_prices.parquet").sort_values("ts")
F0 = up[(up.yes_ask < 1) & (up.no_ask < 1) & (up.yes_ask + up.no_ask - 1 <= 0.15)].groupby("market").ts.min()


def live(sid, t):
    """(any usable Kalshi quote at t, ticker listed with any data by t)"""
    use = seen = False
    for k in tick.get(sid, []):
        g = G.get(k)
        if g is None:
            continue
        i = g.ts.searchsorted(t, side="right") - 1
        if i < 0:
            continue
        seen = True
        r = g.iloc[i]
        use |= bool((t - r.ts) <= pd.Timedelta(minutes=10) and r.bid > 0 and 0 < r.ask < 1 and r.ask - r.bid <= 0.15)
    return use, seen


def show(n, x):
    if not len(x):
        print(f"  {n:34s}    0 bets"); return
    lo, hi = _roi_ci(x)
    print(f"  {n:34s} {len(x):4d} bets  ROI {_roi(x):+6.1%} [{lo:+.1%}, {hi:+.1%}]  cost {x.cost.mean()*100:.1f}c  won {x.won.mean():.1%}"
          f"  close {x.close_mid.mean()*100:.1f}c  CLV {(x.close_mid-x.cost).mean()*100:+.1f}c  units {(x.won-x.cost).sum():+.2f}")


for f in a.files:
    d = pd.read_parquet(f"data/processed/entry_check_{f}.parquet")
    d = d[(d.rule == "timing") & (d.venue == "polyus")].copy()
    q = [live(s, t) for s, t in zip(d.series_id, d.t)]
    d["kalshi_live"], d["kalshi_seen"] = [x[0] for x in q], [x[1] for x in q]
    d["listed_kalshi"] = d.series_id.isin(tick)
    d["age_h"] = (d.t - d.market.map(F0)).dt.total_seconds() / 3600
    print(f"\n[{f}] Polymarket US entries")
    show("all", d); show("no usable Kalshi quote", d[~d.kalshi_live]); show("Kalshi quoting", d[d.kalshi_live])
    e = d[~d.kalshi_live]
    show("  early: Kalshi never listed", e[~e.listed_kalshi]); show("  early: listed, no quote yet", e[e.listed_kalshi & ~e.kalshi_seen])
    show("  early: quoted but unusable", e[e.kalshi_seen])
    show("  early: first 6 h of quotes", e[e.age_h <= 6]); show("  early: later", e[e.age_h > 6])
    d.to_parquet(f"data/processed/early_listing_{f}.parquet", index=False)
