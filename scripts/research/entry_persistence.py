"""Diagnostic (not registered) for H27: how long the entry price lasted and where the
price went after entry. Reads data/processed/entry_timing.parquet."""
import numpy as np, pandas as pd
from lolbot.backtest import _roi, _roi_ci

d = pd.read_parquet("data/processed/entry_timing.parquet")
kc = pd.read_parquet("data/markets/kalshi_game_minute.parquet").rename(columns={"ticker": "market"})
up = pd.read_parquet("data/markets/polyus_prices.parquet")
kg, ug = dict(tuple(kc.sort_values("ts").groupby("market"))), dict(tuple(up.sort_values("ts").groupby("market")))

def show(name, x):
    y = pd.DataFrame({"won": x.won24, "cost": x.cost24})
    lo, hi = _roi_ci(y)
    print(f"  {name:46s} {len(y):4d} bets  ROI {_roi(y):+6.1%} [{lo:+.1%}, {hi:+.1%}]  units {(y.won - y.cost).sum():+6.2f}")

for venue in ("kalshi", "polyus"):
    b = d[(d.venue == venue) & d.b24.fillna(False).astype(bool)].copy()
    lasted, d10, d60, dclose = [], [], [], []
    for r in b.itertuples(index=False):
        g = (kg if venue == "kalshi" else ug)[r.mk24]
        if venue == "kalshi":
            g = g.assign(c=g.ask)                    # our side is this ticker's YES
        else:  # our side: YES if its ask + fee matches cost24 best, else NO
            g = g.assign(c=np.where(abs(g.yes_ask - r.cost24) <= abs(g.no_ask - r.cost24), g.yes_ask, g.no_ask))
        side_yes = venue == "kalshi" or abs(g[g.ts <= r.t24].yes_ask.iloc[-1] - r.cost24) <= abs(g[g.ts <= r.t24].no_ask.iloc[-1] - r.cost24)
        ask = g.ask if venue == "kalshi" else (g.yes_ask if side_yes else g.no_ask)
        s = pd.Series(ask.values, index=g.ts)
        a0 = s[:r.t24].iloc[-1]
        after = s[r.t24:]
        worse = after[after > a0 + 0.02]               # first time our ask rose > 2c above entry ask
        lasted.append(((worse.index[0] - r.t24).total_seconds() / 60) if len(worse) else np.inf)
        at = lambda m: s[:r.t24 + pd.Timedelta(minutes=m)].iloc[-1]
        d10.append(at(10) - a0); d60.append(at(60) - a0)
        dclose.append(s[:r.T - pd.Timedelta(minutes=30)].iloc[-1] - a0)
    b["lasted_min"], b["d10"], b["d60"], b["dclose"] = lasted, d10, d60, dclose
    print(f"\n{venue}: entry ask vs later ask on our side (positive = price rose toward us winning)")
    print(f"  ask change after entry: +10 min median {np.median(d10):+.3f}, +60 min {np.median(d60):+.3f}, at T-30min {np.median(dclose):+.3f} (mean {np.mean(dclose):+.3f})")
    for lo, hi in ((0, 2), (2, 10), (10, 60), (60, np.inf)):
        show(f"entry ask held within 2c for {lo}-{hi} min", b[(b.lasted_min >= lo) & (b.lasted_min < hi)])
    show("held >= 10 min (fillable by a 10-min logger)", b[b.lasted_min >= 10])
