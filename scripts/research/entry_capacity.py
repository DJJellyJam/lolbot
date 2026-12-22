"""Part H item 4: H27 in dollars with stakes capped by Kalshi volume traded after entry.
Stake = min(target, share x dollar volume from entry to start). Research only."""
import sys
import numpy as np, pandas as pd
from lolbot.backtest import _roi

tag = sys.argv[1] if len(sys.argv) > 1 else "live_lat2slip1"
d = pd.read_parquet(f"data/processed/entry_check_{tag}.parquet")
if "rule" in d.columns:
    d = d[d.rule == "timing"]
kc = pd.read_parquet("data/markets/kalshi_game_minute.parquet").rename(columns={"ticker": "market"})
kc["dv"] = kc.volume.fillna(0) * ((kc.bid + kc.ask) / 2)
k = d[d.venue == "kalshi"].copy()
g = dict(tuple(kc.groupby("market")))
k["dollar_vol"] = [g[m][(g[m].ts > t) & (g[m].ts < T)].dv.sum() if m in g else 0.0 for m, t, T in zip(k.market, k.t, k["T"])]
print(f"[{tag}] Kalshi bets {len(k)}; dollar volume entry->start: median ${k.dollar_vol.median():,.0f}, "
      f"p25 ${k.dollar_vol.quantile(.25):,.0f}, p10 ${k.dollar_vol.quantile(.1):,.0f}")
months = k.month.nunique()
for target in (25, 100, 500):
    for share in (0.10, 0.25):
        stake = np.minimum(target, share * k.dollar_vol)
        pnl = stake / k.cost * (k.won - k.cost)
        print(f"  target ${target:>3} per bet, cap {share:.0%} of volume: staked ${stake.sum():8,.0f}, profit ${pnl.sum():8,.0f} "
              f"(ROI {pnl.sum() / stake.sum():+.1%}), {months} months -> ${pnl.sum() / months:,.0f}/month; "
              f"bets at full target {(stake >= target).mean():.0%}")
u = d[d.venue == "polyus"]
print(f"Polymarket US: {len(u)} bets, ROI {_roi(u):+.1%}; no volume in the history, so no cap: "
      f"at a flat $25 that is ${(25 / u.cost * (u.won - u.cost)).sum():,.0f} over {u.month.nunique()} months (upper bound).")
