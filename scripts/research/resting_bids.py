"""H38: edge-protected resting bid on Kalshi on top of the taker entry. Bid = floor(blend fair
- 6c) placed at signal + 2 min, kept to T - 30 min; filled only if a later minute traded with
last price strictly below the bid (volume > 0). No maker fee assumed. Research only."""
import sys
import numpy as np, pandas as pd
from lolbot.backtest import _roi, _roi_ci

tag = sys.argv[1] if len(sys.argv) > 1 else "cons3"
d = pd.read_parquet(f"data/processed/entry_check_{tag}.parquet")
d = d[(d.rule == "timing") & (d.venue == "kalshi")].copy()
kc = pd.read_parquet("data/markets/kalshi_game_minute.parquet")
kc = kc[kc.ticker.isin(set(d.market)) & (kc.volume > 0)].sort_values("ts")
kg = dict(tuple(kc.groupby("ticker")))
rows = []
for r in d.itertuples(index=False):
    b = np.floor((r.p - 0.06) * 100 + 1e-9) / 100
    P = kg.get(r.market)
    t0, t1 = r.t + pd.Timedelta(minutes=2), r["T"] if False else r.T - pd.Timedelta(minutes=30)
    fill = None
    if P is not None and b > 0.01:
        w = P[(P.ts > t0) & (P.ts <= t1) & (P["last"] < b - 1e-9)]
        if len(w):
            fill = w.ts.iloc[0]
    rows.append({"series_id": r.series_id, "bid": b, "filled": fill is not None, "fill_ts": fill, "won": r.won,
                 "taker_cost": r.cost, "close_mid": r.close_mid, "p": r.p})
x = pd.DataFrame(rows)
f = x[x.filled].assign(cost=lambda y: y.bid)
print(f"[{tag}] Kalshi taker bets {len(x)}; resting bids filled {len(f)} ({len(f) / len(x):.0%})")
if len(f):
    lo, hi = _roi_ci(f)
    print(f"  filled resting bids: ROI {_roi(f):+.1%} [{lo:+.1%}, {hi:+.1%}], units {(f.won - f.cost).sum():+.2f}, "
          f"won {f.won.mean():.3f} vs blend p {f.p.mean():.3f} at fill price {f.cost.mean():.3f}; CLV vs close mid {100 * (f.close_mid - f.cost).mean():+.1f}c")
    nf = x[~x.filled]
    print(f"  adverse selection: taker bets whose resting bid filled won {x[x.filled].won.mean():.3f}, unfilled {nf.won.mean():.3f}")
