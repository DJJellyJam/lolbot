"""H36: cheapest route to the same outcome. Kalshi: YES on our team's market vs NO on the
opponent's market (NO ask = 1 - opponent YES bid), both at entry (signal + 2 min, + slip),
with Kalshi's fee on the price paid. Research only."""
import sys
import numpy as np, pandas as pd
from lolbot.backtest import kalshi_fee, _roi, _roi_ci

tag, slip = (sys.argv[1] if len(sys.argv) > 1 else "cons3"), 0.01
d = pd.read_parquet(f"data/processed/entry_check_{tag}.parquet")
d = d[(d.rule == "timing") & (d.venue == "kalshi")].copy()
mt = pd.read_parquet("data/markets/matched.parquet")
mt = mt[mt.venue == "kalshi"].drop_duplicates("market")
ev = mt.set_index("market").event
opp = {m: [x for x in g.market if x != m] for _, g in mt.groupby("event") for m in g.market}
kc = pd.read_parquet("data/markets/kalshi_game_minute.parquet").rename(columns={"ticker": "market"})
ok = (kc.ask - kc.bid <= 0.15) & (kc.ask > 0) & (kc.bid < 1)
kc.loc[~ok, ["bid", "ask"]] = np.nan
kc = kc[kc.market.isin(set(d.market) | {o for m in d.market for o in opp.get(m, [])})].sort_values("ts")
kg = dict(tuple(kc.groupby("market")))


def at(m, t):
    P = kg.get(m)
    if P is None:
        return np.nan, np.nan
    x = P[P.ts <= t]
    if x.empty or (t - x.ts.iloc[-1]) > pd.Timedelta(minutes=10):
        return np.nan, np.nan
    return x.bid.iloc[-1], x.ask.iloc[-1]


rows = []
for r in d.itertuples(index=False):
    te = r.t + pd.Timedelta(minutes=2)
    _, ya = at(r.market, te)
    os_ = opp.get(r.market, [])
    ob = at(os_[0], te)[0] if os_ else np.nan
    yes_cost = ya + slip + kalshi_fee(np.array([ya + slip]))[0] if pd.notna(ya) else np.nan
    no_px = 1 - ob + slip if pd.notna(ob) else np.nan
    no_cost = no_px + kalshi_fee(np.array([no_px]))[0] if pd.notna(no_px) else np.nan
    rows.append({"series_id": r.series_id, "won": r.won, "cost": r.cost, "yes_cost": yes_cost, "no_cost": no_cost})
x = pd.DataFrame(rows)
x["best"] = x[["yes_cost", "no_cost"]].min(axis=1)
both = x.dropna(subset=["yes_cost", "no_cost"])
print(f"[{tag}] Kalshi bets {len(x)}; both routes quoted {len(both)}; NO cheaper {int((both.no_cost < both.yes_cost - 1e-9).sum())}, "
      f"equal {int((abs(both.no_cost - both.yes_cost) < 1e-9).sum())}, YES cheaper {int((both.yes_cost < both.no_cost - 1e-9).sum())}")
print(f"  mean YES cost {both.yes_cost.mean():.4f}, NO cost {both.no_cost.mean():.4f}, cheapest {both.best.mean():.4f}; "
      f"saving vs YES {100 * (both.yes_cost - both.best).mean():.2f}c per bet (max {100 * (both.yes_cost - both.best).max():.0f}c)")
for name, c in (("YES route (as backtested)", "yes_cost"), ("cheapest route", "best")):
    y = both.assign(cost=both[c]); lo, hi = _roi_ci(y)
    print(f"  {name:26s} ROI {_roi(y):+.1%} [{lo:+.1%}, {hi:+.1%}] units {(y.won - y.cost).sum():+.2f}")
