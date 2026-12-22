"""Part G, H29: Polymarket US bets when Kalshi has no usable price, out of window
(Apr 16 - Jun 30 2026), 6 h, minor leagues, edge >= 6c, API fee. Blend = the Kalshi blend
fitted on Jan-Mar 2026 Kalshi rows, applied to the Polymarket US mid. Research only.
"""
import numpy as np, pandas as pd
from lolbot.backtest import build_rows, load_model, _fit_blend, _blend, _roi, _roi_ci
from lolbot.evaluate import MAJOR_LEAGUES

TH = 0.0695
rows = build_rows(load_model("trprroster"), "2026-01-01", 6, 6, TH)
k = rows[rows.venue == "kalshi"]
lr = _fit_blend(k[k.start < pd.Timestamp("2026-04-01", tz="UTC")])
print("Kalshi Jan-Mar blend (market, model):", np.round(lr.coef_[0], 3))
u = rows[(rows.venue == "polyus") & (rows.start >= pd.Timestamp("2026-04-16", tz="UTC"))
         & (rows.start < pd.Timestamp("2026-07-01", tz="UTC")) & ~rows.league.isin(MAJOR_LEAGUES)].copy()
u["p"] = _blend(lr, u)

# Kalshi usable quote at the cutoff: 1-minute candle <= 10 min old with spread <= 15c.
mt = pd.read_parquet("data/markets/matched.parquet")
km = mt[(mt.venue == "kalshi") & mt.series_id.notna() & ~mt.ambiguous.fillna(True).astype(bool)][["series_id", "market"]]
kc = pd.read_parquet("data/markets/kalshi_game_minute.parquet").rename(columns={"ticker": "market"})
kc = kc[(kc.ask - kc.bid <= 0.15) & (kc.ask > 0) & (kc.bid < 1)].sort_values("ts")
q = u[["series_id", "cutoff"]].drop_duplicates().merge(km, on="series_id", how="left")
listed = set(q.dropna(subset=["market"]).series_id)
q = q.dropna(subset=["market"]).sort_values("cutoff")
q = pd.merge_asof(q, kc[["market", "ts"]].rename(columns={"ts": "kts"}), left_on="cutoff", right_on="kts", by="market")
fresh = set(q[(q.cutoff - q.kts) <= pd.Timedelta(minutes=10)].series_id)
u["kalshi_state"] = np.where(u.series_id.isin(fresh), "quoting", np.where(u.series_id.isin(listed), "listed, no usable quote", "not listed"))

c = pd.concat([u.assign(edge=u.p - u.buy_cost, cost=u.buy_cost, w=u.won),
               u.assign(edge=(1 - u.p) - u.buy_cost_no, cost=u.buy_cost_no, w=1 - u.won)])
c = c[(c.cost > 0.02) & (c.cost < 0.98) & (c.edge >= 0.06)].sort_values("edge", ascending=False).drop_duplicates("series_id")
c["won"] = c.w


def show(name, x):
    lo, hi = _roi_ci(x)
    print(f"  {name:36s} {len(x):4d} bets  ROI {_roi(x):+6.1%} [{lo:+.1%}, {hi:+.1%}]  units {(x.won - x.cost).sum():+6.2f}")


print(f"Polymarket US minor-league series Apr 16 - Jun 30 at 6 h: {u.series_id.nunique()} "
      f"({u.drop_duplicates('series_id').kalshi_state.value_counts().to_dict()})")
show("all bets", c)
show("Kalshi absent (registered group)", c[c.kalshi_state != "quoting"])
show("  Kalshi not listed", c[c.kalshi_state == "not listed"])
show("  Kalshi listed, no usable quote", c[c.kalshi_state == "listed, no usable quote"])
show("Kalshi quoting", c[c.kalshi_state == "quoting"])
