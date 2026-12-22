"""Diagnostic (not registered): market vs model log loss at fixed times before the start,
minor and major leagues, Jul-Oct 2026, same series at every time (1-minute quotes)."""
import numpy as np, pandas as pd
from lolbot.backtest import build_rows, load_model, _last_game_before_series
from lolbot.evaluate import MAJOR_LEAGUES

rows = build_rows(load_model("trprroster"), "2026-01-01", 6, 6, 0.0695)
rows = rows[rows.venue.isin(["kalshi", "polyus"]) & (rows.start >= pd.Timestamp("2026-07-01", tz="UTC"))
            & (rows.start < pd.Timestamp("2026-11-01", tz="UTC"))]
rows = rows.sort_values("x_is_a", ascending=False).drop_duplicates(["series_id", "venue"])
last = _last_game_before_series()
kc = pd.read_parquet("data/markets/kalshi_game_minute.parquet").rename(columns={"ticker": "market"})
kc = kc[(kc.ask - kc.bid <= 0.15)].sort_values("ts"); kc["mid"] = (kc.bid + kc.ask) / 2
up = pd.read_parquet("data/markets/polyus_prices.parquet")
up = up[(up.yes_ask + up.no_ask - 1 <= 0.15) & (up.yes_ask > 0) & (up.no_ask > 0)].sort_values("ts")
up["mid"] = (up.yes_ask + 1 - up.no_ask) / 2
H = [24, 18, 12, 8, 6, 3, 1, 0.25]
out = []
for venue, P in (("kalshi", kc), ("polyus", up)):
    r = rows[rows.venue == venue]
    q = pd.concat([r.assign(h=h, t=r.start - pd.Timedelta(hours=h)) for h in H])
    q = q[~(q.series_id.map(last) >= q.t)]
    q = pd.merge_asof(q.drop(columns=["ts", "mid"], errors="ignore").sort_values("t"), P[["market", "ts", "mid"]].rename(columns={"ts": "qts"}), left_on="t", right_on="qts", by="market")
    q = q[(q.t - q.qts) <= pd.Timedelta(minutes=10)]
    out.append(q.assign(venue=venue))
q = pd.concat(out)
ok = q.groupby(["venue", "series_id"]).h.nunique() == len(H)
q = q.set_index(["venue", "series_id"]).loc[ok[ok].index].reset_index()
q["minor"] = ~q.league.isin(MAJOR_LEAGUES)
ll = lambda p, y: -(y * np.log(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - y) * np.log(np.clip(1 - p, 1e-4, 1 - 1e-4)))
q["ll_mkt"], q["ll_mod"] = ll(q.mid, q.won), ll(q.p_model, q.won)
pd.set_option("display.width", 200)
t = q.groupby(["venue", "minor", "h"]).agg(n=("series_id", "size"), market=("ll_mkt", "mean"), model=("ll_mod", "mean"))
t["model_minus_market"] = t.model - t.market
print(t.round(4).sort_index(level=["venue", "minor", "h"], ascending=[True, True, False]).to_string())
