"""Part H item 5: is the season-opener guard still needed under entry timing (H27)?
Opener = a series in a league's first 28 days of the calendar year (the live guard).
A. Model log loss in openers vs the rest of Jan-Jun, 2024-2026 (model only; no prices before 2026).
B. 2026 openers with Kalshi hourly candles: market vs model log loss, and H27-style entry
   (hourly checks from T-24h to T-30min, first edge >= 6c) with the Kalshi blend fitted on
   Apr-Nov 2026 6 h rows (later months, so no opener outcome is used). Research only."""
import numpy as np, pandas as pd
from lolbot.backtest import build_rows, load_model, kalshi_fee, _fit_blend, _roi, _roi_ci, _logit, _last_game_before_series
from lolbot.evaluate import MAJOR_LEAGUES

ll = lambda p, y: -(y * np.log(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - y) * np.log(np.clip(1 - p, 1e-4, 1 - 1e-4)))
sp = load_model("trprroster").dropna(subset=["p_series_a", "a_win"])
sp["year"] = sp.start.dt.year
first = sp.groupby(["league", "year"]).start.transform("min")
sp["opener"] = (sp.start - first) < pd.Timedelta(days=28)
sp["minor"] = ~sp.league.isin(MAJOR_LEAGUES)
sp["ll"] = ll(sp.p_series_a, sp.a_win)
print("A. model series log loss, openers vs the rest of January-June")
h1 = sp[sp.start.dt.month <= 6]
t = h1[h1.year.isin([2024, 2025, 2026])].groupby(["year", "minor", "opener"]).ll.agg(["size", "mean"]).unstack("opener")
print(t.round(4).to_string())

rows = build_rows(load_model("trprroster"), "2026-01-01", 6, 6, 0.0695)
k = rows[rows.venue == "kalshi"].copy()
lr = _fit_blend(k[(k.start >= pd.Timestamp("2026-04-01", tz="UTC"))])
c0, c1 = lr.coef_[0]
op = sp[sp.opener & (sp.year == 2026)].series_id
k = k[k.series_id.isin(set(op))]
print(f"\nB. 2026 openers with a Kalshi 6 h price: {k.series_id.nunique()} series "
      f"({k.drop_duplicates('series_id').league.isin(MAJOR_LEAGUES).mean():.0%} major); blend (Apr-Nov fit) {c0:.3f}, {c1:.3f}")
one = k.sort_values("x_is_a", ascending=False).drop_duplicates("series_id")
for name, x in (("all", one), ("minor", one[~one.league.isin(MAJOR_LEAGUES)])):
    print(f"  {name:5s} n {len(x):3d}: market {ll(x.p_mkt, x.won).mean():.4f}, model {ll(x.p_model, x.won).mean():.4f}")
c = pd.read_parquet("data/markets/kalshi_candles.parquet").rename(columns={"ticker": "market"})
c = c[c.bid.notna() & c.ask.notna() & (c.ask - c.bid <= 0.15) & (c.ask > 0) & (c.bid < 1)].sort_values("ts")
cg = dict(tuple(c[c.market.isin(set(k.market))].groupby("market")))
last = _last_game_before_series()
sig = lambda z: 1 / (1 + np.exp(-z))
out = []
for sid, g in k.groupby("series_id"):
    T = g.start.iloc[0]
    times = pd.date_range((T - pd.Timedelta(hours=24)).ceil("h"), T - pd.Timedelta(minutes=30), freq="h")
    lg = last.get(sid)
    if pd.notna(lg):
        times = times[times > lg]
    best = None
    for x in g.itertuples(index=False):
        if x.market not in cg or not len(times):
            continue
        q = pd.merge_asof(pd.DataFrame({"t": times}), cg[x.market][["ts", "bid", "ask"]], left_on="t", right_on="ts")
        q.loc[(q.t - q.ts) > pd.Timedelta(minutes=60), ["bid", "ask"]] = np.nan
        p = sig(c0 * _logit((q.bid + q.ask) / 2) + c1 * _logit(x.p_model))
        cost = q.ask + kalshi_fee(q.ask.fillna(0.5).to_numpy())
        ok = ((p - cost) >= 0.06) & (cost > 0.02) & (cost < 0.98)
        if ok.any():
            i = int(np.argmax(ok.to_numpy()))
            if best is None or times[i] < best[0]:
                best = (times[i], float(cost.iloc[i]), x.won, x.league)
    if best:
        out.append({"series_id": sid, "cost": best[1], "won": best[2], "league": best[3]})
b = pd.DataFrame(out)
for name, x in (("all leagues", b), ("minor leagues (the strategy)", b[~b.league.isin(MAJOR_LEAGUES)] if len(b) else b)):
    lo, hi = _roi_ci(x) if len(x) else (np.nan, np.nan)
    print(f"  entry timing on 2026 openers, {name:28s} {len(x):3d} bets ROI {_roi(x) if len(x) else np.nan:+.1%} [{lo:+.1%}, {hi:+.1%}]"
          f" units {(x.won - x.cost).sum() if len(x) else 0:+.2f}")
