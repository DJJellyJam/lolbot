"""Part G, H27 entry timing: bet the first time (10-minute checks, T-24h or T-12h to T-30min)
the edge is >= 6c, vs the fixed 6 h rule, per venue, Jul-Oct 2026, minor leagues.
Research only; no orders.

    python scripts/research/entry_timing.py [--theta 0.0695]
"""
import argparse
import numpy as np, pandas as pd
from lolbot.backtest import (build_rows, load_model, kalshi_fee, _fit_blend, _roi, _roi_ci, _logit,
                             _last_game_before_series)
from lolbot.evaluate import MAJOR_LEAGUES
from lolbot.polyus import taker_fee

ap = argparse.ArgumentParser()
ap.add_argument("--theta", type=float, default=0.0695)
ap.add_argument("--edge", type=float, default=0.06)
ap.add_argument("--preds", default=None, help="parquet with series_id, team_a, p_series_a to use for Jul-Oct (leak test)")
ap.add_argument("--placebo2", type=int, default=None, help="seed: real blend weights, shuffled predictions at bet time")
ap.add_argument("--placebo", type=int, default=None, help="seed: shuffle the model's series predictions (diagnostic)")
a = ap.parse_args()
MAXAGE = pd.Timedelta(minutes=10)
W0, W1 = pd.Timestamp("2026-07-01", tz="UTC"), pd.Timestamp("2026-11-01", tz="UTC")
sig = lambda z: 1 / (1 + np.exp(-z))

_m = load_model("trprroster")
if a.preds:  # replace Jul-Oct predictions (the blends are still fitted on earlier months)
    alt = pd.read_parquet(a.preds).drop_duplicates("series_id").set_index("series_id")
    j = _m.series_id.isin(alt.index)
    same = alt.reindex(_m.series_id[j]).team_a.to_numpy() == _m.loc[j, "team_a"].to_numpy()
    pa = alt.reindex(_m.series_id[j]).p_series_a.to_numpy()
    _m.loc[j, "p_series_a"] = [x if s_ else 1 - x for x, s_ in zip(pa, same)]
    late = (_m.start >= W0) & ~j
    _m = _m[~late]
    print(f"--preds: replaced {int(j.sum())} predictions; dropped {int(late.sum())} Jul+ series without one")
if a.placebo is not None:  # destroys the model's information, keeps its distribution
    rng = np.random.default_rng(a.placebo)
    _m = _m.copy(); ok_ = _m["p_series_a"].notna(); _m.loc[ok_, "p_series_a"] = rng.permutation(_m.loc[ok_, "p_series_a"].to_numpy())
rows = build_rows(_m, "2026-01-01", 6, 6, a.theta)
rows = rows[rows.venue.isin(["kalshi", "polyus"])].copy()
rows["month"] = rows.start.dt.strftime("%Y-%m")
# Monthly blend coefficients per venue, fitted on earlier months' 6 h rows (as H19).
coef = {}
for venue, g in rows.groupby("venue"):
    for mo in sorted(g.month.unique()):
        hist = g[g.month < mo]
        if hist.series_id.nunique() >= 150:
            coef[(venue, mo)] = _fit_blend(hist).coef_[0]
rows = rows[(rows.start >= W0) & (rows.start < W1) & ~rows.league.isin(MAJOR_LEAGUES)]
if a.placebo2 is not None:  # shuffle the series prediction among bet-window series (per venue)
    rng = np.random.default_rng(a.placebo2)
    one = rows.drop_duplicates("series_id")[["series_id"]].copy()
    sa = rows[rows.x_is_a.astype(bool)].drop_duplicates("series_id").set_index("series_id").p_model
    sa = sa.reindex(one.series_id).fillna(0.5)
    perm = dict(zip(sa.index, rng.permutation(sa.to_numpy())))
    pa = rows.series_id.map(perm)
    rows["p_model"] = np.where(rows.x_is_a.astype(bool), pa, 1 - pa)
rows = rows[[(v, m) in coef for v, m in zip(rows.venue, rows.month)]]
last = _last_game_before_series()

kc = pd.read_parquet("data/markets/kalshi_game_minute.parquet").rename(columns={"ticker": "market"})
kc = kc[(kc.ask - kc.bid <= 0.15) & (kc.ask > 0) & (kc.bid < 1)].sort_values("ts")
up = pd.read_parquet("data/markets/polyus_prices.parquet")
up = up[(up.yes_ask > 0) & (up.yes_ask < 1) & (up.no_ask > 0) & (up.no_ask < 1) & (up.yes_ask + up.no_ask - 1 <= 0.15)].sort_values("ts")
kg, ug = dict(tuple(kc.groupby("market"))), dict(tuple(up.groupby("market")))


def quotes(df, cols, times):
    g = pd.merge_asof(pd.DataFrame({"t": times}), df[["ts"] + cols], left_on="t", right_on="ts")
    g.loc[(g.t - g.ts) > MAXAGE, cols] = np.nan
    return g


def blend(c, mkt, model):
    return sig(c[0] * _logit(mkt) + c[1] * _logit(model))


out = []
for (sid, venue), g in rows.groupby(["series_id", "venue"]):
    r0 = g.iloc[0]
    T, c = r0.start, coef[(venue, r0.month)]
    lg = last.get(sid)
    # 6 h rule (build_rows prices at the cutoff), candidates as in H19.
    cand6 = []
    for x in g.itertuples(index=False):
        p = blend(c, x.p_mkt, x.p_model)
        cand6.append((p - x.buy_cost, x.buy_cost, x.won))
        if venue == "polyus":
            cand6.append(((1 - p) - x.buy_cost_no, x.buy_cost_no, 1 - x.won))
    cand6 = [z for z in cand6 if 0.02 < z[1] < 0.98]
    best6 = max(cand6) if cand6 else None
    rec = {"series_id": sid, "venue": venue, "month": r0.month, "league": r0.league, "T": T}
    if best6 and best6[0] >= a.edge:
        rec.update(b6=True, cost6=best6[1], won6=best6[2])
    for win_h in (24, 12):
        times = pd.date_range((T - pd.Timedelta(hours=win_h)).ceil("10min"), T - pd.Timedelta(minutes=30), freq="10min")
        if pd.notna(lg):
            times = times[times > lg]
        hit = None
        for x in g.itertuples(index=False):
            if venue == "kalshi":
                if x.market not in kg:
                    continue
                q = quotes(kg[x.market], ["bid", "ask"], times)
                p = blend(c, (q.bid + q.ask) / 2, x.p_model)
                legs = [(p - (q.ask + kalshi_fee(q.ask.fillna(0.5).values)), q.ask + kalshi_fee(q.ask.fillna(0.5).values), x.won)]
            else:
                if x.market not in ug:
                    continue
                q = quotes(ug[x.market], ["yes_ask", "no_ask"], times)
                p = blend(c, (q.yes_ask + 1 - q.no_ask) / 2, x.p_model)
                cy, cn = q.yes_ask + taker_fee(q.yes_ask, a.theta), q.no_ask + taker_fee(q.no_ask, a.theta)
                legs = [(p - cy, cy, x.won), ((1 - p) - cn, cn, 1 - x.won)]
            for edge, cost, won in legs:
                ok = (edge >= a.edge) & (cost > 0.02) & (cost < 0.98)
                if ok.any():
                    i = int(np.argmax(ok.values))
                    if hit is None or times[i] < hit[0]:
                        hit = (times[i], float(cost.iloc[i]), won, float(edge.iloc[i]), x.market)
        if hit:
            rec.update({f"b{win_h}": True, f"cost{win_h}": hit[1], f"won{win_h}": hit[2],
                        f"h{win_h}": (T - hit[0]).total_seconds() / 3600, f"edge{win_h}": hit[3],
                        f"t{win_h}": hit[0], f"mk{win_h}": hit[4]})
        rec[f"n_times{win_h}"] = len(times)
    out.append(rec)
d = pd.DataFrame(out)
if a.placebo is None and a.placebo2 is None and not a.preds:
    d.to_parquet("data/processed/entry_timing.parquet", index=False)


def show(name, x, k):
    x = x[x.get(f"b{k}", pd.Series(False, index=x.index)).fillna(False).astype(bool)]
    y = pd.DataFrame({"won": x[f"won{k}"], "cost": x[f"cost{k}"]})
    lo, hi = _roi_ci(y)
    extra = f"  median {x[f'h{k}'].median():.1f} h before" if f"h{k}" in x else ""
    print(f"  {name:34s} {len(y):4d} bets  ROI {_roi(y):+6.1%} [{lo:+.1%}, {hi:+.1%}]  units {(y.won - y.cost).sum():+6.2f}{extra}")


print(f"\ntheta {a.theta}; minor leagues, Jul-Oct 2026, edge >= {a.edge}")
for venue in ("kalshi", "polyus"):
    x = d[d.venue == venue]
    print(f"\n{venue}: {len(x)} series")
    show("fixed 6 h rule", x, 6)
    show("first edge from T-24h (registered)", x, 24)
    show("first edge from T-12h (registered)", x, 12)
    for k in (24, 12):
        b = x[x.get(f"b{k}", False).fillna(False).astype(bool)] if f"b{k}" in x else x.iloc[:0]
        print(f"   T-{k}h: entry hours before start p25/p50/p75 {b[f'h{k}'].quantile(.25):.1f}/{b[f'h{k}'].median():.1f}/{b[f'h{k}'].quantile(.75):.1f}; "
              f"bets also taken by the 6 h rule {int(b.get('b6', pd.Series(False, index=b.index)).fillna(False).sum())}")
        for lo_h, hi_h in ((0, 3), (3, 8), (8, 24)):
            show(f"     entry {lo_h}-{hi_h} h before", b[(b[f"h{k}"] >= lo_h) & (b[f"h{k}"] < hi_h)], k)
