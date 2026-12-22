"""Part F, H26 follow the leader (no model). When one venue's mid moves >= X within Y
minutes and the other venue's hasn't, buy the move's side on the lagging venue at its ask
one minute later plus taker fee; hold to settlement. Research only; no orders.

    python scripts/research/follow_leader.py [--theta 0.0695] [--x 0.05] [--y 10]
"""
import argparse
import numpy as np, pandas as pd
from lolbot.backtest import kalshi_fee, _roi, _roi_ci
from lolbot.polyus import taker_fee

ap = argparse.ArgumentParser()
ap.add_argument("--theta", type=float, default=0.0695)
ap.add_argument("--x", type=float, default=0.05)
ap.add_argument("--y", type=int, default=10)
a = ap.parse_args()
MAXAGE = pd.Timedelta(minutes=10)
W0, W1 = pd.Timestamp("2026-07-01", tz="UTC"), pd.Timestamp("2026-11-01", tz="UTC")

mt = pd.read_parquet("data/markets/matched.parquet")
mt = mt[mt.series_id.notna() & ~mt.ambiguous.fillna(True).astype(bool)]
kc = pd.read_parquet("data/markets/kalshi_game_minute.parquet").rename(columns={"ticker": "market"})
kc = kc[(kc.ask - kc.bid <= 0.15) & (kc.ask > 0) & (kc.bid < 1)]
up = pd.read_parquet("data/markets/polyus_prices.parquet")
up = up[(up.yes_ask > 0) & (up.yes_ask < 1) & (up.no_ask > 0) & (up.no_ask < 1) & (up.yes_ask + up.no_ask - 1 <= 0.15)]

km = mt[(mt.venue == "kalshi") & mt.market.isin(set(kc.market))].copy()
km["xa"] = km.x_is_a.astype(bool)
km["a_won"] = np.where(km.xa, km.oe_team_won, 1 - km.oe_team_won)
km = km.sort_values("xa", ascending=False).drop_duplicates("series_id")
um = mt[(mt.venue == "polyus") & mt.market.isin(set(up.market))].drop_duplicates("series_id").copy()
um["xa"] = um.x_is_a.astype(bool)
ser = km[["series_id", "market", "xa", "a_won", "oe_start", "oe_league"]].merge(
    um[["series_id", "market", "xa"]], on="series_id", suffixes=("_k", "_u"))
ser = ser[(ser.oe_start >= W0) & (ser.oe_start < W1) & ser.a_won.notna()]
kg, ug = dict(tuple(kc.groupby("market"))), dict(tuple(up.groupby("market")))
print(f"theta {a.theta}, X {a.x:.2f}, Y {a.y} min; series Jul-Oct with 1-minute data on both venues: {len(ser)}")


def grid(df, cols, idx):
    g = pd.merge_asof(pd.DataFrame({"t": idx}), df[["ts"] + cols].sort_values("ts"), left_on="t", right_on="ts")
    g.loc[(g.t - g.ts) > MAXAGE, cols] = np.nan
    return g[cols].to_numpy()


trig = []
for r in ser.itertuples(index=False):
    t1 = r.oe_start.floor("min")
    idx = pd.date_range(t1 - pd.Timedelta(hours=48), t1 + pd.Timedelta(minutes=1), freq="min")
    kb, ka = grid(kg[r.market_k], ["bid", "ask"], idx).T
    ya, na = grid(ug[r.market_u], ["yes_ask", "no_ask"], idx).T
    # Team-a mid and team-a / team-b asks on each venue.
    if r.xa_k:
        k_mid, k_buy_a, k_buy_b = (kb + ka) / 2, ka, 1 - kb
    else:
        k_mid, k_buy_a, k_buy_b = 1 - (kb + ka) / 2, 1 - kb, ka
    u_mid = (ya + 1 - na) / 2 if r.xa_u else (na + 1 - ya) / 2
    u_buy_a, u_buy_b = (ya, na) if r.xa_u else (na, ya)
    dk = k_mid - np.r_[np.full(a.y, np.nan), k_mid[:-a.y]]
    du = u_mid - np.r_[np.full(a.y, np.nan), u_mid[:-a.y]]
    last = len(idx) - 12                           # t <= start - 10 min
    for lead, lag, dl, dg, mid_l, mid_g, buy_a, buy_b, fee in (
            ("kalshi", "polyus", dk, du, k_mid, u_mid, u_buy_a, u_buy_b, lambda p: taker_fee(p, a.theta)),
            ("polyus", "kalshi", du, dk, u_mid, k_mid, k_buy_a, k_buy_b, kalshi_fee)):
        hit = np.where((np.abs(dl) >= a.x) & (np.abs(dg) < 0.01))[0]
        for i in hit[hit <= last]:
            up_a = dl[i] > 0                           # the move says: team a more likely
            ask = buy_a[i + 1] if up_a else buy_b[i + 1]
            if np.isnan(ask):
                continue
            cost = float(ask + fee(np.array([ask]))[0])
            lead_side = mid_l[i] if up_a else 1 - mid_l[i]
            if not (0.02 < cost < 0.98) or not (cost < lead_side):
                continue
            # Lag: minutes until the lagging mid closes half of the gap to the leader at t.
            gap = (mid_l[i] - mid_g[i]) * (1 if up_a else -1)
            path = (mid_g[i + 1:last + 12] - mid_g[i]) * (1 if up_a else -1)
            done = np.where(path >= gap / 2)[0]
            trig.append(dict(series_id=r.series_id, league=r.oe_league, t=idx[i], lead=lead, venue=lag,
                             move=abs(dl[i]), cost=cost, room=lead_side - cost,
                             won=r.a_won if up_a else 1 - r.a_won, h_before=(t1 - idx[i]).total_seconds() / 3600,
                             lag_min=(done[0] + 1) if len(done) else np.nan))
T = pd.DataFrame(trig)
if T.empty:
    raise SystemExit("no triggers")
first = T.sort_values("t").drop_duplicates("series_id")


def show(name, x):
    lo, hi = _roi_ci(x)
    print(f"  {name:46s} {len(x):5d} bets  ROI {_roi(x):+6.1%} [{lo:+.1%}, {hi:+.1%}]  units {(x.won - x.cost).sum():+7.2f}  avg cost {x.cost.mean():.3f}")


print(f"triggers: {len(T)} in {T.series_id.nunique()} series ({T.series_id.nunique() / len(ser):.1%} of series)")
show("REGISTERED: first trigger per series", first)
show("all triggers (one bet each)", T)
for v in ("kalshi", "polyus"):
    show(f"  first trigger, {v} leads", first[first.lead == v])
for lo, hi in ((0.05, 0.08), (0.08, 0.15), (0.15, 1.0)):
    show(f"  first trigger, move {lo:.2f}-{hi:.2f}", first[(first.move >= lo) & (first.move < hi)])
for lo, hi in ((0, 1), (1, 6), (6, 24), (24, 49)):
    show(f"  first trigger, {lo}-{hi} h before start", first[(first.h_before >= lo) & (first.h_before < hi)])
print(f"  hours before start: p10 {first.h_before.quantile(.1):.1f}, p50 {first.h_before.median():.1f}, p90 {first.h_before.quantile(.9):.1f}")
print(f"  room (leader mid - all-in cost): p50 {first.room.median():.3f}, p90 {first.room.quantile(.9):.3f}")
l = first.lag_min
print(f"  lag to half-close: closed before start {l.notna().mean():.0%}; minutes p25 {l.quantile(.25):.0f}, p50 {l.median():.0f}, p75 {l.quantile(.75):.0f}, p90 {l.quantile(.9):.0f}")
print("  by league (first triggers):", first.groupby("league").size().sort_values(ascending=False).head(8).to_dict())
T.to_parquet("data/processed/follow_leader_triggers.parquet", index=False)
