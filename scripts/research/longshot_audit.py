"""Part H follow-up: audit of Polymarket US entry-timing bets under 30c (base run,
data/processed/entry_check_base.parquet). Per bet: market, which team YES is, our side and
team, entry quote, how long it had stood and kept standing, the venue's settlement vs our
`won`, and a Kalshi quote at the same time when there is one. Research only."""
import numpy as np, pandas as pd
from lolbot.backtest import _roi, _roi_ci

import sys
d = pd.read_parquet(f"data/processed/entry_check_{sys.argv[1] if len(sys.argv) > 1 else 'base2'}.parquet")
if "rule" in d.columns:
    d = d[d.rule == "timing"]
u = d[d.venue == "polyus"].copy()
pm = pd.read_parquet("data/markets/polyus_markets.parquet").set_index("market")
mt = pd.read_parquet("data/markets/matched.parquet")
mu = mt[mt.venue == "polyus"].drop_duplicates("market").set_index("market")
mk = mt[mt.venue == "kalshi"]
up = pd.read_parquet("data/markets/polyus_prices.parquet").sort_values("ts")
uv = (up.yes_ask > 0) & (up.yes_ask < 1) & (up.no_ask > 0) & (up.no_ask < 1) & (up.yes_ask + up.no_ask - 1 <= 0.15)
up.loc[~uv, ["yes_ask", "no_ask"]] = np.nan
ug = dict(tuple(up.groupby("market")))
kc = pd.read_parquet("data/markets/kalshi_game_minute_polyusonly.parquet").sort_values("ts")
kg = dict(tuple(kc.groupby("ticker")))


def stood(P, col, t, val):
    """Minutes the quote `col` had been within 0.5c of val before t, and kept after t."""
    x = P[[col, "ts"]].dropna()
    before, after = x[x.ts <= t], x[x.ts > t]
    diff_b = before[(before[col] - val).abs() > 0.005]
    since = before.ts.iloc[0] if diff_b.empty else diff_b.ts.iloc[-1]
    diff_a = after[(after[col] - val).abs() > 0.005]
    until = after.ts.iloc[-1] if diff_a.empty and len(after) else (diff_a.ts.iloc[0] if len(diff_a) else t)
    n_upd = int(((before.ts > t - pd.Timedelta(hours=1))).sum())
    return (t - since).total_seconds() / 60, (until - t).total_seconds() / 60, n_upd


rows = []
for r in u.itertuples(index=False):
    P = ug[r.market]
    col = "yes_ask" if r.side == "yes" else "no_ask"
    q = P[P.ts <= r.t].iloc[-1]
    m = mu.loc[r.market]
    yes_team = m.team  # YES = this team (matching), oe_team_won = did it win
    our_team = yes_team if r.side == "yes" else m.opponent
    settle = pm.loc[r.market, "settlement"] if r.market in pm.index else np.nan
    settle_ours = settle if r.side == "yes" else (1 - settle if pd.notna(settle) else np.nan)
    b, a, n = stood(P, col, r.t, q[col])
    # Kalshi at the same moment for the same series, our team's side
    kq = np.nan
    km = mk[(mk.series_id == r.series_id)]
    for kr in km.itertuples(index=False):
        if kr.market in kg:
            K = kg[kr.market]; K = K[(K.ts <= r.t) & (K.ts > r.t - pd.Timedelta(minutes=30))]
            if len(K) and (K.ask - K.bid).iloc[-1] <= 0.15:
                mid = (K.bid.iloc[-1] + K.ask.iloc[-1]) / 2
                kq = mid if kr.oe_team_key == (m.oe_team_key if r.side == "yes" else None) or (kr.team == our_team) else 1 - mid
                break
    rows.append({"t": r.t, "T": r.T, "league": r.league, "market": r.market, "yes_team": yes_team, "side": r.side,
                 "our_team": our_team, "ask": q[col], "other_ask": q["no_ask" if r.side == "yes" else "yes_ask"],
                 "cost": r.cost, "p_blend": r.p, "h_before": r.h, "stood_before_min": b, "stood_after_min": a,
                 "updates_last_hour": n, "close_mid": r.close_mid, "won": r.won, "settle_ours": settle_ours,
                 "settle_agrees": (settle_ours == r.won) if pd.notna(settle_ours) else None,
                 "oe_agrees": bool(m.result_agrees) if pd.notna(m.result_agrees) else None, "kalshi_mid_ours": kq})
a = pd.DataFrame(rows)
a.to_parquet("data/processed/longshot_audit.parquet", index=False)
ls = a[a.cost < 0.30].sort_values("t")
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
show = ls.assign(t=ls.t.dt.strftime("%m-%d %H:%M"), mkt=ls.market.str.replace("aec-lol-", ""))
print(show[["t", "league", "mkt", "yes_team", "side", "our_team", "ask", "other_ask", "cost", "p_blend", "h_before",
            "stood_before_min", "stood_after_min", "updates_last_hour", "close_mid", "kalshi_mid_ours", "won", "settle_ours"]]
      .round(3).to_string(index=False))
print(f"\n{len(ls)} long shots; settlement agrees with `won`: {ls.settle_agrees.value_counts(dropna=False).to_dict()}; "
      f"matching result_agrees: {ls.oe_agrees.value_counts(dropna=False).to_dict()}")
print("sides:", ls.side.value_counts().to_dict(), " won by side:", ls.groupby("side").won.mean().round(3).to_dict())
stale = ls.stood_before_min >= 180
print(f"quote unchanged >= 3 h before entry: {int(stale.sum())}; won {ls[stale].won.mean():.3f}, ROI {_roi(ls[stale]):+.1%} | "
      f"fresher: {int((~stale).sum())}, won {ls[~stale].won.mean():.3f}, ROI {_roi(ls[~stale]):+.1%}")
print(f"kept standing >= 10 min after entry: {(ls.stood_after_min >= 10).mean():.0%}")
k = ls.kalshi_mid_ours.notna()
print(f"with a Kalshi quote at the same time: {int(k.sum())}; Kalshi mid for our side {ls[k].kalshi_mid_ours.mean():.3f} "
      f"vs Polymarket US ask {ls[k].ask.mean():.3f}; won {ls[k].won.mean():.3f}")
for name, x in (("all Polymarket US", a), ("without long shots (cost >= 0.30)", a[a.cost >= 0.30]), ("long shots only", ls)):
    lo, hi = _roi_ci(x)
    print(f"  {name:34s} {len(x):4d} bets ROI {_roi(x):+.1%} [{lo:+.1%}, {hi:+.1%}] units {(x.won - x.cost).sum():+.2f}")
kk = d[(d.venue == "kalshi") & (d.cost < 0.30)]
print(f"Kalshi bets under 30c: {len(kk)}, won {kk.won.mean():.3f}, mean cost {kk.cost.mean():.3f}, close mid {kk.close_mid.mean():.3f}, ROI {_roi(kk):+.1%}")
