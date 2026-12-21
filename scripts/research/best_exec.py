"""H19 best execution across Kalshi and Polymarket US (6 h lead, frozen rule minor/>=6c,
blend refitted monthly per venue from earlier months). Research only; no orders.

    python scripts/research/best_exec.py [--theta 0.0695] [--lead 6]
"""
import argparse
import numpy as np, pandas as pd
from lolbot.backtest import build_rows, load_model, kalshi_fee, _fit_blend, _blend, _roi, _roi_ci
from lolbot.evaluate import MAJOR_LEAGUES

ap = argparse.ArgumentParser()
ap.add_argument("--theta", type=float, default=0.0695)
ap.add_argument("--lead", type=float, default=6)
ap.add_argument("--edge", type=float, default=0.06)
a = ap.parse_args()

rows = build_rows(load_model("trprroster"), "2026-01-01", a.lead, 6, a.theta)
rows = rows[rows.venue.isin(["kalshi", "polyus"])].copy()
rows["month"] = rows.start.dt.strftime("%Y-%m")

# Polymarket US static-quote flag: did the quote change in the 6 h before the cutoff?
pr = pd.read_parquet("data/markets/polyus_prices.parquet")
u = rows[rows.venue == "polyus"][["market", "cutoff"]].drop_duplicates()
pr = pr.merge(u, on="market")
pr = pr[(pr.ts < pr.cutoff) & (pr.ts >= pr.cutoff - pd.Timedelta(hours=6))]
moved = pr.groupby(["market", "cutoff"]).apply(lambda d: d[["yes_ask", "no_ask"]].drop_duplicates().shape[0] > 1,
                                               include_groups=False).rename("moved").reset_index()
rows = rows.merge(moved, on=["market", "cutoff"], how="left")

# Monthly blends per venue (earlier months only), as in the rolling backtest.
out = []
for venue, g in rows.groupby("venue"):
    for mo in sorted(g.month.unique()):
        hist, cur = g[g.month < mo], g[g.month == mo].copy()
        if hist.series_id.nunique() < 150 or cur.empty:
            continue
        cur["p_blend"] = _blend(_fit_blend(hist), cur)
        out.append(cur)
r = pd.concat(out, ignore_index=True)

# Candidate bets with the team identity: bet_a = the bet is on series team_a.
c = []
for x in r.itertuples(index=False):
    xa = bool(x.x_is_a)
    if x.venue == "kalshi":
        c.append(("kalshi", x.series_id, x.start, x.month, x.league, xa, x.p_blend, x.buy_cost, x.won, True))
    else:
        mv = bool(x.moved) if pd.notna(x.moved) else False
        c.append(("polyus", x.series_id, x.start, x.month, x.league, xa, x.p_blend, x.buy_cost, x.won, mv))
        c.append(("polyus", x.series_id, x.start, x.month, x.league, not xa, 1 - x.p_blend, x.buy_cost_no, 1 - x.won, mv))
b = pd.DataFrame(c, columns=["venue", "series_id", "start", "month", "league", "bet_a", "p", "cost", "won", "moved"])
b["edge"] = b.p - b.cost
b["minor"] = ~b.league.isin(MAJOR_LEAGUES)
b = b[(b.cost > 0.02) & (b.cost < 0.98)]
win = (b.start >= pd.Timestamp("2026-07-01", tz="UTC")) & (b.start < pd.Timestamp("2026-11-01", tz="UTC"))
b = b[win]
both = set(b[b.venue == "kalshi"].series_id) & set(b[b.venue == "polyus"].series_id)
print(f"theta {a.theta}, lead {a.lead} h, Jul-Oct 2026: series with Kalshi {b[b.venue=='kalshi'].series_id.nunique()}, "
      f"Polymarket US {b[b.venue=='polyus'].series_id.nunique()}, both {len(both)}")

def pick(x, th=a.edge):
    return x[(x.edge >= th) & x.minor].sort_values("edge", ascending=False).drop_duplicates("series_id")

def show(name, x):
    lo, hi = _roi_ci(x)
    print(f"  {name:44s} {len(x):4d} bets  ROI {_roi(x):+6.1%} [{lo:+.1%}, {hi:+.1%}]  units {(x.won - x.cost).sum():+6.2f}  avg cost {x.cost.mean():.3f}")

for label, pool in (("series listed on BOTH venues", b[b.series_id.isin(both)]), ("all series (either venue)", b)):
    print(f"\n{label} (frozen rule: minor leagues, edge >= {a.edge:.2f}):")
    show("Kalshi only", pick(pool[pool.venue == "kalshi"]))
    show("Polymarket US only", pick(pool[pool.venue == "polyus"]))
    show("Polymarket US only, moved quotes", pick(pool[(pool.venue == "polyus") & pool.moved]))
    best = pick(pool)  # H19 as registered: each venue's own blend, largest edge wins
    show("best execution (largest edge, own blends)", best)
    print(f"    venue share: {best.venue.value_counts(normalize=True).round(2).to_dict()}")
    show("best execution, moved Polymarket US quotes", pick(pool[pool.moved]))
    # Single signal (Kalshi blend decides side and edge), bet at the cheaper venue for that side.
    kb = pool[pool.venue == "kalshi"][["series_id", "bet_a", "p"]].rename(columns={"p": "p_k"})
    s = pool.merge(kb, on=["series_id", "bet_a"], how="inner")
    s = s.sort_values("cost").drop_duplicates(["series_id", "bet_a"]).assign(p=lambda d: d.p_k)
    s["edge"] = s.p - s.cost
    x = pick(s)
    show("Kalshi signal, cheaper venue", x)
    print(f"    venue share: {x.venue.value_counts(normalize=True).round(2).to_dict()}; mean saving vs Kalshi cost "
          f"{(s.groupby(['series_id','bet_a']).cost.min().mean() - kb.merge(pool[pool.venue=='kalshi'][['series_id','bet_a','cost']], on=['series_id','bet_a']).cost.mean()):+.4f}")
    by = best.groupby("month").apply(lambda d: f"{len(d)} bets {_roi(d):+.1%}", include_groups=False)
    print("    best execution by month:", by.to_dict())
