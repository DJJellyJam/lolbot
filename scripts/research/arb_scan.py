"""H20 cross-venue arbitrage scan: Kalshi KXLOLGAME YES ask on one team + Polymarket US
ask on the other team, both taker fees, on a 1-minute grid. Research only; no orders.

    python scripts/research/arb_scan.py [--theta 0.0695] [--contracts 100]
"""
import argparse
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--theta", type=float, default=0.0695)
ap.add_argument("--contracts", type=int, default=100, help="order size for fee rounding")
ap.add_argument("--max-age", type=int, default=10, help="minutes a quote is carried forward")
a = ap.parse_args()
C = a.contracts
kfee = lambda p: np.ceil(0.07 * C * p * (1 - p) * 100 - 1e-9) / 100 / C   # Kalshi: rounded up per order
ufee = lambda p: np.round(a.theta * C * p * (1 - p), 2) / C                 # Polymarket US: to the cent per fill

mt = pd.read_parquet("data/markets/matched.parquet")
mt = mt[mt.series_id.notna() & ~mt.ambiguous.fillna(True).astype(bool)]
k = mt[mt.venue == "kalshi"][["series_id", "market", "x_is_a", "oe_start", "oe_league"]]
u = mt[mt.venue == "polyus"][["series_id", "market", "x_is_a"]].rename(columns={"market": "umarket", "x_is_a": "u_yes_is_a"})
kc = pd.read_parquet("data/markets/kalshi_game_minute.parquet").rename(columns={"ticker": "market"})
kc = kc[kc.ask.notna() & (kc.ask > 0) & (kc.ask < 1)]
up = pd.read_parquet("data/markets/polyus_prices.parquet").rename(columns={"market": "umarket"})
up = up[(up.yes_ask > 0) & (up.yes_ask < 1) & (up.no_ask > 0) & (up.no_ask < 1) & (up.yes_ask + up.no_ask - 1 <= 0.15)]
k = k[k.market.isin(set(kc.market))].merge(u, on="series_id")
print(f"theta {a.theta}, {C} contracts: series with Kalshi 1-min candles and a Polymarket US market: {k.series_id.nunique()}")

def grid(df, key, cols, t0, t1):
    """Last quote at each minute in [t0, t1), carried forward at most max_age minutes,
    plus the time of the last CHANGE of the quote (for the static-book filter)."""
    df = df.sort_values("ts")
    chg = (df[cols].diff().abs().sum(axis=1) > 0) | (np.arange(len(df)) == 0)
    df = df.assign(last_change=df.ts.where(chg).ffill())
    idx = pd.date_range(t0.floor("min"), t1, freq="min")
    g = pd.merge_asof(pd.DataFrame({"t": idx}), df.rename(columns={"ts": "qt"}), left_on="t", right_on="qt", direction="backward")
    g.loc[(g.t - g.qt) > pd.Timedelta(minutes=a.max_age), cols] = np.nan
    return g.set_index("t")

out = []
for sid, g in k.groupby("series_id"):
    t1 = pd.Timestamp(g.oe_start.iloc[0])
    t0 = t1 - pd.Timedelta(hours=48)
    um = g.umarket.iloc[0]
    q = grid(up[up.umarket == um], "umarket", ["yes_ask", "no_ask"], t0, t1)
    for r in g.itertuples(index=False):
        kq = grid(kc[kc.market == r.market], "market", ["ask"], t0, t1)
        # Kalshi YES on this market's team (a if x_is_a); the other team on Polymarket US.
        team_is_a = bool(r.x_is_a)
        other_ask = q.no_ask if (team_is_a == bool(r.u_yes_is_a)) else q.yes_ask
        cost = kq.ask + kfee(kq.ask) + other_ask + ufee(other_ask)
        age_k, age_u = (kq.index - kq.last_change), (q.index - q.last_change)
        fresh = (age_k <= pd.Timedelta(hours=6)) & (age_u <= pd.Timedelta(hours=6))
        fresh1 = (age_k <= pd.Timedelta(hours=1)) & (age_u <= pd.Timedelta(hours=1))
        out.append(pd.DataFrame({"series_id": sid, "kmarket": r.market, "t": kq.index, "cost": cost.values,
                                 "fresh": fresh.values, "fresh1": fresh1.values, "h_before": (t1 - kq.index).total_seconds() / 3600,
                                 "league": r.oe_league}))
d = pd.concat(out, ignore_index=True).dropna(subset=["cost"])
d["profit_c"] = (1 - d.cost) * 100
n_series = d.series_id.nunique()
print(f"minutes with both quotes: {len(d):,} over {n_series} series")
for name, x in (("all quotes", d), ("both quotes changed in the previous 6 h (registered filter)", d[d.fresh]),
                ("both changed in the previous 1 h (sensitivity, not registered)", d[d.fresh1])):
    print(f"\n{name}:")
    for th in (0.0, 1.0, 2.0, 5.0):
        h = x[x.profit_c > th]
        ns = h.series_id.nunique()
        print(f"  cost below ${1 - th / 100:.2f} (profit > {th:.0f}c): {len(h):6,} minutes, {ns:4d} series ({ns / n_series:.1%}),"
              f" median {h.groupby('series_id').size().median() if ns else 0:.0f} min per series")
    h = x[x.profit_c > 0].sort_values(["kmarket", "t"])
    if len(h):
        run = (h.t.diff() != pd.Timedelta(minutes=1)) | (h.kmarket != h.kmarket.shift())
        h = h.assign(run=run.cumsum())
        runs = h.groupby("run").agg(minutes=("t", "size"), best_c=("profit_c", "max"), h_before=("h_before", "first"), series=("series_id", "first"))
        print(f"  episodes: {len(runs)}; duration minutes p50 {runs.minutes.median():.0f}, p90 {runs.minutes.quantile(.9):.0f}, max {runs.minutes.max()}")
        print(f"  best profit per episode (c per $1 pair): p50 {runs.best_c.median():.1f}, p90 {runs.best_c.quantile(.9):.1f}, max {runs.best_c.max():.1f}")
        print(f"  hours before start at episode start: p10 {runs.h_before.quantile(.1):.1f}, p50 {runs.h_before.median():.1f}, p90 {runs.h_before.quantile(.9):.1f}")
        print("  episodes lasting >= 5 min:", int((runs.minutes >= 5).sum()), "; >= 30 min:", int((runs.minutes >= 30).sum()))
        tot = runs.groupby("series").best_c.max()
        print(f"  sum over series of the best episode profit: {tot.sum():.0f}c per contract pair (upper bound, one pair per series)")
        print("  by league (series with an arb / episodes):", h.groupby("league").agg(series=("series_id", "nunique"), minutes=("t", "size"))
              .sort_values("series", ascending=False).head(8).to_dict("index"))
d.to_parquet("data/processed/arb_scan_minutes.parquet", index=False)
