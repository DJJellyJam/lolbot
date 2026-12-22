"""Part F, H24 (two-venue blend) and H25 (divergence filter) on Jul-Oct 2026, 6 h lead,
frozen rule (minor leagues, edge >= 6c). Research only; no orders.

    python scripts/research/cross_venue.py [--theta 0.0695] [--window 60]
"""
import argparse
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from lolbot.backtest import build_rows, load_model, _fit_blend, _blend, _roi, _roi_ci, _logit
from lolbot.evaluate import MAJOR_LEAGUES

ap = argparse.ArgumentParser()
ap.add_argument("--theta", type=float, default=0.0695)
ap.add_argument("--window", type=int, default=60, help="H25 look-back in minutes (registered 60)")
ap.add_argument("--edge", type=float, default=0.06)
a = ap.parse_args()
MAXAGE = pd.Timedelta(minutes=10)
W0, W1 = pd.Timestamp("2026-07-01", tz="UTC"), pd.Timestamp("2026-11-01", tz="UTC")

rows = build_rows(load_model("trprroster"), "2026-01-01", 6, 6, a.theta)
rows = rows[rows.venue.isin(["kalshi", "polyus"])].copy()
rows["month"] = rows.start.dt.strftime("%Y-%m")

# ---- 1-minute mids for team a, both venues -------------------------------------------
mt = pd.read_parquet("data/markets/matched.parquet")
mt = mt[mt.series_id.notna() & ~mt.ambiguous.fillna(True).astype(bool)]
kc = pd.read_parquet("data/markets/kalshi_game_minute.parquet").rename(columns={"ticker": "market"})
kc = kc[(kc.ask - kc.bid <= 0.15) & (kc.ask > 0) & (kc.bid < 1)]
kc["mid"] = (kc.bid + kc.ask) / 2
up = pd.read_parquet("data/markets/polyus_prices.parquet")
up = up[(up.yes_ask > 0) & (up.yes_ask < 1) & (up.no_ask > 0) & (up.no_ask < 1) & (up.yes_ask + up.no_ask - 1 <= 0.15)]
up["mid"] = (up.yes_ask + 1 - up.no_ask) / 2

# Mid for team a: Kalshi from the team-a ticker if it has candles, else 1 - team-b ticker.
km = mt[(mt.venue == "kalshi") & mt.market.isin(set(kc.market))][["series_id", "market", "x_is_a"]]
km["xa"] = km.x_is_a.astype(bool)
km = km.sort_values("xa", ascending=False).drop_duplicates("series_id")
um = mt[mt.venue == "polyus"][["series_id", "market", "x_is_a"]].drop_duplicates("series_id")
um["xa"] = um.x_is_a.astype(bool)


def mid_at(prices, mk, times):
    """mid of team a at each (series_id, t); NaN if the last quote is older than 10 min."""
    q = times.merge(mk[["series_id", "market", "xa"]], on="series_id")
    q = q.sort_values("t")
    p = prices[["market", "ts", "mid"]].sort_values("ts")
    r = pd.merge_asof(q, p, left_on="t", right_on="ts", by="market", direction="backward")
    r.loc[(r.t - r.ts) > MAXAGE, "mid"] = np.nan
    r["mid_a"] = np.where(r.xa, r.mid, 1 - r.mid)
    return r.set_index(["series_id", "t"]).mid_a


cut = rows[["series_id", "cutoff"]].drop_duplicates("series_id").rename(columns={"cutoff": "t"})
times = pd.concat([cut, cut.assign(t=cut.t - pd.Timedelta(minutes=a.window))])
kmid, umid = mid_at(kc, km, times), mid_at(up, um, times)

# ---- series table, team a orientation --------------------------------------------------
one = rows.sort_values("x_is_a", ascending=False).drop_duplicates(["series_id", "venue"])
s = one[one.venue == "kalshi"][["series_id", "start", "cutoff", "month", "league", "p_model", "won", "x_is_a"]].copy()
flip = ~s.x_is_a.astype(bool)
s.loc[flip, "p_model"], s.loc[flip, "won"] = 1 - s.loc[flip, "p_model"], 1 - s.loc[flip, "won"]
s = s.drop(columns="x_is_a")
s = s[s.series_id.isin(set(rows[rows.venue == "polyus"].series_id))]
idx = pd.MultiIndex.from_arrays([s.series_id, s.cutoff])
idx0 = pd.MultiIndex.from_arrays([s.series_id, s.cutoff - pd.Timedelta(minutes=a.window)])
s["k"], s["u"] = kmid.reindex(idx).values, umid.reindex(idx).values
s["k0"], s["u0"] = kmid.reindex(idx0).values, umid.reindex(idx0).values
print(f"series on both venues (6 h): {len(s)}; with both 1-minute mids at the bet time: {s[['k','u']].notna().all(1).sum()}")

# ---- H24: monthly refits, scored Jul-Oct ------------------------------------------------
def fit(h, cols):
    X = np.column_stack([_logit(h[c]) for c in cols])
    return LogisticRegression(alpha=1e-6, fit_intercept=False).fit(X, h.won)

def pred(m, d, cols):
    return m.predict_proba(np.column_stack([_logit(d[c]) for c in cols]))[:, 1]

SPECS = {"model+Kalshi": ["p_model", "k"], "model+PolyUS": ["p_model", "u"], "model+Kalshi+PolyUS": ["p_model", "k", "u"],
         "Kalshi+PolyUS (no model)": ["k", "u"]}
b = s.dropna(subset=["k", "u"]).copy()
out = []
for mo in sorted(b.month.unique()):
    hist, cur = b[b.month < mo], b[b.month == mo].copy()
    if len(hist) < 150 or cur.empty:
        continue
    for name, cols in SPECS.items():
        cur[name] = pred(fit(hist, cols), cur, cols)
    out.append(cur)
e = pd.concat(out)
e = e[(e.start >= W0) & (e.start < W1)]
print(f"\nH24 scored series (Jul-Oct, blends fitted on earlier months): {len(e)}; months {sorted(e.month.unique())}")

def ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))

def ece(p, y, n=10):
    sym_p, sym_y = np.r_[p, 1 - p], np.r_[y, 1 - y]  # side-neutral
    bins = np.minimum((sym_p * n).astype(int), n - 1)
    return sum(abs(sym_p[bins == i].mean() - sym_y[bins == i].mean()) * (bins == i).mean() for i in range(n) if (bins == i).any())

ref = ll(e["model+Kalshi+PolyUS"].values, e.won.values)
for name in ["model", "k", "u"] + list(SPECS):
    p = e[{"model": "p_model"}.get(name, name)].values
    l = ll(p, e.won.values)
    d = l - ref
    print(f"  {name:28s} log loss {l.mean():.4f}  ECE {ece(p, e.won.values):.4f}  vs two-venue blend {d.mean():+.4f} (se {d.std() / np.sqrt(len(d)):.4f})")
m = fit(b[b.start < W1], SPECS["model+Kalshi+PolyUS"])
print("  two-venue blend weights on logits (fit on all data to Oct, for reading only): model, Kalshi, PolyUS =", np.round(m.coef_[0], 3))

# ---- bet candidates: each venue's all-in cost for each team ----------------------------
cost = {}
for x in rows.itertuples(index=False):
    xa = bool(x.x_is_a)
    if x.venue == "kalshi":
        cost[(x.series_id, "kalshi", xa)] = x.buy_cost
    else:
        cost[(x.series_id, "polyus", xa)] = x.buy_cost
        cost[(x.series_id, "polyus", not xa)] = x.buy_cost_no


def candidates(d, pk, pu):
    """d: series table with probability columns pk (used for Kalshi) and pu (for PolyUS), team a."""
    c = []
    for r in map(lambda z: pd.Series(z), d.to_dict("records")):
        for venue, pc in (("kalshi", pk), ("polyus", pu)):
            for bet_a in (True, False):
                cc = cost.get((r.series_id, venue, bet_a))
                if cc is None or not (0.02 < cc < 0.98):
                    continue
                p = r[pc] if bet_a else 1 - r[pc]
                own, oth = (r.k, r.u) if venue == "kalshi" else (r.u, r.k)
                own0, oth0 = (r.k0, r.u0) if venue == "kalshi" else (r.u0, r.k0)
                sg = 1 if bet_a else -1
                c.append(dict(series_id=r.series_id, month=r.month, league=r.league, venue=venue, bet_a=bet_a,
                              p=p, cost=cc, won=r.won if bet_a else 1 - r.won,
                              d_own=sg * (own - own0), d_oth=sg * (oth - oth0)))
    c = pd.DataFrame(c)
    c["edge"] = c.p - c.cost
    return c

def pick(c):
    c = c[(c.edge >= a.edge) & ~c.league.isin(MAJOR_LEAGUES)]
    return c.sort_values("edge", ascending=False).drop_duplicates("series_id")

def show(name, x):
    lo, hi = _roi_ci(x)
    print(f"  {name:52s} {len(x):4d} bets  ROI {_roi(x):+6.1%} [{lo:+.1%}, {hi:+.1%}]  units {(x.won - x.cost).sum():+6.2f}"
          f"  PolyUS share {(x.venue == 'polyus').mean():.0%}")

print("\nH24 returns (best execution, series with both 1-minute mids, Jul-Oct):")
show("own blends (Kalshi: model+Kalshi; PolyUS: model+PolyUS)", pick(candidates(e, "model+Kalshi", "model+PolyUS")))
show("two-venue blend for both venues", pick(candidates(e, "model+Kalshi+PolyUS", "model+Kalshi+PolyUS")))
show("  Kalshi only, two-venue blend", pick(candidates(e, "model+Kalshi+PolyUS", "model+Kalshi+PolyUS").query("venue=='kalshi'")))
show("  PolyUS only, two-venue blend", pick(candidates(e, "model+Kalshi+PolyUS", "model+Kalshi+PolyUS").query("venue=='polyus'")))

# ---- H25: H19 replicated exactly (own blends on build_rows mids), then the filter -------
r19 = []
for venue, g in rows.groupby("venue"):
    for mo in sorted(g.month.unique()):
        hist, cur = g[g.month < mo], g[g.month == mo].copy()
        if hist.series_id.nunique() < 150 or cur.empty:
            continue
        cur["p_blend"] = _blend(_fit_blend(hist), cur)
        r19.append(cur)
r19 = pd.concat(r19)
pa = r19.assign(pa=np.where(r19.x_is_a.astype(bool), r19.p_blend, 1 - r19.p_blend)).groupby(["series_id", "venue"]).pa.mean().unstack()
h = s[s.series_id.isin(pa.index)].copy()
h["pk"], h["pu"] = pa.reindex(h.series_id).kalshi.values, pa.reindex(h.series_id).polyus.values
h = h[(h.start >= W0) & (h.start < W1)].dropna(subset=["pk", "pu"])
c19 = candidates(h, "pk", "pu")
best = pick(c19)
print(f"\nH25 divergence filter on H19 best execution (window {a.window} min; series {len(h)}):")
show("H19 best execution (replicated)", best)
known = best.d_own.notna() & best.d_oth.notna()
flag = known & (best.d_own.abs() < 0.01) & (best.d_oth <= -0.03)
toward = known & (best.d_oth >= 0.03)
print(f"  mids known for {known.sum()} of {len(best)} bets")
show("flagged: own venue static, other moved against us", best[flag])
show("kept after the filter", best[~flag])
show("(report) other venue moved >= 3c toward us", best[toward])
show("(report) own venue moved against us >= 3c", best[known & (best.d_own <= -0.03)])
for v in ("kalshi", "polyus"):
    x = best[best.venue == v]
    print(f"   bets on {v}: {len(x)}, flagged {int(flag[best.venue == v].sum())}")
fb = pick(c19[~(c19.d_own.abs() < 0.01) | ~(c19.d_oth <= -0.03) | c19.d_own.isna() | c19.d_oth.isna()])
show("filter applied before choosing the venue (re-run)", fb)

# ---- diagnostics (not registered): where H19's edge comes from ---------------------------
print("\nDiagnostics (not registered):")
best = best.merge(h[["series_id", "k", "u", "cutoff"]], on="series_id")
fresh = best.k.notna() & best.u.notna()
show("H19 bets with both 1-minute mids at the bet time", best[fresh])
show("H19 bets missing a fresh mid on either venue", best[~fresh])
show("  ... Kalshi mid missing", best[best.k.isna()])
show("  ... PolyUS mid missing", best[best.u.isna()])
show("H19 bets on series in the H24 sample", best[best.series_id.isin(set(e.series_id))])
# Edge recomputed with the fresh 1-minute mid of the venue we buy on, H19 blend weights unchanged.
f = best[fresh].copy()
f["mid_side"] = np.where(f.venue == "kalshi", f.k, f.u)
f["mid_side"] = np.where(f.bet_a, f.mid_side, 1 - f.mid_side)
print(f"  for fresh-mid H19 bets: mean |p - fresh mid of our side| {np.abs(f.p - f.mid_side).mean():.3f}; mean all-in cost - fresh mid {np.mean(f.cost - f.mid_side):+.3f}")
# How old is the price behind each H19 bet? Last quote change before the cutoff, per venue.
def last_change(prices, mk, cols):
    p = prices.sort_values(["market", "ts"])
    chg = p.groupby("market")[cols].diff().abs().sum(axis=1) > 0
    return p[chg | (p.groupby("market").cumcount() == 0)][["market", "ts"]]
lk = last_change(kc, km, ["bid", "ask"]).merge(km[["series_id", "market"]], on="market")
lu = last_change(up, um, ["yes_ask", "no_ask"]).merge(um[["series_id", "market"]], on="market")
for v, L in (("kalshi", lk), ("polyus", lu)):
    x = best[best.venue == v][["series_id", "cutoff", "won", "cost", "venue"]].sort_values("cutoff")
    x = pd.merge_asof(x, L.sort_values("ts")[["series_id", "ts"]], left_on="cutoff", right_on="ts", by="series_id")
    x["age_h"] = (x.cutoff - x.ts).dt.total_seconds() / 3600
    for lo, hi in ((0, 1), (1, 6), (6, 1e9)):
        show(f"  bets on {v}, quote last changed {lo}-{hi if hi < 1e9 else 'inf'} h before", x[(x.age_h >= lo) & (x.age_h < hi)])
    show(f"  bets on {v}, no 1-minute history", x[x.age_h.isna()])
