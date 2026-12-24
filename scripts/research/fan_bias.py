"""M3: are popular teams or regions overpriced? Rules: docs/research_log.md, part P."""
import contextlib, io, sys
import numpy as np, pandas as pd
from lolbot.backtest import _logit, build_rows, load_model
from lolbot.gbm import INTERNATIONAL
from lolbot.season_report import fit
mt = pd.read_parquet("data/markets/matched.parquet"); S = pd.read_parquet("data/processed/series.parquet")
s = S.drop_duplicates("series_id").set_index("series_id"); yr = s["start"].dt.year
v = mt[(mt.venue == "polymarket") & mt.series_id.notna() & (mt.series_id.map(yr) == 2025)].drop_duplicates(["series_id"])
v = v.assign(lv=np.log1p(v.volume.astype(float)), a=v.series_id.map(s.team_a), b=v.series_id.map(s.team_b), t=v.series_id.map(s.start))
l = pd.concat([v[["a", "lv"]].set_axis(["team", "lv"], axis=1), v[["b", "lv"]].set_axis(["team", "lv"], axis=1)])
g = l.groupby("team").lv.agg(["mean", "size"]); pop = g.loc[g["size"] >= 3, "mean"]
home = pd.concat([S[["team_a", "league", "start"]].set_axis(["team", "league", "t"], axis=1), S[["team_b", "league", "start"]].set_axis(["team", "league", "t"], axis=1)])
home = home[~home.league.isin(INTERNATIONAL | {"EM", "AC", "CCWS", "DCGI", "WSCI", "ASI", "CT", "KeSPA Cup"}) & (home.t.dt.year == 2025)].groupby("team").league.agg(lambda x: x.value_counts().index[0])
print("teams with a popularity:", len(pop), "from", len(v), "series of 2025"); reg = pop.groupby(home.reindex(pop.index)).agg(["mean", "size"]); print(reg.round(2).T.to_string())
with contextlib.redirect_stdout(io.StringIO()): r = build_rows(load_model("trprroster"), "2026-01-01", 6, 6, 0.11)
r = r.sort_values("x_is_a", ascending=False).assign(o=r.venue.map({"kalshi": 0, "polyus": 1, "polymarket": 2})).sort_values(["o", "x_is_a"], ascending=[True, False]).drop_duplicates("series_id")
ta, tb = r.series_id.map(s.team_a), r.series_id.map(s.team_b); sg = np.where(r.x_is_a.astype(bool), 1, -1)
r["dp"], r["ra"], r["rb"] = sg * (ta.map(pop) - tb.map(pop)), ta.map(home), tb.map(home); r["dr"] = sg * (r.ra.map(reg["mean"]) - r.rb.map(reg["mean"]))
d = r[r.dp.notna()].copy(); i = d[d.league.isin(INTERNATIONAL) & (d.ra != d.rb) & d.dr.notna()].copy()
print("2026 series with both:", len(d), d.venue.value_counts().to_dict(), "| international, two regions:", len(i))
if len(sys.argv) > 1:
    rng = np.random.default_rng(1)
    def run(d, cols, name):
        X = np.c_[_logit(d.p_mkt), *[d[c] / d[c].std() for c in cols]]; y = d.won.to_numpy(float); b, _ = fit(X, y); k = pd.factorize(d.start.dt.date)[0]; ix = [np.flatnonzero(k == j) for j in range(k.max() + 1)]
        B = np.array([fit(X[q], y[q])[0] for q in (np.concatenate([ix[j] for j in rng.integers(0, len(ix), len(ix))]) for _ in range(2000))]); lo, hi = np.quantile(B, [.05, .95], 0)
        print(name, "n", len(d), "days", len(ix), " | ".join(f"{c}: {x:+.3f} [{a:+.3f}, {z:+.3f}]" for c, x, a, z in zip(["logit(price)", *cols], b, lo, hi)))
    run(d, ["dp"], "H45"); run(i, ["dp", "dr"], "H46") if len(i) >= 60 else print("H46: too few,", len(i))
