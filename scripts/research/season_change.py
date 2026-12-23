"""Part M: validation of the season-change rules S1 (half-life) and S2 (kills tempo). Games only, no prices.

    python scripts/research/season_change.py s1 YEAR | s2
"""
import sys
import numpy as np, pandas as pd, lightgbm as lgb
from lolbot import live as L, season_monitor as M
from lolbot.gbm import _params, _predict, _weights, feature_frame, TRAIN_START
PROC = M.PROC; T = lambda s: pd.Timestamp(s, tz="UTC")
ll = lambda y, p: -(y * np.log(p) + (1 - y) * np.log(1 - p))


def ece(y, p):
    b = np.minimum((p * 10).astype(int), 9); return sum(abs((y - p)[b == k].sum()) for k in range(10)) / len(y)


if sys.argv[1] == "s1":
    yr = int(sys.argv[2]); d = pd.read_parquet(PROC / "game_features.parquet")
    for nm in L.LIVE_EXTRAS:
        ex = pd.read_parquet(PROC / f"extra_features_{nm}.parquet")
        d = d.drop(columns=[c for c in ex.columns if c != "gameid" and c in d.columns]).merge(ex, on="gameid", how="left")
    n = lgb.Booster(model_file=str(PROC / f"{L.LIVE_NAME}_model.txt")).num_trees(); out = []
    d = d[d.date >= T(TRAIN_START)]; X, diff = feature_frame(d); y = d.blue_win.astype(int)
    for m0 in pd.date_range(T(f"{yr}-02-01"), T(f"{yr}-06-01"), freq="MS"):
        tr, te = d.date < m0, (d.date >= m0) & (d.date < m0 + pd.offsets.MonthBegin(1)); r = {"day": d.date[te].dt.date.astype(str), "y": y[te]}
        for h in (0, 365):
            mdl = lgb.train({**_params(X), "num_threads": 5}, lgb.Dataset(X[tr], y[tr], weight=_weights(d.date[tr], m0, h)), num_boost_round=n)
            r[f"h{h}"] = _predict(mdl, X[te], diff, n)[1]
        out.append(pd.DataFrame(r))
    o = pd.concat(out); a, b = ll(o.y, o.h0), ll(o.y, o.h365); g = (a - b).groupby(o.day.values).agg(["sum", "size"]).to_numpy()
    c = np.random.default_rng(0).multinomial(len(g), np.full(len(g), 1 / len(g)), 4000); bs = (c @ g[:, 0]) / (c @ g[:, 1])
    print(f"S1 {yr}: {len(o)} games Feb-Jun, log loss equal weights {a.mean():.4f}, half-life 365 d {b.mean():.4f}; gain {(a - b).mean():+.4f} [{np.quantile(bs, .05):+.4f}, {np.quantile(bs, .95):+.4f}]; "
          f"ECE {ece(o.y.to_numpy(), o.h0.to_numpy()):.4f} -> {ece(o.y.to_numpy(), o.h365.to_numpy()):.4f}")
else:
    from lolbot.props import build_kills_frame, fit_kills, nb_logpmf
    g = fit_kills(build_kills_frame()); g = g[g.mu.notna()].sort_values("date").reset_index(drop=True)
    for yr in (2025, 2026):
        x = g[g.date.dt.year == yr].copy(); day = x.date.dt.floor("D")
        cum = x.groupby(day)[["total_kills", "mu"]].sum().cumsum().shift(1).fillna(0); n = x.groupby(day).size().cumsum().shift(1).fillna(0)
        f = 1 + (cum.total_kills / cum.mu.replace(0, np.nan) - 1).fillna(0) * n / (n + 200)
        x["mu2"] = x.mu * day.map(f); e = x[(x.date >= T(f"{yr}-02-01")) & (x.date < T(f"{yr}-07-01"))]
        a, b = nb_logpmf(e.total_kills, e.mu, e.r), nb_logpmf(e.total_kills, e.mu2, e.r)
        from lolbot.props import p_over
        E = []
        for mu in (e.mu, e.mu2):  # calibration of P(over) at three lines around the average
            y = np.concatenate([(e.total_kills > l).astype(float) for l in (24.5, 27.5, 30.5)]); E.append(ece(y, np.concatenate([p_over(l, mu, e.r) for l in (24.5, 27.5, 30.5)])))
        print(f"   over/under calibration error {E[0]:.4f} -> {E[1]:.4f}")
        print(f"S2 {yr}: {len(e)} games, actual/predicted kills in January {x[x.date < T(f'{yr}-02-01')].pipe(lambda z: z.total_kills.sum() / z.mu.sum()):.3f}; log-likelihood {a.mean():.4f} -> {b.mean():.4f} (gain {(b - a).mean():+.4f})")
