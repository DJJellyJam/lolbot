"""Part M: the one pre-registered horse race on prices before 2026 (international Polymarket, 2025)."""
import numpy as np, pandas as pd
from lolbot.backtest import build_rows, load_model
from lolbot.evaluate import MAJOR_LEAGUES
from lolbot.season_report import fit, logit
from lolbot import h42
r = build_rows(load_model("trprroster"), "2025-01-01", 6, 6); r = r[(r.venue == "polymarket") & (r.start < pd.Timestamp("2026-01-01", tz="UTC"))]
r = r.sort_values("x_is_a", ascending=False).drop_duplicates("series_id")
for n, d in (("all", r), ("minor", r[~r.league.isin(MAJOR_LEAGUES)]), ("major", r[r.league.isin(MAJOR_LEAGUES)])):
    if len(d) < 20:
        print(n, len(d), "series: too few"); continue
    X, y = np.c_[logit(d.p_mkt), logit(d.p_model)], d.won.to_numpy(float); w, se = fit(X, y)
    k = pd.factorize(d.start.dt.date)[0]; by = [np.flatnonzero(k == i) for i in range(k.max() + 1)]; g = np.random.default_rng(0); B = []
    for _ in range(1000):
        i = np.concatenate([by[j] for j in g.integers(len(by), size=len(by))])
        try: B.append(fit(X[i], y[i])[0])
        except np.linalg.LinAlgError: pass
    lo, hi = np.quantile(B, [.05, .95], axis=0); ll = lambda p: -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)); c = lambda p: np.clip(p, .01, .99)
    print(f"{n}: {len(d)} series {d.start.min():%Y-%m-%d} to {d.start.max():%Y-%m-%d}, {len(by)} days; weight on price {w[0]:.2f} [{lo[0]:.2f}, {hi[0]:.2f}], on model {w[1]:.2f} (SE {se[1]:.2f}) [{lo[1]:.2f}, {hi[1]:.2f}]; log loss price {ll(c(d.p_mkt)):.4f}, model {ll(c(d.p_model)):.4f}")
    if n == "all": print("   leagues:", d.league.value_counts().head(8).to_dict())
