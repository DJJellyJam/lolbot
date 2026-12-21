"""H23 diagnostics: regular-season Bo5 (adopted trprroster series predictions)."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from lolbot.backtest import build_rows, load_model
from lolbot.ratings import _logit

P = "data/processed/"
ll = lambda y, p: -(y * np.log(np.clip(p, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1 - 1e-6)))
s = pd.read_parquet(P + "trprroster_series_preds.parquet")
s = s[s["p_series_a"].notna() & s["a_win"].notna()]
s["yr"] = s["start"].dt.year
s["stage"] = np.where(s["playoffs"].astype(bool), "playoffs", "regular")
print("Bo5 series by year and stage:")
print(s[s.best_of == 5].groupby(["yr", "stage"]).size().unstack())

def slope(d, col="p_series_raw"):
    x = _logit(d[col]).reshape(-1, 1); y = d["a_win"].to_numpy(float)
    return LogisticRegression(alpha=1e-6, fit_intercept=False).fit(np.r_[x, -x], np.r_[y, 1 - y]).coef_[0][0]

print("\nCalibration slope of the raw series prob (side-neutral) by best-of and stage:")
for (yr_lo, yr_hi) in ((2024, 2025), (2026, 2026)):
    for bo in (3, 5):
        for st in ("regular", "playoffs"):
            d = s[(s.best_of == bo) & (s.stage == st) & s.yr.between(yr_lo, yr_hi)]
            if len(d) > 30:
                print(f"  {yr_lo}-{yr_hi} Bo{bo} {st:8s} n {len(d):5d} raw slope {slope(d):.2f}  calibrated slope {slope(d, 'p_series_a'):.2f}  "
                      f"ll {ll(d.a_win, d.p_series_a).mean():.4f}  mean|p-.5| {np.abs(d.p_series_a - .5).mean():.3f}")

# Game-level calibration within Bo5 (first game prob vs game-1 result is in p_game_a)
print("\n2026 regular-season Bo5 by league (model only):")
d = s[(s.best_of == 5) & (s.stage == "regular") & (s.yr == 2026)]
print(d.groupby("league").agg(n=("a_win", "size"), ll=("p_series_a", lambda p: ll(d.loc[p.index, "a_win"], p).mean())).sort_values("n", ascending=False).head(15).round(4).to_string())

# vs market, Kalshi 6h
rows = build_rows(load_model("trprroster"), "2026-01-01", 6, 6)
k = rows[rows.venue == "kalshi"].sort_values("x_is_a", ascending=False).drop_duplicates("series_id")
k = k.merge(s[["series_id", "stage", "playoffs"]], on="series_id")
print("\nKalshi 6h, model vs market by best-of and stage:")
for (bo, st), g in k.groupby(["best_of", "stage"]):
    print(f"  Bo{bo} {st:8s} n {len(g):4d} market {ll(g.won, g.p_mkt).mean():.4f} model {ll(g.won, g.p_model).mean():.4f}")
g = k[(k.best_of == 5) & (k.stage == "regular")]
print("\nKalshi 6h regular-season Bo5 by league:")
print(g.groupby("league").apply(lambda x: pd.Series({"n": len(x), "market": ll(x.won, x.p_mkt).mean(), "model": ll(x.won, x.p_model).mean(),
      "model_conf": np.abs(x.p_model - .5).mean(), "mkt_conf": np.abs(x.p_mkt - .5).mean()}), include_groups=False).sort_values("n", ascending=False).round(4).to_string())
# Over/underconfidence: regress outcome on logit market and logit model
X = np.c_[_logit(g.p_mkt), _logit(g.p_model)]
lr = LogisticRegression(alpha=1e-6, fit_intercept=False).fit(np.r_[X, -X], np.r_[g.won, 1 - g.won])
print("blend weights market/model on regular-season Bo5:", lr.coef_.round(2), "; model slope alone", round(slope(g.rename(columns={"won": "a_win"}).assign(p_series_raw=g.p_model)), 2))
