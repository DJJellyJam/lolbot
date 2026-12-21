"""H23 fix test: separate side-neutral Platt for regular-season vs playoff Bo5.
Gate: 2024-25 cross-fitted (fit 2024 -> score 2025, fit 2025 -> score 2024), Bo5 and all
series; then 2026 with the fit on 2024-25, vs the market (Kalshi 6h)."""
import numpy as np, pandas as pd
from lolbot.ratings import platt_fit, _logit
from lolbot.evaluate import scores
from lolbot.backtest import build_rows, load_model, MAJOR_LEAGUES

ll = lambda y, p: -(y * np.log(np.clip(p, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1 - 1e-6)))
s = pd.read_parquet("data/processed/trprroster_series_preds.parquet")
s = s[s["p_series_raw"].notna() & s["a_win"].notna() & s.best_of.isin([1, 3, 5])].copy()
s["yr"] = s.start.dt.year
s["po"] = s.playoffs.astype(bool)
INTL = {"MSI", "WLDs", "EWC", "FST", "EM", "KeSPA Cup", "AC", "AM", "Asia Master", "DCGI"}
s["intl"] = s.league.isin(INTL)

def apply(fit, tgt, split):
    """split: None (current: one Bo5 fit), 'stage' (regular vs playoffs)."""
    out = tgt["p_series_a"].copy() * np.nan
    for bo in (1, 3, 5):
        groups = [(fit.best_of == bo, tgt.best_of == bo)]
        if bo == 5 and split == "stage":
            groups = [((fit.best_of == 5) & (fit.po == v), (tgt.best_of == 5) & (tgt.po == v)) for v in (True, False)]
        for fm, tm in groups:
            lr = platt_fit(fit.loc[fm, "p_series_raw"], fit.loc[fm, "a_win"], side_neutral=True)
            out[tm] = lr.predict_proba(_logit(tgt.loc[tm, "p_series_raw"]).reshape(-1, 1))[:, 1]
    return out

res = {}
for split in (None, "stage"):
    parts = []
    for fy, ty in ((2024, 2025), (2025, 2024)):
        parts.append(apply(s[s.yr == fy], s[s.yr == ty], split))
    res[split] = pd.concat(parts)
cv = s[s.yr.isin([2024, 2025])]
print("2024-25 cross-fitted (paired):")
for name, m in (("all series", slice(None)), ("Bo5", cv.best_of == 5), ("Bo5 regular", (cv.best_of == 5) & ~cv.po),
                ("Bo5 playoffs", (cv.best_of == 5) & cv.po)):
    y = cv.loc[cv.index[m] if not isinstance(m, slice) else cv.index, "a_win"]
    a, b = res[None].loc[y.index], res["stage"].loc[y.index]
    d = ll(y, b) - ll(y, a)
    print(f"  {name:13s} n {len(y):5d} current {scores(y, a)}\n  {'':13s}         stage   {scores(y, b)}  diff {d.mean():+.4f} (se {d.std()/np.sqrt(len(d)):.4f})")

# 2026: fit on 2024-25
t = s[s.yr == 2026].copy()
fit = s[s.yr.isin([2024, 2025])]
t["p_cur"], t["p_stage"] = apply(fit, t, None), apply(fit, t, "stage")
m = (t.best_of == 5) & ~t.po
print(f"\n2026 regular-season Bo5 (n {m.sum()}): current {scores(t[m].a_win, t[m].p_cur)}  stage {scores(t[m].a_win, t[m].p_stage)}")
print(f"2026 all series: current {scores(t.a_win, t.p_cur)}  stage {scores(t.a_win, t.p_stage)}")
for nm, mm in (("intl", m & t.intl), ("domestic", m & ~t.intl)):
    print(f"  reg Bo5 {nm}: n {mm.sum()} current {ll(t[mm].a_win, t[mm].p_cur).mean():.4f} stage {ll(t[mm].a_win, t[mm].p_stage).mean():.4f}")
rows = build_rows(load_model("trprroster"), "2026-01-01", 6, 6)
k = rows[rows.venue == "kalshi"].sort_values("x_is_a", ascending=False).drop_duplicates("series_id").merge(
    t[["series_id", "po", "intl", "p_cur", "p_stage"]], on="series_id")
for nm, mm in (("reg Bo5 all", (k.best_of == 5) & ~k.po), ("reg Bo5 intl", (k.best_of == 5) & ~k.po & k.intl),
               ("reg Bo5 domestic", (k.best_of == 5) & ~k.po & ~k.intl)):
    g = k[mm]
    pa = lambda p: np.where(g.x_is_a, p, 1 - p)
    print(f"Kalshi 6h {nm:16s} n {len(g):3d} market {ll(g.won, g.p_mkt).mean():.4f}  model current {ll(g.won, pa(g.p_cur)).mean():.4f}  stage {ll(g.won, pa(g.p_stage)).mean():.4f}")
