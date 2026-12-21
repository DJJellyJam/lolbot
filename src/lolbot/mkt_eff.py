"""H18: market efficiency by league as a blend variable (Kalshi).

e_L(month) = shrunk mean over earlier months of (market log loss - model log loss) per series
in league L: sum / (n + K), K = 200 series (prior 0 = no difference). Positive = the market
has been worse than the model there. Every row's e uses only months before its own.

Blend: logit p = a logit(mkt) + b logit(model) + c e logit(mkt) + d e logit(model)
(no intercept), fitted on earlier months like the base blend; compared with the base free
blend out of sample (log loss) and in the rolling bet test (ROI, CLV).

    python -m lolbot.mkt_eff [--model trprroster] [--lead 6]
Nothing here places orders.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from lolbot.backtest import _blend, _fit_blend, _logit, _roi, _roi_ci, build_rows, load_model, rolling_report
from lolbot.robustness import add_close, calib, kalshi_prices, oos_blend, poly_prices

K = 200


def _ll(y, p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def league_eff(rows: pd.DataFrame) -> pd.Series:
    one = rows.sort_values("x_is_a", ascending=False).drop_duplicates("series_id").copy()
    one["d"] = _ll(one["won"], one["p_mkt"]) - _ll(one["won"], one["p_model"])
    one["month"] = one["start"].dt.strftime("%Y-%m")
    agg = one.groupby(["league", "month"])["d"].agg(["sum", "count"]).reset_index().sort_values("month")
    e = {}
    for lg, g in agg.groupby("league"):
        cs, cn = g["sum"].cumsum().shift(1).fillna(0), g["count"].cumsum().shift(1).fillna(0)
        for mo, s, n in zip(g["month"], cs, cn):
            e[(lg, mo)] = s / (n + K)
    months = rows["start"].dt.strftime("%Y-%m")
    # a league with no row in this month still has its earlier history: carry forward
    allm = sorted(months.unique())
    out = []
    last = {}
    lut = {}
    for mo in allm:
        for lg in rows["league"].unique():
            if (lg, mo) in e:
                last[lg] = e[(lg, mo)]
            lut[(lg, mo)] = last.get(lg, 0.0)
    return pd.Series([lut[(l, m)] for l, m in zip(rows["league"], months)], index=rows.index)


class EffBlend:
    def __init__(self, lr):
        self.lr = lr
        self.coef_ = np.array([[lr.coef_[0][0], lr.coef_[0][1]]])


def _X(d):
    lm, lo = _logit(d["p_mkt"]), _logit(d["p_model"])
    e = d["e_league"].to_numpy()
    return np.c_[lm, lo, e * lm, e * lo]


def fit_eff(hist):
    one = hist.sort_values("x_is_a", ascending=False).drop_duplicates("series_id")
    return EffBlend(LogisticRegression(alpha=1e-6, fit_intercept=False).fit(_X(one), one["won"]))


def blend_eff(m, d):
    return m.lr.predict_proba(_X(d))[:, 1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="trprroster")
    ap.add_argument("--lead", type=float, default=6.0)
    a = ap.parse_args(argv)
    rows = build_rows(load_model(a.model), "2025-10-01", a.lead, 6.0)
    rows = rows[rows["venue"] == "kalshi"].copy()
    rows["e_league"] = league_eff(rows)
    # stability: per-league difference in 2026 H1 vs H2
    one = rows.sort_values("x_is_a", ascending=False).drop_duplicates("series_id").copy()
    one["d"] = _ll(one["won"], one["p_mkt"]) - _ll(one["won"], one["p_model"])
    one = one[one["start"] >= pd.Timestamp("2026-01-01", tz="UTC")]
    one["half"] = np.where(one["start"] < pd.Timestamp("2026-07-01", tz="UTC"), "H1", "H2")
    st = one.groupby(["league", "half"])["d"].agg(["mean", "count"]).unstack()
    st = st[(st[("count", "H1")] >= 40) & (st[("count", "H2")] >= 40)]
    w = np.minimum(st[("count", "H1")], st[("count", "H2")])
    corr = np.corrcoef(st[("mean", "H1")], st[("mean", "H2")])[0, 1]
    print(f"stability: {len(st)} leagues with >= 40 series in both halves of 2026; corr(H1, H2) of "
          f"(market - model) log loss = {corr:+.2f}")
    print((st.round(3)).sort_values(("mean", "H1"), ascending=False).to_string())
    print(f"\ne_league at bet time (2026 rows): mean {rows.loc[rows['start'] >= '2026-01-01', 'e_league'].mean():+.4f}, "
          f"sd {rows.loc[rows['start'] >= '2026-01-01', 'e_league'].std():.4f}")
    r26 = rows[rows["start"] >= pd.Timestamp("2026-01-01", tz="UTC")]
    print("\nout-of-sample blend (monthly refit on earlier months), Kalshi 2026:")
    for lab, fit, bl in (("base free blend", _fit_blend, _blend), ("blend + league efficiency", fit_eff, blend_eff)):
        o = oos_blend(r26, fit, bl).sort_values("x_is_a", ascending=False).drop_duplicates("series_id")
        print(f"  {lab:28s} {calib(o['won'], o['p_oos'])}")
    kp, pp = kalshi_prices(), poly_prices()
    for lab, fit, bl in (("base free blend", None, None), ("blend + league efficiency", fit_eff, blend_eff)):
        b = rolling_report(r26, 0.01, 0.0, fit_blend=fit, blend=bl, verbose=False)
        b = add_close(b, kp, pp)
        lo, hi = _roi_ci(b)
        x = b[b["close"].notna()]
        print(f"  rolling {lab:26s}: {len(b)} bets ROI {_roi(b):+.1%} [{lo:+.1%}, {hi:+.1%}]; CLV {x['clv_mid'].mean():+.4f} "
              f"(t {x['clv_mid'].mean() / (x['clv_mid'].std() / np.sqrt(len(x))):.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
