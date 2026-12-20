"""Robustness checks on the honest (previous-lineup) series backtest.

  clv         closing-line value of every rolling bet (price at start vs our entry)
  horserace   does our model predict where the Kalshi price goes? OLS of logit(price at
              start) on logit(price at L hours) and logit(model), L = 12, 6, 1
  breakdown   ROI by month, major/minor league, favourite/underdog, price bucket
  blend       out-of-sample calibration of the free blend vs a blend whose weights sum to 1
  integrity   minor-league bets where the price moved sharply against us before the start

Usage: python -m lolbot.robustness all --model gbmlast --lead 6
Nothing here places orders.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from lolbot.backtest import (MK, PROC, _blend, _fit_blend, _logit, _roi, _roi_ci, build_rows, kalshi_fee,
                             last_before, load_model, rolling_report)
from lolbot.evaluate import MAJOR_LEAGUES

POLY_SPREAD = 0.01


def _sig(x):
    return 1 / (1 + np.exp(-x))


def kalshi_prices() -> pd.DataFrame:
    c = pd.read_parquet(MK / "kalshi_candles.parquet").rename(columns={"ticker": "market"})
    c = c[c["bid"].notna() & c["ask"].notna() & (c["ask"] > 0) & (c["bid"] < 1)]
    c = c[["market", "ts", "bid", "ask"]].copy()
    c["mid"] = (c["bid"] + c["ask"]) / 2
    return c


def poly_prices() -> pd.DataFrame:
    pr = pd.read_parquet(MK / "poly_prices.parquet").rename(columns={"market_id": "market"})
    pr["market"] = pr["market"].astype(str)
    pr["ts"] = pr["ts"] + pd.to_timedelta(pr["resolution_s"].fillna(0), unit="s")
    return pr[["market", "ts", "price_0"]].dropna().rename(columns={"price_0": "mid"})


def price_at(prices: pd.DataFrame, keys: pd.DataFrame, hours_before: float, max_stale_h: float = 3.0) -> pd.Series:
    """Mid of `market` as of start - hours_before (strictly before), aligned to keys' index."""
    k = keys[["market", "start"]].copy()
    k["cutoff"] = k["start"] - pd.Timedelta(hours=hours_before)
    k["_i"] = np.arange(len(k))
    m = last_before(prices[["market", "ts", "mid"]], "market", k, pd.Timedelta(hours=max_stale_h))
    out = pd.Series(np.nan, index=keys.index)
    out.iloc[m["_i"].to_numpy()] = m["mid"].to_numpy()
    return out


# ----------------------------------------------------------------------------- blends

class SumOne:
    """logit p = w * logit(model) + (1 - w) * logit(market), w fitted by max likelihood."""

    def __init__(self, w):
        self.w = w
        self.coef_ = np.array([[1 - w, w]])


def fit_sum_one(hist: pd.DataFrame) -> SumOne:
    one = hist.sort_values("x_is_a", ascending=False).drop_duplicates("series_id")
    lm, lo, y = _logit(one["p_mkt"]), _logit(one["p_model"]), one["won"].to_numpy(float)

    def nll(w):
        p = np.clip(_sig(w * lo + (1 - w) * lm), 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return SumOne(minimize_scalar(nll, bounds=(0, 1), method="bounded").x)


def blend_sum_one(m: SumOne, d: pd.DataFrame) -> np.ndarray:
    return _sig(m.w * _logit(d["p_model"]) + (1 - m.w) * _logit(d["p_mkt"]))


def oos_blend(rows: pd.DataFrame, fit, blend) -> pd.DataFrame:
    """Each month's rows scored with a blend fitted on earlier months only."""
    out = []
    for venue, g in rows.groupby("venue"):
        g = g.assign(month=g["start"].dt.strftime("%Y-%m"))
        months = sorted(g["month"].unique())
        for i, mo in enumerate(months):
            hist, cur = g[g["month"] < mo], g[g["month"] == mo].copy()
            if i < 3 or hist["series_id"].nunique() < 150:
                continue
            mdl = fit(hist)
            cur["p_oos"] = blend(mdl, cur)
            cur["w_model"] = mdl.coef_[0][1]
            cur["w_market"] = mdl.coef_[0][0]
            out.append(cur)
    return pd.concat(out, ignore_index=True)


def calib(y, p) -> dict:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    # calibration slope/intercept: logistic regression of y on logit(p)
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(alpha=1e-9).fit(_logit(p).reshape(-1, 1), y)
    bins = pd.cut(p, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1])
    ece = (pd.DataFrame({"y": y, "p": p, "b": bins}).groupby("b", observed=True)
           .apply(lambda d: len(d) * abs(d["y"].mean() - d["p"].mean()), include_groups=False).sum() / len(y))
    return {"n": len(y), "logloss": round(ll, 4), "slope": round(float(lr.coef_[0][0]), 3),
            "intercept": round(float(lr.intercept_[0]), 3), "ece": round(float(ece), 4)}


# ----------------------------------------------------------------------------- reports

def add_close(bets: pd.DataFrame, kp: pd.DataFrame, pp: pd.DataFrame) -> pd.DataFrame:
    b = bets.copy()
    b["close"] = np.nan
    b["mid_1h"] = np.nan
    for venue, prices in (("kalshi", kp), ("polymarket", pp)):
        sel = b["venue"] == venue
        if not sel.any():
            continue
        sub = b[sel]
        c0 = price_at(prices, sub, 0.0)
        c1 = price_at(prices, sub, 1.0)
        flip = sub["side"] == 1
        b.loc[sel, "close"] = np.where(flip, 1 - c0, c0)
        b.loc[sel, "mid_1h"] = np.where(flip, 1 - c1, c1)
    b["clv_mid"] = b["close"] - b["mid"]          # did the price move our way?
    b["clv_cost"] = b["close"] - b["cost"]        # would we still have had value at the close?
    return b


def clv_report(b: pd.DataFrame) -> None:
    print("\n=== Closing-line value (close = last mid strictly before OE start, <=3h stale) ===")
    for venue, x in b.groupby("venue"):
        x = x[x["close"].notna()]
        print(f"{venue}: {len(x)} bets with a closing price; mean CLV vs entry mid {x['clv_mid'].mean():+.4f} "
              f"(positive {(x['clv_mid'] > 0).mean():.0%}, zero {(x['clv_mid'] == 0).mean():.0%}); "
              f"close minus all-in cost {x['clv_cost'].mean():+.4f} (positive {(x['clv_cost'] > 0).mean():.0%})")
        if len(x) > 30:
            hi = x["clv_mid"] > 0
            print(f"   ROI when CLV>0: {_roi(x[hi]):+.1%} ({hi.sum()})  CLV<=0: {_roi(x[~hi]):+.1%} ({(~hi).sum()})")
            se = x["clv_mid"].std() / np.sqrt(len(x))
            print(f"   mean CLV t-stat {x['clv_mid'].mean() / se:+.2f}")


def horse_race(rows_by_lead: dict, kp: pd.DataFrame) -> None:
    """One Kalshi market per series. Sample = series priced at every lead (and the 12h guard)."""
    import statsmodels.api as sm  # noqa: F401  (optional)


def horse_race_ols(rows12: pd.DataFrame, kp: pd.DataFrame, leads=(12, 6, 1)) -> pd.DataFrame:
    print("\n=== Horse race: logit(close) ~ a*logit(price at L) + b*logit(model) (+ const) ===")
    k = rows12[rows12["venue"] == "kalshi"].sort_values("market").drop_duplicates("series_id").copy()
    k["close"] = price_at(kp, k, 0.0)
    for L in leads:
        k[f"p{L}"] = price_at(kp, k, L)
    k = k.dropna(subset=["close"] + [f"p{L}" for L in leads])
    k = k[k["close"].between(0.02, 0.98)]
    out = []
    for L in leads:
        y = _logit(k["close"])
        X = np.c_[np.ones(len(k)), _logit(k[f"p{L}"]), _logit(k["p_model"])]
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        # HC1 robust standard errors
        XtX_inv = np.linalg.inv(X.T @ X)
        meat = (X * resid[:, None] ** 2).T @ X
        cov = XtX_inv @ meat @ XtX_inv * len(k) / (len(k) - X.shape[1])
        se = np.sqrt(np.diag(cov))
        # also: does the model predict the *move*? corr(model - price, close - price)
        move = k["close"] - k[f"p{L}"]
        gap = k["p_model"] - k[f"p{L}"]
        hit = np.mean(np.sign(move[move != 0]) == np.sign(gap[move != 0]))
        out.append({"lead_h": L, "n": len(k), "b_price": beta[1], "se_price": se[1], "b_model": beta[2],
                    "se_model": se[2], "t_model": beta[2] / se[2], "corr_gap_move": np.corrcoef(gap, move)[0, 1],
                    "move_dir_hit": hit, "mean_abs_move": move.abs().mean()})
    df = pd.DataFrame(out)
    print(df.round(4).to_string(index=False))
    return df


def bucket_report(b: pd.DataFrame, by: str) -> None:
    rows = []
    for key, x in b.groupby(by, observed=True):
        lo, hi = _roi_ci(x)
        rows.append({by: key, "bets": len(x), "roi": _roi(x), "ci_lo": lo, "ci_hi": hi,
                     "profit": (x["won"] - x["cost"]).sum(), "avg_cost": x["cost"].mean(),
                     "clv": x["clv_mid"].mean()})
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))


def breakdown(b: pd.DataFrame) -> None:
    b = b.copy()
    b["tier"] = np.where(b["league"].isin(MAJOR_LEAGUES), "major", "minor")
    b["fav"] = np.where(b["cost"] >= 0.5, "favourite", "underdog")
    b["bucket"] = pd.cut(b["cost"], [0, .2, .5, .8, 1.01], labels=["<20c", "20-50c", "50-80c", ">80c"])
    for venue, x in b.groupby("venue"):
        print(f"\n=== Breakdown: {venue} ({len(x)} bets, ROI {_roi(x):+.1%}, profit {(x['won'] - x['cost']).sum():+.1f} units) ===")
        for col in ("month", "tier", "fav", "bucket"):
            print(f"-- by {col}")
            bucket_report(x, col)
        print("-- by league (>=8 bets)")
        lg = x.groupby("league").filter(lambda d: len(d) >= 8)
        bucket_report(lg, "league")
        # concentration: profit share of the best months / leagues
        pm = x.groupby("month").apply(lambda d: (d["won"] - d["cost"]).sum(), include_groups=False).sort_values()
        pl = x.groupby("league").apply(lambda d: (d["won"] - d["cost"]).sum(), include_groups=False).sort_values()
        tot = (x["won"] - x["cost"]).sum()
        print(f"-- concentration: total profit {tot:+.1f}; without best month ({pm.index[-1]}) {tot - pm.iloc[-1]:+.1f}; "
              f"without best 2 months {tot - pm.iloc[-2:].sum():+.1f}; without best league ({pl.index[-1]}) "
              f"{tot - pl.iloc[-1]:+.1f}; without best 3 leagues {tot - pl.iloc[-3:].sum():+.1f}")
        x2 = x[x["cost"] >= 0.2]
        print(f"-- excluding longshots (<20c): {len(x2)} bets ROI {_roi(x2):+.1%} profit {(x2['won'] - x2['cost']).sum():+.1f}")


def blend_report(rows: pd.DataFrame) -> dict:
    print("\n=== Blend calibration, out of sample (each month fitted on earlier months) ===")
    free = oos_blend(rows, _fit_blend, _blend)
    s1 = oos_blend(rows, fit_sum_one, blend_sum_one)
    res = {}
    for venue in free["venue"].unique():
        f1 = free[free["venue"] == venue].sort_values("x_is_a", ascending=False).drop_duplicates("series_id")
        g1 = s1[s1["venue"] == venue].sort_values("x_is_a", ascending=False).drop_duplicates("series_id")
        print(f"{venue}: free blend weights (last month) market {f1['w_market'].iloc[-1]:.2f} model {f1['w_model'].iloc[-1]:.2f}; "
              f"sum-to-1 model weight {g1['w_model'].iloc[-1]:.2f}")
        for name, d, col in (("market", f1, "p_mkt"), ("model", f1, "p_model"), ("free blend", f1, "p_oos"),
                             ("sum-to-1 blend", g1, "p_oos")):
            print(f"   {name:15}", calib(d["won"], d[col]))
    for name, fit, bl in (("free", None, None), ("sum1", fit_sum_one, blend_sum_one)):
        bets = rolling_report(rows, POLY_SPREAD, 0.0, fit_blend=fit, blend=bl, verbose=False)
        for venue, x in bets.groupby("venue"):
            lo, hi = _roi_ci(x)
            print(f"   rolling bets with {name:4} blend, {venue}: {len(x)} bets ROI {_roi(x):+.1%} [{lo:+.1%}, {hi:+.1%}]")
        res[name] = bets
    return res


def integrity(b: pd.DataFrame, rows: pd.DataFrame, kp: pd.DataFrame, move_th=(0.05, 0.08, 0.10, 0.15)) -> None:
    print("\n=== Integrity / late-move check (Kalshi, bets placed at the lead) ===")
    k = b[(b["venue"] == "kalshi") & b["mid_1h"].notna()].copy()
    k["minor"] = ~k["league"].isin(MAJOR_LEAGUES)
    k["late_move"] = k["mid_1h"] - k["mid"]  # our side: negative = moved against us
    for th in move_th:
        f = k["minor"] & (k["late_move"] <= -th)
        print(f"  minor & moved >= {th:.2f} against us by 1h before start: {f.sum()} bets, ROI {_roi(k[f]):+.1%}; "
              f"other bets ROI {_roi(k[~f]):+.1%} ({(~f).sum()})")
    # A usable rule must decide with information available at bet time. Rule: wait, re-check
    # 1h before start, skip candidates whose price moved >= th against us, buy the rest at the
    # 1h ask. Compare with buying all candidates at the 1h ask.
    rk = rows[rows["venue"] == "kalshi"][["market", "start", "series_id"]].drop_duplicates("market")
    k = k.merge(rk[["market"]], on="market", how="inner")
    a1 = last_before(kp[["market", "ts", "ask"]], "market",
                     k[["market", "start"]].assign(cutoff=k["start"] - pd.Timedelta(hours=1), _i=np.arange(len(k))),
                     pd.Timedelta(hours=3))
    k["ask_1h"] = np.nan
    k.loc[k.index[a1["_i"].to_numpy()], "ask_1h"] = a1["ask"].to_numpy()
    k = k[k["ask_1h"].notna() & (k["ask_1h"] < 0.99)]
    k["cost_1h"] = k["ask_1h"] + kalshi_fee(k["ask_1h"].to_numpy())
    print(f"  wait-and-recheck rule ({len(k)} candidates with a 1h ask):")
    allc = k.assign(cost=k["cost_1h"])
    print(f"    buy every candidate at the 1h ask: ROI {_roi(allc):+.1%}")
    for th in move_th:
        keep = ~(k["minor"] & (k["late_move"] <= -th))
        x = allc[keep]
        print(f"    skip minor-league candidates that moved >= {th:.2f} against: {len(x)} bets ROI {_roi(x):+.1%}")
        keep2 = ~(k["late_move"] <= -th)
        x2 = allc[keep2]
        print(f"    skip ANY candidate that moved >= {th:.2f} against:          {len(x2)} bets ROI {_roi(x2):+.1%}")


def neutralize(model: str) -> str:
    """Write <model>N_series_preds.parquet: same raw series probabilities, side-neutral
    Platt (no game-1-blue intercept). Returns the new model name."""
    from lolbot.ratings import calibrate_series
    sp = pd.read_parquet(PROC / f"{model}_series_preds.parquet")
    out = calibrate_series(sp.drop(columns=["p_series_a"]), side_neutral=True)
    out.to_parquet(PROC / f"{model}N_series_preds.parquet", index=False)
    return f"{model}N"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["all", "clv", "horserace", "breakdown", "blend", "integrity", "neutralize"])
    ap.add_argument("--model", default="gbmlast")
    ap.add_argument("--lead", type=float, default=6.0)
    a = ap.parse_args(argv)
    if a.what == "neutralize":
        print("wrote", neutralize(a.model))
        return 0
    model = load_model(a.model)
    rows = build_rows(model, "2026-01-01", a.lead, 6.0)
    kp, pp = kalshi_prices(), poly_prices()
    bets = rolling_report(rows, POLY_SPREAD, 0.0, verbose=False)
    bets = add_close(bets, kp, pp)
    bets.to_parquet(PROC / f"robust_bets_{a.model}_{a.lead:g}h.parquet", index=False)
    for venue, x in bets.groupby("venue"):
        lo, hi = _roi_ci(x)
        print(f"{a.model} lead {a.lead}h {venue}: {len(x)} rolling bets ROI {_roi(x):+.1%} [{lo:+.1%}, {hi:+.1%}]")
    if a.what in ("all", "clv"):
        clv_report(bets)
    if a.what in ("all", "horserace"):
        rows12 = build_rows(model, "2026-01-01", 12.0, 6.0)
        horse_race_ols(rows12, kp)
    if a.what in ("all", "breakdown"):
        breakdown(bets)
    if a.what in ("all", "blend"):
        blend_report(rows)
    if a.what in ("all", "integrity"):
        integrity(bets, rows, kp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
