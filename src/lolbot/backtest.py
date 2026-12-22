"""Backtest model probabilities against historical Kalshi / Polymarket prices.

For every market matched to an OE series (lolbot.matching) in the test window:
  * pre-match price = last price strictly before the OE series start (minus --lead),
    and no older than --max-stale hours;
  * Kalshi uses real yes bid/ask (buy at ask, plus Kalshi's taker fee);
  * Polymarket history has only a mid/last price, so buying costs price + --poly-spread.
  * Polymarket US ("polyus") history has the YES and NO asks; buying costs the ask plus the
    taker fee 0.11 * p * (1 - p) (lolbot.polyus.taker_fee).

Reports:
  1. Accuracy of market vs model on the same series (log loss, Brier).
  2. Whether the model adds information beyond the market: a logistic blend of
     logit(market) and logit(model) fitted on the first half of the window and
     scored on the second half.
  3. A flat-stake betting simulation for several edge thresholds.

This is research only: it never places orders.

Usage:
    python -m lolbot.backtest [--model elo] [--start 2026-01-01]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from lolbot.evaluate import MAJOR_LEAGUES, scores

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
MK = ROOT / "data" / "markets"

KALSHI_FEE_RATE = 0.07  # taker fee = ceil_to_cent(0.07 * P * (1-P)) per $1 contract


def kalshi_fee(p: np.ndarray, contracts: int | None = 1) -> np.ndarray:
    """Kalshi taker fee per contract, 0.07 x P x (1 - P) plus rounding.
    contracts=None: the documented fee for a direct member (account opened on Kalshi itself),
    rounded up only to $0.000001 with balances kept to $0.0001 (docs.kalshi.com fee_rounding,
    read 2026-12-22). contracts=C: rounded up to the cent once per order of C contracts (the rule
    for accounts through a broker). C = 1, the default, is the conservative bound used in every
    published result and in live picks; it is about 0.4c per contract too high for a direct member."""
    if contracts is None:
        return np.ceil(KALSHI_FEE_RATE * p * (1 - p) * 1e6 - 1e-6) / 1e6
    return np.ceil(KALSHI_FEE_RATE * contracts * p * (1 - p) * 100 - 1e-9) / 100 / contracts


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def load_model(model: str) -> pd.DataFrame:
    if model == "elo":
        sp = pd.read_parquet(PROC / "elo_series_preds.parquet")
        return sp[["series_id", "start", "league", "best_of", "team_a", "a_win", "p_series_a"]]
    path = PROC / f"{model}_series_preds.parquet"
    sp = pd.read_parquet(path)
    return sp[["series_id", "start", "league", "best_of", "team_a", "a_win", "p_series_a"]]


def last_before(prices: pd.DataFrame, key: str, cutoffs: pd.DataFrame, max_stale: pd.Timedelta) -> pd.DataFrame:
    """For each (key, cutoff) row, the last price row with ts < cutoff."""
    p = prices.sort_values("ts")
    c = cutoffs.sort_values("cutoff")
    m = pd.merge_asof(c, p, left_on="cutoff", right_on="ts", by=key,
                      direction="backward", allow_exact_matches=False)
    m["stale_h"] = (m["cutoff"] - m["ts"]).dt.total_seconds() / 3600
    return m[m["stale_h"] <= max_stale.total_seconds() / 3600]


def _last_game_before_series() -> pd.Series:
    """For each series, the latest start of any game either team played before it."""
    g = pd.read_parquet(PROC / "games.parquet", columns=["date", "series_id", "blue_key", "red_key"])
    tg = pd.concat([g[["date", "series_id", "blue_key"]].rename(columns={"blue_key": "team"}),
                    g[["date", "series_id", "red_key"]].rename(columns={"red_key": "team"})])
    first = tg.groupby(["series_id", "team"])["date"].min().rename("s_start").reset_index()
    tg = tg.sort_values("date")
    first = first.sort_values("s_start")
    m = pd.merge_asof(first, tg.rename(columns={"series_id": "other"}), left_on="s_start",
                      right_on="date", by="team", direction="backward", allow_exact_matches=False)
    m = m[m["other"] != m["series_id"]]
    return m.groupby("series_id")["date"].max()


def build_rows(model: pd.DataFrame, start: str, lead_h: float, max_stale_h: float,
               polyus_theta: float | None = None) -> pd.DataFrame:
    mt = pd.read_parquet(MK / "matched.parquet")
    mt = mt[mt["series_id"].notna() & ~mt["ambiguous"].fillna(True).astype(bool)]
    mt = mt.merge(model, on="series_id", how="inner")
    mt = mt[mt["start"] >= pd.Timestamp(start, tz="UTC")]
    mt["p_model"] = np.where(mt["x_is_a"].astype(bool), mt["p_series_a"], 1 - mt["p_series_a"])
    mt["won"] = np.where(mt["x_is_a"].astype(bool), mt["a_win"], 1 - mt["a_win"])
    mt["cutoff"] = mt["start"] - pd.Timedelta(hours=lead_h)
    if lead_h > 0:
        # Betting `lead_h` hours early: the model's inputs include every game before the
        # series, so drop series where either team played between the bet and the start.
        last = _last_game_before_series()
        lg = mt["series_id"].map(last)
        n0 = mt["series_id"].nunique()
        mt = mt[~(lg >= mt["cutoff"]).fillna(False)]
        print(f"lead {lead_h}h: dropped {n0 - mt['series_id'].nunique()} of {n0} series "
              f"where a team played between the bet and the match")
    stale = pd.Timedelta(hours=max_stale_h)
    out = []

    k = mt[mt["venue"] == "kalshi"]  # series winner markets only (maps are "kalshi_map")
    if len(k) and (MK / "kalshi_candles.parquet").exists():
        c = pd.read_parquet(MK / "kalshi_candles.parquet").rename(columns={"ticker": "market"})
        c = c[c["bid"].notna() & c["ask"].notna() & (c["ask"] > 0) & (c["bid"] < 1)]
        kp = last_before(c[["market", "ts", "bid", "ask"]], "market", k, stale)
        kp["p_mkt"] = (kp["bid"] + kp["ask"]) / 2
        kp["buy_cost"] = kp["ask"] + kalshi_fee(kp["ask"].values)
        kp["spread"] = kp["ask"] - kp["bid"]
        out.append(kp)

    p = mt[mt["venue"] == "polymarket"]
    if len(p) and (MK / "poly_prices.parquet").exists():
        pr = pd.read_parquet(MK / "poly_prices.parquet").rename(columns={"market_id": "market"})
        pr["market"] = pr["market"].astype(str)
        # A Polymarket point is a bucket of resolution_s seconds; its price may reflect
        # trading up to the bucket's END. Use the end time so no bucket overlaps the match.
        pr["ts"] = pr["ts"] + pd.to_timedelta(pr["resolution_s"].fillna(0), unit="s")
        pp = last_before(pr[["market", "ts", "price_0"]].dropna(), "market", p, stale)
        pp["p_mkt"] = pp["price_0"]
        pp["bid"], pp["ask"], pp["spread"] = np.nan, np.nan, np.nan
        out.append(pp)
    u = mt[mt["venue"] == "polyus"]
    if len(u) and (MK / "polyus_prices.parquet").exists():
        from lolbot.polyus import taker_fee
        pr = pd.read_parquet(MK / "polyus_prices.parquet")
        pr = pr[(pr["yes_ask"] > 0) & (pr["yes_ask"] < 1) & (pr["no_ask"] > 0) & (pr["no_ask"] < 1)
                & (pr["yes_ask"] + pr["no_ask"] - 1 <= 0.15)]  # empty-book quotes are not prices
        up = last_before(pr[["market", "ts", "yes_ask", "no_ask"]], "market", u, stale)
        up["ask"], up["bid"] = up["yes_ask"], 1 - up["no_ask"]
        up["p_mkt"] = (up["ask"] + up["bid"]) / 2
        up["spread"] = up["ask"] - up["bid"]
        up["buy_cost"] = up["yes_ask"] + taker_fee(up["yes_ask"], polyus_theta)
        up["buy_cost_no"] = up["no_ask"] + taker_fee(up["no_ask"], polyus_theta)
        out.append(up)
    if not out:
        return pd.DataFrame()
    rows = pd.concat(out, ignore_index=True)
    rows = rows[(rows["p_mkt"] > 0.01) & (rows["p_mkt"] < 0.99)]
    return rows


def build_map_rows(game_model: str, start: str, lead_h: float, max_stale_h: float) -> pd.DataFrame:
    """Kalshi per-map markets priced against the game-level model.

    Each row is one team's YES market for game N of a series. The price cutoff is
    the OE start of game N minus `lead_h`. For game N >= 2 the price must also be
    stamped AFTER game N-1 ended: the model already knows game N-1's result, so an
    older price would let it see the future relative to the market.
    """
    mt = pd.read_parquet(MK / "matched.parquet")
    mt = mt[(mt["venue"] == "kalshi_map") & mt["series_id"].notna()
            & ~mt["ambiguous"].fillna(True).astype(bool)]
    gp = pd.read_parquet(PROC / f"{game_model}_game_preds.parquet")
    games = pd.read_parquet(PROC / "games.parquet", columns=["gameid", "series_id", "game", "date",
                                                             "gamelength", "league"])
    games = games.sort_values(["series_id", "game"])
    games["prev_end"] = (games.groupby("series_id")["date"].shift(1)
                         + pd.to_timedelta(games.groupby("series_id")["gamelength"].shift(1), unit="s"))
    gp = gp.merge(games[["gameid", "prev_end"]], on="gameid")
    mt = mt.merge(gp[["series_id", "game", "gameid", "date", "blue_key", "blue_win", "p_blue", "prev_end"]]
                  .rename(columns={"game": "game_num"}), on=["series_id", "game_num"], how="inner")
    mt = mt[mt["date"] >= pd.Timestamp(start, tz="UTC")]
    is_blue = mt["oe_team_key"] == mt["blue_key"]
    mt["p_model"] = np.where(is_blue, mt["p_blue"], 1 - mt["p_blue"])
    mt["won"] = np.where(is_blue, mt["blue_win"], 1 - mt["blue_win"]).astype(float)
    mt["start"] = mt["date"]
    mt["league"] = mt["oe_league"]
    mt["x_is_a"] = is_blue            # one row per game for scoring: the blue team's market
    mt["cutoff"] = mt["date"] - pd.Timedelta(hours=lead_h)
    if lead_h > 0:  # same guard as series markets: no games by either team in between
        last = mt["series_id"].map(_last_game_before_series())
        mt = mt[~(last >= mt["cutoff"]).fillna(False)]
    c = pd.read_parquet(MK / "kalshi_candles.parquet").rename(columns={"ticker": "market"})
    c = c[c["bid"].notna() & c["ask"].notna() & (c["ask"] > 0) & (c["bid"] < 1)]
    kp = last_before(c[["market", "ts", "bid", "ask"]], "market", mt, pd.Timedelta(hours=max_stale_h))
    ok = kp["prev_end"].isna() | (kp["ts"] - pd.Timedelta(hours=1) >= kp["prev_end"])  # candle START after prev game
    dropped = (~ok).sum()
    kp = kp[ok].copy()
    kp["p_mkt"] = (kp["bid"] + kp["ask"]) / 2
    kp["buy_cost"] = kp["ask"] + kalshi_fee(kp["ask"].values)
    kp["spread"] = kp["ask"] - kp["bid"]
    # Selection/dedup is per bet unit: here that is one game, not one series.
    kp["series_id"] = kp["gameid"]
    kp["venue"] = "kalshi_map"
    kp = kp[(kp["p_mkt"] > 0.01) & (kp["p_mkt"] < 0.99)]
    print(f"map rows: {len(kp)} priced ({kp['game_num'].value_counts().sort_index().to_dict()} by game); "
          f"{dropped} dropped because the last price predates the previous game's end")
    return kp


def accuracy_report(rows: pd.DataFrame) -> None:
    for venue, g in rows.groupby("venue"):
        # One row per series per venue for scoring (Kalshi lists both teams).
        g1 = g.sort_values("x_is_a", ascending=False).drop_duplicates("series_id")
        print(f"\n--- {venue}: {len(g1)} series with a pre-match price "
              f"(median staleness {g1['stale_h'].median():.2f}h) ---")
        print("  market ", scores(g1["won"], g1["p_mkt"]))
        print("  model  ", scores(g1["won"], g1["p_model"]))
        maj = g1[g1["league"].isin(MAJOR_LEAGUES)]
        if len(maj) > 30:
            print("  major leagues: market", scores(maj["won"], maj["p_mkt"]))
            print("                 model ", scores(maj["won"], maj["p_model"]))
        # Does the model add information? Fit blend on first half, score on second.
        g1 = g1.sort_values("start")
        half = len(g1) // 2
        if half > 50:
            tr, te = g1.iloc[:half], g1.iloc[half:]
            X = lambda d: np.c_[_logit(d["p_mkt"]), _logit(d["p_model"])]
            lr = LogisticRegression(alpha=1e-6).fit(X(tr), tr["won"])
            pb = lr.predict_proba(X(te))[:, 1]
            print(f"  blend fit on 1st half: weights market={lr.coef_[0][0]:.2f} model={lr.coef_[0][1]:.2f}")
            print("  2nd half market ", scores(te["won"], te["p_mkt"]))
            print("  2nd half blend  ", scores(te["won"], pb))


def make_bets(rows: pd.DataFrame, poly_spread: float, poly_fee: float,
              prob_col: str = "p_model") -> pd.DataFrame:
    """Every buyable side with its cost and our probability; edge = p - cost."""
    bets = []
    has_mkt = "market" in rows.columns
    for r in rows.itertuples(index=False):
        p = getattr(r, prob_col)
        m = r.market if has_mkt else None
        if r.venue == "polyus":
            # Polymarket US: buy YES (team 0) at the YES ask or NO (team 1) at the NO ask, + fee.
            bets.append((r.venue, r.series_id, r.start, r.league, p, r.buy_cost, r.won, m, 0, r.p_mkt))
            bets.append((r.venue, r.series_id, r.start, r.league, 1 - p, r.buy_cost_no, 1 - r.won, m, 1, 1 - r.p_mkt))
        elif r.venue.startswith("kalshi"):
            # Each Kalshi row is one buyable contract (a team's YES, or for totals the
            # YES or NO side) with its own cost.
            bets.append((r.venue, r.series_id, r.start, r.league, p, r.buy_cost, r.won, m, 0, r.p_mkt))
        else:
            # Polymarket: either outcome can be bought.
            c0 = r.p_mkt + poly_spread + poly_fee
            c1 = (1 - r.p_mkt) + poly_spread + poly_fee
            bets.append((r.venue, r.series_id, r.start, r.league, p, c0, r.won, m, 0, r.p_mkt))
            bets.append((r.venue, r.series_id, r.start, r.league, 1 - p, c1, 1 - r.won, m, 1, 1 - r.p_mkt))
    b = pd.DataFrame(bets, columns=["venue", "series_id", "start", "league", "p", "cost", "won",
                                    "market", "side", "mid"])
    b["edge"] = b["p"] - b["cost"]
    return b


def _select(b: pd.DataFrame, th: float) -> pd.DataFrame:
    """Bets with edge >= th, at most one per series (the largest edge)."""
    return b[b["edge"] >= th].sort_values("edge", ascending=False).drop_duplicates("series_id")


def _roi(x: pd.DataFrame) -> float:
    return (x["won"] - x["cost"]).sum() / x["cost"].sum() if len(x) else float("nan")


def _roi_ci(x: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    if len(x) < 10:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    won, cost = x["won"].to_numpy(float), x["cost"].to_numpy(float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    rois = (won[idx] - cost[idx]).sum(1) / cost[idx].sum(1)
    return float(np.quantile(rois, 0.05)), float(np.quantile(rois, 0.95))


THRESHOLDS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20)


def walk_forward_report(rows: pd.DataFrame, poly_spread: float, poly_fee: float,
                        min_bets: int = 50) -> None:
    """Honest test: blend and threshold are chosen on the first half only."""
    print("\n=== Walk-forward: fit on 1st half of the window, bet on 2nd half only ===")
    for venue, g in rows.groupby("venue"):
        g = g.copy()
        split = g["start"].sort_values().iloc[len(g) // 2]
        h1, h2 = g[g["start"] < split], g[g["start"] >= split]
        one = h1.sort_values("x_is_a", ascending=False).drop_duplicates("series_id")
        if len(one) < 100 or len(h2) < 50:
            print(f"{venue}: not enough data")
            continue
        # Antisymmetric blend (no intercept) so P(A) + P(B) = 1.
        X = lambda d: np.c_[_logit(d["p_mkt"]), _logit(d["p_model"])]
        lr = LogisticRegression(alpha=1e-6, fit_intercept=False).fit(X(one), one["won"])
        g["p_blend"] = lr.predict_proba(X(g))[:, 1]
        print(f"\n{venue}: split at {split:%Y-%m-%d}; blend weights market={lr.coef_[0][0]:.2f} "
              f"model={lr.coef_[0][1]:.2f} (fit on {len(one)} series)")
        for col in ("p_model", "p_blend"):
            b = make_bets(g, poly_spread, poly_fee, col)
            b1, b2 = b[b["start"] < split], b[b["start"] >= split]
            best_th, best_roi = None, -np.inf
            for th in THRESHOLDS:
                x = _select(b1, th)
                if len(x) >= min_bets and _roi(x) > best_roi:
                    best_th, best_roi = th, _roi(x)
            if best_th is None:
                print(f"  {col}: no threshold with >= {min_bets} bets in 1st half")
                continue
            x2 = _select(b2, best_th)
            lo, hi = _roi_ci(x2)
            print(f"  {col:8} threshold chosen on 1st half: edge>={best_th:.2f} "
                  f"(1st-half ROI {best_roi:+.1%}) -> 2nd half: {len(x2)} bets, "
                  f"ROI {_roi(x2):+.1%}  [90% CI {lo:+.1%} .. {hi:+.1%}], "
                  f"avg price {x2['cost'].mean():.3f}")


def _fit_blend(hist: pd.DataFrame) -> LogisticRegression:
    one = hist.sort_values("x_is_a", ascending=False).drop_duplicates("series_id")
    X = np.c_[_logit(one["p_mkt"]), _logit(one["p_model"])]
    return LogisticRegression(alpha=1e-6, fit_intercept=False).fit(X, one["won"])


def _blend(lr, d: pd.DataFrame) -> np.ndarray:
    return lr.predict_proba(np.c_[_logit(d["p_mkt"]), _logit(d["p_model"])])[:, 1]


def rolling_report(rows: pd.DataFrame, poly_spread: float, poly_fee: float,
                   min_months: int = 3, min_bets: int = 40, kelly_frac: float = 0.25,
                   kelly_cap: float = 0.05, fit_blend=None, blend=None,
                   verbose: bool = True) -> pd.DataFrame:
    """Monthly walk-forward: each month's blend, threshold and league filter are chosen
    from earlier months only; bets are placed only in that month."""
    fit_blend, blend = fit_blend or _fit_blend, blend or _blend
    if verbose:
        print("\n=== Rolling monthly walk-forward (all choices from earlier months only) ===")
    all_bets = []
    for venue, g in rows.groupby("venue"):
        g = g.copy()
        g["month"] = g["start"].dt.strftime("%Y-%m")
        months = sorted(g["month"].unique())
        for i, mo in enumerate(months):
            if i < min_months:
                continue
            hist, cur = g[g["month"] < mo], g[g["month"] == mo].copy()
            if hist["series_id"].nunique() < 150 or cur.empty:
                continue
            lr = fit_blend(hist)
            hist = hist.assign(p_blend=blend(lr, hist))
            cur["p_blend"] = blend(lr, cur)
            hb = make_bets(hist, poly_spread, poly_fee, "p_blend")
            hb["minor"] = ~hb["league"].isin(MAJOR_LEAGUES)
            best = None
            for scope in ("all", "minor"):
                pool = hb if scope == "all" else hb[hb["minor"]]
                for th in THRESHOLDS:
                    x = _select(pool, th)
                    if len(x) >= min_bets and (best is None or _roi(x) > best[2]):
                        best = (scope, th, _roi(x))
            if best is None:
                continue
            scope, th, _ = best
            cb = make_bets(cur, poly_spread, poly_fee, "p_blend")
            if scope == "minor":
                cb = cb[~cb["league"].isin(MAJOR_LEAGUES)]
            x = _select(cb, th).assign(month=mo, scope=scope, threshold=th)
            all_bets.append(x)
    if not all_bets:
        print("not enough history")
        return pd.DataFrame()
    b = pd.concat(all_bets, ignore_index=True).sort_values("start")
    if not verbose:
        return b
    for venue, x in b.groupby("venue"):
        lo, hi = _roi_ci(x)
        print(f"\n{venue}: {len(x)} bets over {x['month'].nunique()} months, flat-stake ROI "
              f"{_roi(x):+.1%} [90% CI {lo:+.1%} .. {hi:+.1%}], win {x['won'].mean():.1%}, "
              f"avg price {x['cost'].mean():.3f}")
        per = x.groupby("month").apply(lambda d: pd.Series({
            "bets": len(d), "roi": _roi(d), "scope": d["scope"].iloc[0],
            "threshold": d["threshold"].iloc[0]}), include_groups=False)
        print(per.assign(roi=lambda d: (d["roi"] * 100).round(1)).to_string())
        # Bankroll with fractional Kelly: f* = (p - c) / (1 - c) for a $1 binary contract.
        bank, peak, mdd = 1.0, 1.0, 0.0
        for r in x.itertuples(index=False):
            f = min(kelly_cap, max(0.0, kelly_frac * (r.p - r.cost) / (1 - r.cost)))
            stake = bank * f
            bank += stake * ((1.0 / r.cost) - 1) if r.won else -stake
            peak, mdd = max(peak, bank), max(mdd, 1 - bank / peak)
        print(f"  {kelly_frac:.2f}-Kelly (cap {kelly_cap:.0%}/bet): bankroll x{bank:.2f}, "
              f"max drawdown {mdd:.0%}")
    return b


def betting_report(rows: pd.DataFrame, poly_spread: float, poly_fee: float) -> None:
    print("\n=== Flat-stake betting simulation (1 contract = $1 payout per bet) ===")
    print("Kalshi: buy at ask + fee. Polymarket: buy at price + "
          f"{poly_spread:.3f} (assumed half-spread) + {poly_fee:.3f} fee.")
    print("NOTE: thresholds here are not chosen out-of-sample; see walk-forward below.")
    b = make_bets(rows, poly_spread, poly_fee)
    for venue, g in b.groupby("venue"):
        print(f"\n{venue}:")
        print(f"  {'edge>=':>7} {'bets':>6} {'win%':>6} {'avg cost':>9} {'profit':>8} {'ROI':>7} {'ROI 1st half':>13} {'ROI 2nd half':>13}")
        mid = g["start"].sort_values().iloc[len(g) // 2] if len(g) else None
        for th in THRESHOLDS:
            x = _select(g, th)
            if not len(x):
                continue
            prof = (x["won"] - x["cost"]).sum()
            roi = _roi(x)
            r1, r2 = _roi(x[x["start"] < mid]), _roi(x[x["start"] >= mid])
            print(f"  {th:>7.2f} {len(x):>6} {x['won'].mean():>6.1%} {x['cost'].mean():>9.3f} "
                  f"{prof:>8.1f} {roi:>7.1%} {r1:>13.1%} {r2:>13.1%}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="elo")
    ap.add_argument("--start", default="2026-01-01")
    ap.add_argument("--lead", type=float, default=0.0, help="hours before OE start to take the price")
    ap.add_argument("--max-stale", type=float, default=6.0, help="max age of the price, hours")
    ap.add_argument("--poly-spread", type=float, default=0.01)
    ap.add_argument("--poly-fee", type=float, default=0.0)
    ap.add_argument("--polyus-theta", type=float, default=None,
                    help="Polymarket US taker fee coefficient (default 0.11 app; 0.0695 API)")
    ap.add_argument("--summary", action="store_true", help="skip the in-sample threshold table")
    ap.add_argument("--maps", action="store_true",
                    help="backtest Kalshi per-map markets against the game-level model instead")
    a = ap.parse_args(argv)

    if a.maps:
        rows = build_map_rows(a.model, a.start, a.lead, a.max_stale)
    else:
        rows = build_rows(load_model(a.model), a.start, a.lead, a.max_stale, a.polyus_theta)
    if rows.empty:
        print("No priced, matched markets yet (run lolbot.market_history and lolbot.matching).")
        return 1
    print(f"model={a.model}  window {a.start}+  lead {a.lead}h  priced market rows: {len(rows)} "
          f"({rows.groupby('venue').size().to_dict()})")
    accuracy_report(rows)
    if not a.summary:
        betting_report(rows, a.poly_spread, a.poly_fee)
    walk_forward_report(rows, a.poly_spread, a.poly_fee)
    bets = rolling_report(rows, a.poly_spread, a.poly_fee)
    if not bets.empty:
        bets.to_parquet(PROC / f"rolling_bets_{a.model}.parquet", index=False)
    rows.to_parquet(PROC / f"backtest_rows_{a.model}.parquet", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
