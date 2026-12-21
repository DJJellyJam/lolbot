"""Backtest series-shape and per-game markets (totals, handicaps, per-game winners).

Venues built here, all linked to OE series through markets lolbot.matching already
matched (no new fuzzy matching):

  kalshi_total   Kalshi KXLOLTOTALMAPS "over N.5 games" (same event suffix as KXLOLGAME).
                 Both YES (at ask) and NO (at 1 - bid) are buyable, plus Kalshi's fee.
  poly_total     Polymarket "Games Total: O/U N.5".
  poly_handicap  Polymarket "Game Handicap: X (-1.5 / -2.5)": X wins by more than the line.
  poly_game      Polymarket "Game N Winner" (child_moneyline), priced by the game model.

Series-level markets use the series-shape model (lolbot.series_shape); poly_game uses the
game model, and for game N >= 2 only prices stamped after game N-1 ended.

    python -m lolbot.ext_backtest [--model gbm] [--lead 6] [--venues kalshi_total,poly_total]
"""
from __future__ import annotations

import argparse
import json
import re
import sys

import numpy as np
import pandas as pd

from lolbot.backtest import (MK, PROC, _last_game_before_series, accuracy_report, kalshi_fee,
                             last_before, rolling_report, walk_forward_report)
from lolbot.series_shape import score_labels


def _series_info(model: str) -> pd.DataFrame:
    sp = pd.read_parquet(PROC / f"{model}_series_preds.parquet",
                         columns=["series_id", "league", "team_a_name", "team_b_name", "n_games"])
    sh = pd.read_parquet(PROC / f"{model}_series_shape.parquet")
    return sh.merge(sp, on="series_id")


def _p_total_over(info: pd.DataFrame, line: pd.Series) -> np.ndarray:
    """P(games played > line) from the exact-score columns."""
    out = np.full(len(info), np.nan)
    for bo in (3, 5):
        cols = {f"a_{wa}_{wb}": wa + wb for wa, wb in score_labels(bo)}
        m = (info["best_of"] == bo).to_numpy()
        for c, n in cols.items():
            out[m] = np.nan_to_num(out[m]) + np.where(n > line.to_numpy()[m], info.loc[m, c].to_numpy(), 0)
    return out


def _p_cover(info: pd.DataFrame, x_is_a: np.ndarray, line: np.ndarray) -> np.ndarray:
    """P(team X wins by more than -line games), X = team A where x_is_a."""
    out = np.full(len(info), np.nan)
    for bo in (3, 5):
        m = (info["best_of"] == bo).to_numpy()
        tot_a = np.zeros(m.sum())
        tot_b = np.zeros(m.sum())
        for wa, wb in score_labels(bo):
            c = info.loc[m, f"a_{wa}_{wb}"].to_numpy()
            tot_a += np.where(wa - wb > -line[m], c, 0)
            tot_b += np.where(wb - wa > -line[m], c, 0)
        out[m] = np.where(x_is_a[m], tot_a, tot_b)
    return out


def _event_maps() -> tuple[dict, pd.DataFrame]:
    mt = pd.read_parquet(MK / "matched.parquet")
    mt = mt[mt["series_id"].notna() & ~mt["ambiguous"].fillna(True).astype(bool)]
    k = mt[mt["venue"] == "kalshi"]
    ksuffix = {e.split("-", 1)[1]: s for e, s in zip(k["event"], k["series_id"])}
    p = mt[mt["venue"] == "polymarket"][["event", "series_id", "team", "opponent", "x_is_a"]]
    return ksuffix, p.drop_duplicates("event")


def kalshi_total_rows(info, ksuffix, lead_h, max_stale_h) -> pd.DataFrame:
    km = pd.read_parquet(MK / "kalshi_markets.parquet")
    km = km[km["series"] == "KXLOLTOTALMAPS"].copy()
    km["series_id"] = km["event"].str.split("-", n=1).str[1].map(ksuffix)
    km["line"] = km["title"].str.extract(r"over (\d+\.5)", flags=re.I)[0].astype(float)
    km = km[km["series_id"].notna() & km["line"].notna()]
    d = km.merge(info, on="series_id")
    d["p_yes"] = _p_total_over(d, d["line"])
    d["yes_won"] = (d["n_games"] > d["line"]).astype(float)
    settled = d["result"].isin(["yes", "no"])
    agree = ((d.loc[settled, "result"] == "yes") == (d.loc[settled, "yes_won"] == 1)).mean()
    print(f"kalshi_total: {len(km)} linked markets, {len(d)} with model; settlement agrees {agree:.1%}")
    d = d.rename(columns={"ticker": "market"})
    d["cutoff"] = d["start"] - pd.Timedelta(hours=lead_h)
    c = pd.read_parquet(MK / "kalshi_candles.parquet").rename(columns={"ticker": "market"})
    c = c[c["market"].isin(d["market"]) & c["bid"].notna() & c["ask"].notna()]
    kp = last_before(c[["market", "ts", "bid", "ask"]], "market", d, pd.Timedelta(hours=max_stale_h))
    kp = kp[(kp["ask"] > 0) & (kp["bid"] < 1)]
    kp["p_mkt"] = (kp["bid"] + kp["ask"]) / 2
    kp["spread"] = kp["ask"] - kp["bid"]
    yes = kp.assign(p_model=kp["p_yes"], won=kp["yes_won"], buy_cost=kp["ask"] + kalshi_fee(kp["ask"].values),
                    x_is_a=True)
    no_px = 1 - kp["bid"]
    no = kp.assign(p_model=1 - kp["p_yes"], won=1 - kp["yes_won"], p_mkt=1 - kp["p_mkt"],
                   buy_cost=no_px + kalshi_fee(no_px.values), x_is_a=False)
    rows = pd.concat([yes, no], ignore_index=True)
    rows["venue"] = "kalshi_total"
    return rows


def _poly_prices(ids) -> pd.DataFrame:
    pr = pd.read_parquet(MK / "poly_ext_prices.parquet").rename(columns={"market_id": "market"})
    pr["market"] = pr["market"].astype(str)
    pr = pr[pr["market"].isin(set(ids))]
    pr["bucket_start"] = pr["ts"]
    pr["ts"] = pr["ts"] + pd.to_timedelta(pr["resolution_s"].fillna(0), unit="s")  # bucket END
    return pr[["market", "ts", "bucket_start", "price_0"]].dropna()


def _final_won(x) -> float:
    try:
        v = [float(t) for t in json.loads(x)]
        return 1.0 if v[0] > 0.99 else (0.0 if v[0] < 0.01 else np.nan)
    except (TypeError, ValueError, IndexError):
        return np.nan


def poly_series_rows(info, pev, kind, lead_h, max_stale_h) -> pd.DataFrame:
    pm = pd.read_parquet(MK / "poly_ext_markets.parquet")
    pm = pm[pm["market_type"] == {"poly_total": "totals", "poly_handicap": "map_handicap"}[kind]].copy()
    pm = pm.merge(pev.rename(columns={"event": "event_slug", "team": "ml_team_0", "opponent": "ml_team_1",
                                      "x_is_a": "ml0_is_a"}), on="event_slug")
    d = pm.merge(info, on="series_id")
    if kind == "poly_total":
        d["p_model"] = _p_total_over(d, d["line"])
        d["won"] = (d["n_games"] > d["line"]).astype(float)
    else:
        t0 = d["team_0"].str.strip()
        d = d[(t0 == d["ml_team_0"]) | (t0 == d["ml_team_1"])].copy()
        t0 = d["team_0"].str.strip()
        x_is_a = np.where(t0 == d["ml_team_0"], d["ml0_is_a"].astype(bool), ~d["ml0_is_a"].astype(bool))
        d["p_model"] = _p_cover(d, x_is_a, d["line"].to_numpy())
        margin = np.where(x_is_a, d["wins_a"] - d["wins_b"], d["wins_b"] - d["wins_a"])
        d["won"] = (margin > -d["line"]).astype(float)
    fin = d["final_0"].map(lambda v: 1.0 if v is not None and v > 0.99 else (0.0 if v is not None and v < 0.01 else np.nan))
    ok = fin.notna()
    print(f"{kind}: {len(pm)} linked markets, {len(d)} with model; settlement agrees "
          f"{(fin[ok] == d.loc[ok, 'won']).mean():.1%} (n={ok.sum()})")
    d["market"] = d["market_id"].astype(str)
    d["cutoff"] = d["start"] - pd.Timedelta(hours=lead_h)
    pp = last_before(_poly_prices(d["market"]), "market", d, pd.Timedelta(hours=max_stale_h))
    pp["p_mkt"] = pp["price_0"]
    pp["bid"], pp["ask"], pp["spread"] = np.nan, np.nan, np.nan
    pp["x_is_a"] = True
    pp["venue"] = kind
    return pp


def poly_game_rows(model, pev, lead_h, max_stale_h) -> pd.DataFrame:
    pm = pd.read_parquet(MK / "poly_ext_markets.parquet")
    pm = pm[pm["market_type"] == "child_moneyline"].copy()
    pm["game_num"] = pm["question"].str.extract(r"Game (\d+) Winner", flags=re.I)[0].astype(float)
    pm = pm.merge(pev.rename(columns={"event": "event_slug", "team": "ml_team_0", "opponent": "ml_team_1",
                                      "x_is_a": "ml0_is_a"}), on="event_slug")
    gp = pd.read_parquet(PROC / f"{model}_game_preds.parquet")
    games = pd.read_parquet(PROC / "games.parquet", columns=["gameid", "date", "gamelength", "series_id", "game"])
    games = games.sort_values(["series_id", "game"])
    games["prev_end"] = (games.groupby("series_id")["date"].shift(1)
                         + pd.to_timedelta(games.groupby("series_id")["gamelength"].shift(1), unit="s"))
    gp = gp.merge(games[["gameid", "prev_end"]], on="gameid")
    sp = pd.read_parquet(PROC / f"{model}_series_preds.parquet", columns=["series_id", "team_a"])
    gp = gp.merge(sp, on="series_id")
    d = pm.merge(gp.rename(columns={"game": "game_num"}), on=["series_id", "game_num"])
    t0 = d["team_0"].str.strip()
    d = d[(t0 == d["ml_team_0"]) | (t0 == d["ml_team_1"])].copy()
    t0 = d["team_0"].str.strip()
    x_is_a = np.where(t0 == d["ml_team_0"], d["ml0_is_a"].astype(bool), ~d["ml0_is_a"].astype(bool))
    x_is_blue = np.where(x_is_a, d["team_a"] == d["blue_key"], d["team_a"] != d["blue_key"])
    d["p_model"] = np.where(x_is_blue, d["p_blue"], 1 - d["p_blue"])
    d["won"] = np.where(x_is_blue, d["blue_win"], 1 - d["blue_win"]).astype(float)
    fin = d["final_0"].map(lambda v: 1.0 if v is not None and v > 0.99 else (0.0 if v is not None and v < 0.01 else np.nan))
    ok = fin.notna()
    print(f"poly_game: {len(pm)} linked markets, {len(d)} with model; settlement agrees "
          f"{(fin[ok] == d.loc[ok, 'won']).mean():.1%} (n={ok.sum()})")
    d["market"] = d["market_id"].astype(str)
    d["start"] = d["date"]
    d["cutoff"] = d["date"] - pd.Timedelta(hours=lead_h)
    pp = last_before(_poly_prices(d["market"]), "market", d, pd.Timedelta(hours=max_stale_h))
    # The whole bucket (not just its end) must come after the previous game ended: a 3h
    # bucket ending after it can still carry a price set before that game's result.
    ok = pp["prev_end"].isna() | (pp["bucket_start"] >= pp["prev_end"])
    print(f"poly_game: {len(pp)} priced, {(~ok).sum()} dropped (price older than previous game's end); "
          f"by game: {pp[ok]['game_num'].value_counts().sort_index().to_dict()}")
    pp = pp[ok].copy()
    pp["p_mkt"] = pp["price_0"]
    pp["bid"], pp["ask"], pp["spread"] = np.nan, np.nan, np.nan
    pp["x_is_a"] = True
    pp["series_id"] = pp["gameid"]  # bet unit = one game
    pp["venue"] = "poly_game"
    return pp


def poly_prop_rows(model, pev, kind, lead_h, max_stale_h) -> pd.DataFrame:
    """Per-game props: poly_fb ("First Blood in Game N?", outcome 0 = team_0 gets it) priced
    by lolbot.props fb; poly_kills ("Total Kills Over/Under L in Game N?", outcome 0 = Over)
    priced by the negative-binomial kills model. Both props models are monthly walk-forward."""
    from lolbot.props import p_over
    pm = pd.read_parquet(MK / "poly_ext_markets.parquet")
    pm = pm[pm["market_type"] == {"poly_fb": "first_blood_game", "poly_kills": "kill_over_under_game"}[kind]].copy()
    pm["game_num"] = pm["question"].str.extract(r"Game (\d+)", flags=re.I)[0].astype(float)
    pm = pm.merge(pev.rename(columns={"event": "event_slug", "team": "ml_team_0", "opponent": "ml_team_1",
                                      "x_is_a": "ml0_is_a"}), on="event_slug")
    gp = pd.read_parquet(PROC / f"{model}_game_preds.parquet", columns=["gameid", "series_id", "game", "blue_key"])
    games = pd.read_parquet(PROC / "games.parquet", columns=["gameid", "date", "gamelength", "series_id", "game"])
    games = games.sort_values(["series_id", "game"])
    games["prev_end"] = (games.groupby("series_id")["date"].shift(1)
                         + pd.to_timedelta(games.groupby("series_id")["gamelength"].shift(1), unit="s"))
    gp = gp.merge(games[["gameid", "date", "prev_end"]], on="gameid")
    sp = pd.read_parquet(PROC / f"{model}_series_preds.parquet", columns=["series_id", "team_a"])
    gp = gp.merge(sp, on="series_id")
    d = pm.merge(gp.rename(columns={"game": "game_num"}), on=["series_id", "game_num"])
    if kind == "poly_fb":
        fb = pd.read_parquet(PROC / "fb_preds.parquet", columns=["gameid", "blue_got_fb", "p_blue_fb"])
        d = d.merge(fb, on="gameid")
        t0 = d["team_0"].str.strip()
        d = d[(t0 == d["ml_team_0"]) | (t0 == d["ml_team_1"])].copy()
        t0 = d["team_0"].str.strip()
        x_is_a = np.where(t0 == d["ml_team_0"], d["ml0_is_a"].astype(bool), ~d["ml0_is_a"].astype(bool))
        x_is_blue = np.where(x_is_a, d["team_a"] == d["blue_key"], d["team_a"] != d["blue_key"])
        d["p_model"] = np.where(x_is_blue, d["p_blue_fb"], 1 - d["p_blue_fb"])
        d["won"] = np.where(x_is_blue, d["blue_got_fb"], 1 - d["blue_got_fb"]).astype(float)
    else:
        kp = pd.read_parquet(PROC / "kills_preds.parquet", columns=["gameid", "total_kills", "mu", "r"])
        d = d.merge(kp, on="gameid")
        d = d[d["team_0"].str.strip().str.lower() == "over"].copy()
        d["p_model"] = p_over(d["line"].to_numpy(), d["mu"].to_numpy(), d["r"].to_numpy())
        d["won"] = (d["total_kills"] > d["line"]).astype(float)
    d = d[d["p_model"].notna() & d["won"].notna()]
    fin = d["final_0"].map(lambda v: 1.0 if v is not None and v > 0.99 else (0.0 if v is not None and v < 0.01 else np.nan))
    ok = fin.notna()
    print(f"{kind}: {len(pm)} linked markets, {len(d)} with model; settlement agrees "
          f"{(fin[ok] == d.loc[ok, 'won']).mean():.1%} (n={ok.sum()})")
    d["market"] = d["market_id"].astype(str)
    d["start"] = d["date"]
    d["cutoff"] = d["date"] - pd.Timedelta(hours=lead_h)
    pp = last_before(_poly_prices(d["market"]), "market", d, pd.Timedelta(hours=max_stale_h))
    # The whole bucket (not just its end) must come after the previous game ended: a 3h
    # bucket ending after it can still carry a price set before that game's result.
    ok = pp["prev_end"].isna() | (pp["bucket_start"] >= pp["prev_end"])
    print(f"{kind}: {len(pp)} priced, {(~ok).sum()} dropped (price older than previous game's end)")
    pp = pp[ok].copy()
    pp["p_mkt"] = pp["price_0"]
    pp["bid"], pp["ask"], pp["spread"] = np.nan, np.nan, np.nan
    pp["x_is_a"] = True
    pp["series_id"] = pp["gameid"]  # bet unit = one game (several kill lines per game share it)
    pp["venue"] = kind
    return pp


def build(model, venues, start, lead_h, max_stale_h) -> pd.DataFrame:
    info = _series_info(model)
    info = info.merge(pd.read_parquet(PROC / f"{model}_series_preds.parquet", columns=["series_id"]), on="series_id")
    ksuffix, pev = _event_maps()
    if lead_h > 0:
        last = info["series_id"].map(_last_game_before_series())
        info = info[~(last >= info["start"] - pd.Timedelta(hours=lead_h)).fillna(False)]
    out = []
    if "kalshi_total" in venues:
        out.append(kalshi_total_rows(info, ksuffix, lead_h, max_stale_h))
    for v in ("poly_total", "poly_handicap"):
        if v in venues and (MK / "poly_ext_markets.parquet").exists():
            out.append(poly_series_rows(info, pev, v, lead_h, max_stale_h))
    if "poly_game" in venues and (MK / "poly_ext_markets.parquet").exists():
        out.append(poly_game_rows(model, pev, lead_h, max_stale_h))
    for v in ("poly_fb", "poly_kills"):
        if v in venues and (MK / "poly_ext_markets.parquet").exists():
            out.append(poly_prop_rows(model, pev, v, lead_h, max_stale_h))
    rows = pd.concat([o for o in out if len(o)], ignore_index=True)
    rows = rows[(rows["start"] >= pd.Timestamp(start, tz="UTC")) & (rows["p_mkt"] > 0.01) & (rows["p_mkt"] < 0.99)]
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gbm")
    ap.add_argument("--venues", default="kalshi_total,poly_total,poly_handicap,poly_game")
    ap.add_argument("--start", default="2026-01-01")
    ap.add_argument("--lead", type=float, default=0.0)
    ap.add_argument("--max-stale", type=float, default=6.0)
    ap.add_argument("--poly-spread", type=float, default=0.01)
    a = ap.parse_args(argv)
    rows = build(a.model, a.venues.split(","), a.start, a.lead, a.max_stale)
    print(f"priced rows: {rows.groupby('venue').size().to_dict()}")
    accuracy_report(rows)
    walk_forward_report(rows, a.poly_spread, 0.0)
    bets = rolling_report(rows, a.poly_spread, 0.0)
    if not bets.empty:
        bets.to_parquet(PROC / f"ext_rolling_bets_{a.model}.parquet", index=False)
    rows.to_parquet(PROC / f"ext_rows_{a.model}.parquet", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
