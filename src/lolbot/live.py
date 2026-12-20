"""Predict upcoming matches and compare with live market prices (read-only, no orders).

Pipeline for matches that have not been played:
  1. upcoming(): open Kalshi KXLOLGAME events and open Polymarket "LoL: A vs B" events.
  2. map_team(): market team name -> OE team key among teams active in the last 180 days.
  3. features_for(): each upcoming match becomes a result-less game 1 appended to the data;
     team form is computed exactly as in lolbot.features (only earlier games count), player
     form for each team's LAST lineup via lolbot.lineups (validated to reproduce
     player_form), ratings via run_hybrid (unplayed games update nothing).
  4. a final LightGBM trained on every game before `asof` (same params / tree count as the
     backtested model), side-neutral game probability -> best-of -> per-best-of Platt
     calibration fitted on 2024-25 of the last-lineup backtest (gbmlast) -> series shape.

    python -m lolbot.live picks [--hours 48]     # model vs current prices, no orders
    python -m lolbot.live replay --date 2026-08-15   # pretend it is that date: check vs backtest

This module never places orders.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from lolbot.evaluate import series_prob
from lolbot.features import team_form
from lolbot.gbm import PARAMS, TRAIN_START, _params, _predict, feature_frame
from lolbot.lineups import POS, _best_hybrid, lineup_features, player_states
from lolbot.matching import norm, sim
from lolbot.ratings import run_hybrid
from lolbot.series_shape import VALID, fit as shape_fit, score_labels, score_probs

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
PAPER = ROOT / "data" / "paper"
UA = {"User-Agent": "lolbot-research/0.1 (read-only)", "Accept": "application/json"}


# ----------------------------------------------------------------------------- features

def _last_lineup(games: pd.DataFrame, team_key: str, before: pd.Timestamp) -> list:
    g = games[(games["date"] < before) & ((games["blue_key"] == team_key) | (games["red_key"] == team_key))]
    if g.empty:
        return [None] * 5
    r = g.sort_values("date").iloc[-1]
    s = "blue" if r["blue_key"] == team_key else "red"
    return [r[f"{s}_{p}"] for p in POS]


def features_for(matchups: pd.DataFrame, asof: pd.Timestamp, games: pd.DataFrame, tg: pd.DataFrame,
                 pg: pd.DataFrame, states: pd.DataFrame | None = None) -> pd.DataFrame:
    """matchups: team_a, team_b (OE keys), start (UTC), best_of, league. Team A is put on
    blue; predictions are made side-neutral afterwards. Only data before `asof` is used."""
    games = games[games["date"] < asof]
    tg = tg[tg["date"] < asof]
    pg = pg[pg["date"] < asof]
    m = matchups.reset_index(drop=True).copy()
    m["gameid"] = [f"live:{i}" for i in range(len(m))]
    m["series_id"] = m["gameid"]

    # 1) team form: append result-less team-game rows, run the same team_form.
    syn_tg = pd.concat([
        pd.DataFrame({"gameid": m["gameid"], "team_key": m["team_a"], "side": "Blue", "date": m["start"]}),
        pd.DataFrame({"gameid": m["gameid"], "team_key": m["team_b"], "side": "Red", "date": m["start"]}),
    ])
    form = team_form(pd.concat([tg, syn_tg], ignore_index=True))
    form = form[form["gameid"].isin(m["gameid"])]
    fcols = [c for c in form.columns if c.startswith("f_")]
    blue = form[form["side"] == "Blue"].set_index("gameid")[fcols]
    red = form[form["side"] == "Red"].set_index("gameid")[fcols]
    out = m.set_index("gameid")[["series_id", "team_a", "team_b", "start", "best_of", "league"]].copy()
    for c in fcols:
        out[f"blue_{c[2:]}"] = blue[c]
        out[f"red_{c[2:]}"] = red[c]
        out[f"diff_{c[2:]}"] = blue[c] - red[c]

    # 2) player form for each team's last lineup.
    if states is None:
        states = player_states(pg)
    tgt, lineups = [], {}
    for r in m.itertuples(index=False):
        la, lb = _last_lineup(games, r.team_a, asof), _last_lineup(games, r.team_b, asof)
        lineups[r.gameid] = (la, lb)
        for side, team, lu in (("Blue", r.team_a, la), ("Red", r.team_b, lb)):
            for pos, pk in zip(POS, lu):
                if isinstance(pk, str):
                    tgt.append((r.gameid, side, r.start, team, pk))
    lf = lineup_features(states, pd.DataFrame(tgt, columns=["gameid", "side", "date", "team_key", "player_key"]))
    pcols = [c for c in lf.columns if c.startswith("p_")]
    for side, pre in (("Blue", "blue"), ("Red", "red")):
        x = lf[lf["side"] == side].set_index("gameid")[pcols]
        for c in pcols:
            out[f"{pre}_{c}"] = x[c]
    for c in pcols:
        out[f"diff_{c}"] = out[f"blue_{c}"] - out[f"red_{c}"]
    out["blue_p_overlap_prev"] = out["red_p_overlap_prev"] = 5.0
    out["diff_p_overlap_prev"] = 0.0

    # 3) ratings: append result-less games with those lineups; nothing updates on them.
    syn_g = pd.DataFrame({"gameid": m["gameid"], "date": m["start"], "league": m["league"],
                          "series_id": m["series_id"], "game": 1, "blue_key": m["team_a"],
                          "red_key": m["team_b"], "blue_win": np.nan})
    for i, (s, idx) in enumerate((("blue", 0), ("red", 1))):
        for j, pos in enumerate(POS):
            syn_g[f"{s}_{pos}"] = [lineups[g][idx][j] for g in m["gameid"]]
    hp = run_hybrid(pd.concat([games, syn_g], ignore_index=True), _best_hybrid())
    hp = hp.set_index("gameid").loc[out.index]
    out["diff_rating"] = (hp["s_blue"] - hp["s_red"]).to_numpy()
    out["playoffs"] = False
    out["game"] = 1
    out["lineup_a"] = [lineups[g][0] for g in out.index]
    out["lineup_b"] = [lineups[g][1] for g in out.index]
    return out.reset_index()


# ----------------------------------------------------------------------------- model

def final_model(asof: pd.Timestamp, gf: pd.DataFrame) -> lgb.Booster:
    """LightGBM on every game from TRAIN_START to asof, with the backtested tree count."""
    n_trees = lgb.Booster(model_file=str(PROC / "gbm_model.txt")).num_trees()
    d = gf[(gf["date"] >= pd.Timestamp(TRAIN_START, tz="UTC")) & (gf["date"] < asof)]
    X, _ = feature_frame(d)
    return lgb.train(_params(X), lgb.Dataset(X, d["blue_win"].astype(int)), num_boost_round=n_trees)


def calibrators(source: str = "gbmlast") -> tuple[dict, dict]:
    """Per-best-of Platt (series) and series-shape parameters, fitted on 2024-25 of the
    backtest whose inputs match live use (last-known lineups)."""
    sp = pd.read_parquet(PROC / f"{source}_series_preds.parquet")
    va = sp[(sp["start"] >= pd.Timestamp(VALID[0], tz="UTC")) & (sp["start"] < pd.Timestamp(VALID[1], tz="UTC"))
            & sp["p_series_raw"].notna()]
    L = lambda p: np.log(np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4) / (1 - np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)))
    platt, shape = {}, {}
    for bo in (1, 3, 5):
        t = va[va["best_of"] == bo]
        if len(t) >= 200:
            platt[bo] = LogisticRegression(alpha=1e-6).fit(L(t["p_series_raw"]).reshape(-1, 1), t["a_win"])
    from lolbot.series_shape import _observed_index
    for bo in (3, 5):
        t = va[(va["best_of"] == bo) & va["p_game_a"].notna()]
        shape[bo] = shape_fit(t["p_game_a"].to_numpy(), _observed_index(t["wins_a"].to_numpy(), t["wins_b"].to_numpy(), bo), bo)
    return platt, shape


def predict(feats: pd.DataFrame, model: lgb.Booster, platt: dict, shape: dict) -> pd.DataFrame:
    X, diff = feature_frame(feats)
    X = X[model.feature_name()]
    _, pn = _predict(model, X, diff, model.num_trees())
    out = feats[["series_id", "team_a", "team_b", "start", "best_of", "league", "lineup_a", "lineup_b"]].copy()
    out["p_game_a"] = pn
    L = lambda p: np.log(np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4) / (1 - np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)))
    raw = series_prob(pn, out["best_of"].to_numpy())
    out["p_series_a"] = raw
    for bo, lr in platt.items():
        msk = (out["best_of"] == bo).to_numpy()
        if msk.any():
            out.loc[msk, "p_series_a"] = lr.predict_proba(L(raw[msk]).reshape(-1, 1))[:, 1]
    for bo, (a, lk) in shape.items():
        msk = (out["best_of"] == bo).to_numpy()
        if msk.any():
            mtx = score_probs(pn[msk], bo, a, lk)
            labels = score_labels(bo)
            out.loc[msk, "p_decider"] = mtx[:, [i for i, (x, y) in enumerate(labels) if x + y == bo]].sum(1)
            out.loc[msk, "p_a_sweep"] = mtx[:, 0]
            out.loc[msk, "p_b_sweep"] = mtx[:, -1]
    return out


# ----------------------------------------------------------------------------- replay test

def replay(date: str, days: int = 3) -> None:
    """Pretend it is `date`: predict the real series of the next `days` days from data
    before `date` only, and compare with the walk-forward backtest predictions."""
    asof = pd.Timestamp(date, tz="UTC")
    games = pd.read_parquet(PROC / "games.parquet")
    tg = pd.read_parquet(PROC / "team_games.parquet")
    pg = pd.read_parquet(PROC / "player_games.parquet")
    gf = pd.read_parquet(PROC / "game_features.parquet")
    series = pd.read_parquet(PROC / "series.parquet")
    s = series[(series["start"] >= asof) & (series["start"] < asof + pd.Timedelta(days=days))
               & series["best_of"].isin([1, 3, 5])]
    first = games.sort_values(["date", "game"]).drop_duplicates("series_id").set_index("series_id")
    mu = pd.DataFrame({"team_a": s["team_a"].to_numpy(), "team_b": s["team_b"].to_numpy(),
                       "start": first.loc[s["series_id"], "date"].to_numpy(), "best_of": s["best_of"].to_numpy(),
                       "league": s["league"].to_numpy(), "real_series": s["series_id"].to_numpy(),
                       "a_win": s["a_win"].to_numpy()})
    # Only teams that both have history; matches where a team played in between are skipped.
    print(f"replay {date}: {len(mu)} series in the next {days} days")
    feats = features_for(mu, asof, games, tg, pg)
    model = final_model(asof, gf)
    platt, shape = calibrators()
    pr = predict(feats, model, platt, shape)
    pr["real_series"] = mu["real_series"].to_numpy()
    pr["a_win"] = mu["a_win"].to_numpy()
    bt = pd.read_parquet(PROC / "gbmlast_series_preds.parquet").set_index("series_id")
    pr["bt_p_series_a"] = bt.reindex(pr["real_series"])["p_series_a"].to_numpy()
    # bt orientation: team_a in series.parquet is the same team_a used here
    ok = pr["bt_p_series_a"].notna()
    d = (pr.loc[ok, "p_series_a"] - pr.loc[ok, "bt_p_series_a"]).abs()
    print(f"  live vs backtest (gbmlast) p_series: n={ok.sum()}, mean abs diff {d.mean():.3f}, "
          f"median {d.median():.3f}, 90th pct {d.quantile(.9):.3f}")
    from lolbot.evaluate import scores
    print("  live-style predictions vs results:", scores(pr.loc[ok, "a_win"], pr.loc[ok, "p_series_a"]))
    print("  backtest predictions vs results:  ", scores(pr.loc[ok, "a_win"], pr.loc[ok, "bt_p_series_a"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["replay"])
    ap.add_argument("--date", default="2026-08-15")
    ap.add_argument("--days", type=int, default=3)
    a = ap.parse_args(argv)
    if a.what == "replay":
        replay(a.date, a.days)
    return 0


if __name__ == "__main__":
    sys.exit(main())
