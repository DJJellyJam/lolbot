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
     calibration fitted on 2024-25 of the honest backtest (CALIB_SOURCE) -> series shape.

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
from lolbot.lineups import POS, _best_hybrid, lineup_features, player_states, roster_adjusted
from lolbot.matching import norm, sim
from lolbot.ratings import platt_fit, run_hybrid
from lolbot.series_shape import VALID, fit as shape_fit, score_labels, score_probs

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
PAPER = ROOT / "data" / "paper"
# The live model = the honest backtest adopted on 2026-12-20 (research_log, part B):
# roster-adjusted lineups (H1) + patch-adaptation features (H4), side-neutral calibration.
LIVE_NAME = "trpr"            # tree count from <LIVE_NAME>_model.txt
LIVE_EXTRAS = ("patch",)      # lolbot.extra_features sets merged into training and live rows
CALIB_SOURCE = "trprroster"   # series preds whose 2024-25 part fits the calibration
UA = {"User-Agent": "lolbot-research/0.1 (read-only)", "Accept": "application/json"}


# ----------------------------------------------------------------------------- features

_PLAYOFF_RE = re.compile(r"playoff|final|semi|quarter|knockout|bracket|elimination|gauntlet|"
                         r"upper round|lower round|grand", re.I)


def is_playoff_stage(tournament: str | None, match_id: str | None) -> bool:
    """Playoff stage from a Leaguepedia tournament name / MatchId (e.g. "LCK/2026 Season/Spring
    Playoffs", "..._Semifinals_2"). Validated against OE's playoffs flag (research log)."""
    text = f"{tournament or ''} {match_id or ''}"
    return bool(_PLAYOFF_RE.search(text))


def playoff_flags(mk: pd.DataFrame, idx: dict, now: pd.Timestamp, window_h: float = 12) -> list[bool]:
    """Per market row: playoff stage named in the market's league text, else the Leaguepedia
    schedule (data/leaguepedia/schedule_recent.parquet) row for the same team pair within 12h."""
    sched = {}
    rf = ROOT / "data" / "leaguepedia" / "schedule_recent.parquet"
    if rf.exists():
        rs = pd.read_parquet(rf)
        rs = rs[(rs["start"] > now - pd.Timedelta(days=1))]
        for r in rs.itertuples(index=False):
            a, b = map_team(r.Team1, idx)[0], map_team(r.Team2, idx)[0]
            if a and b:
                sched.setdefault(frozenset((a, b)), []).append((r.start, is_playoff_stage(r.tournament, r.MatchId)))
    out = []
    for r in mk.itertuples(index=False):
        if is_playoff_stage(getattr(r, "league_text", None), None):
            out.append(True)
            continue
        cand = [(abs((s - r.start).total_seconds()), f) for s, f in sched.get(frozenset((r.team_key, r.opp_key)), [])
                if pd.notna(r.start) and abs((s - r.start).total_seconds()) <= window_h * 3600]
        out.append(min(cand)[1] if cand else False)
    return out


def schedule_best_of(mk: pd.DataFrame, idx: dict, now: pd.Timestamp, window_h: float = 12) -> list:
    """Per market row: BestOf from the Leaguepedia schedule row for the same team pair within
    12 h, else None. Kalshi and Polymarket US titles do not state the best-of."""
    sched = {}
    rf = ROOT / "data" / "leaguepedia" / "schedule_recent.parquet"
    if rf.exists():
        rs = pd.read_parquet(rf)
        rs = rs[(rs["start"] > now - pd.Timedelta(days=1)) & rs["BestOf"].notna()]
        for r in rs.itertuples(index=False):
            a, b = map_team(r.Team1, idx)[0], map_team(r.Team2, idx)[0]
            try:
                bo = int(r.BestOf)
            except (TypeError, ValueError):
                continue
            if a and b and bo in (1, 2, 3, 5):
                sched.setdefault(frozenset((a, b)), []).append((r.start, bo))
    out = []
    for r in mk.itertuples(index=False):
        cand = [(abs((s - r.start).total_seconds()), v) for s, v in sched.get(frozenset((r.team_key, r.opp_key)), [])
                if pd.notna(r.start) and abs((s - r.start).total_seconds()) <= window_h * 3600]
        out.append(min(cand)[1] if cand else None)
    return out


# OE "leagues" that are events, not a team's home league (international, cups, invitationals).
# A team's last OE game is often one of these (e.g. DCGI in October), so a January LCK match
# would otherwise be labeled as that event.
EVENT_LEAGUES = {"WLDs", "MSI", "FST", "EWC", "KeSPA Cup", "DCup", "DCGI", "WSCI", "WLRQ", "ASI", "AC",
                 "CCWS", "IC", "EM"}


def schedule_league(mk: pd.DataFrame, idx: dict, now: pd.Timestamp, window_h: float = 12) -> list:
    """Per market row: the OE league of the Leaguepedia tournament for the same team pair
    within 12 h (lp_bridge.league_map), else None. This is the series' own league, as in the
    backtest; the fallback (the team's home league) is used when the schedule has no row."""
    from lolbot.lp_bridge import _league_token, league_map
    sched = {}
    rf = ROOT / "data" / "leaguepedia" / "schedule_recent.parquet"
    mf = ROOT / "data" / "leaguepedia" / "bridge_maps.json"
    if rf.exists():
        lm = league_map(json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {})
        rs = pd.read_parquet(rf)
        rs = rs[(rs["start"] > now - pd.Timedelta(days=1))]
        for r in rs.itertuples(index=False):
            a, b = map_team(r.Team1, idx)[0], map_team(r.Team2, idx)[0]
            lg = lm.get(_league_token(r.tournament))
            if a and b and lg:
                sched.setdefault(frozenset((a, b)), []).append((r.start, lg))
    out = []
    for r in mk.itertuples(index=False):
        cand = [(abs((s - r.start).total_seconds()), v) for s, v in sched.get(frozenset((r.team_key, r.opp_key)), [])
                if pd.notna(r.start) and abs((s - r.start).total_seconds()) <= window_h * 3600]
        out.append(min(cand)[1] if cand else None)
    return out


def _last_lineup(games: pd.DataFrame, team_key: str, before: pd.Timestamp) -> list:
    g = games[(games["date"] < before) & ((games["blue_key"] == team_key) | (games["red_key"] == team_key))]
    if g.empty:
        return [None] * 5
    r = g.sort_values("date").iloc[-1]
    s = "blue" if r["blue_key"] == team_key else "red"
    return [r[f"{s}_{p}"] for p in POS]


def _roster_adjust_many(lineups: dict, games: pd.DataFrame, pg: pd.DataFrame, rc: pd.DataFrame,
                        asof: pd.Timestamp) -> dict:
    """lineups: {(gameid, side, team_key): [5 player keys]}. Applies announced roster moves
    with lineups.roster_adjusted in one call (same rule as the backtest)."""
    rows = []
    for (gid, side, team), lu in lineups.items():
        g = games[(games["blue_key"] == team) | (games["red_key"] == team)]
        prev_date = g["date"].max() if len(g) else pd.NaT
        for pos, pk in zip(POS, lu):
            rows.append((gid, side, asof, team, pos, pk, prev_date))
    last = pd.DataFrame(rows, columns=["gameid", "side", "date", "team_key", "position", "player_key", "prev_date"])
    adj = roster_adjusted(last, rc, pg, 0.0)
    got = {(g, s, p): k for g, s, p, k in zip(adj["gameid"], adj["side"], adj["position"], adj["player_key"])}
    return {key: [got.get((key[0], key[1], p)) for p in POS] for key in lineups}

def features_for(matchups: pd.DataFrame, asof: pd.Timestamp, games: pd.DataFrame, tg: pd.DataFrame,
                 pg: pd.DataFrame, states: pd.DataFrame | None = None, use_roster: bool = True) -> pd.DataFrame:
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
    overlap = {}
    rcf = ROOT / "data" / "leaguepedia" / "roster_changes.parquet"
    rc = pd.read_parquet(rcf) if (use_roster and rcf.exists()) else None
    raw = {}
    for r in m.itertuples(index=False):
        raw[(r.gameid, "Blue", r.team_a)] = _last_lineup(games, r.team_a, asof)
        raw[(r.gameid, "Red", r.team_b)] = _last_lineup(games, r.team_b, asof)
    adj = raw
    if rc is not None:
        # Same rule as the backtest (lineups.roster_adjusted): Leaguepedia moves dated at
        # least 24h before now and after the team's previous game.
        adj = _roster_adjust_many(raw, games, pg, rc, asof)
    ov = {k: (float(len(set(filter(None, adj[k])) & set(filter(None, raw[k])))) if any(raw[k]) else 5.0) for k in raw}
    for r in m.itertuples(index=False):
        ka, kb = (r.gameid, "Blue", r.team_a), (r.gameid, "Red", r.team_b)
        la, lb = adj[ka], adj[kb]
        overlap[r.gameid] = (ov[ka], ov[kb])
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
    out["blue_p_overlap_prev"] = [overlap.get(g, (5.0, 5.0))[0] for g in out.index]
    out["red_p_overlap_prev"] = [overlap.get(g, (5.0, 5.0))[1] for g in out.index]
    out["diff_p_overlap_prev"] = out["blue_p_overlap_prev"] - out["red_p_overlap_prev"]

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
    # Playoff stage if the caller knows it (picks: market text / Leaguepedia schedule). The
    # flag barely moves predictions (2026 playoff openers: mean 0.0008, max 0.0034).
    out["playoffs"] = (m["playoffs"].astype(bool).to_numpy() if "playoffs" in m else False)
    out["game"] = 1
    # 4) extra feature sets (same builders as training, on history + the synthetic games)
    if "patch" in LIVE_EXTRAS:
        from lolbot.extra_features import patch_features
        lp = games.sort_values("date").groupby("league")["patch"].last()
        syn_p = syn_g.assign(patch=syn_g["league"].map(lp).fillna(games.sort_values("date")["patch"].iloc[-1]))
        pf = patch_features(pd.concat([games, syn_p], ignore_index=True)).set_index("gameid")
        for c in pf.columns:
            out[c] = pf.loc[out.index, c].to_numpy()
    out["lineup_a"] = [lineups[g][0] for g in out.index]
    out["lineup_b"] = [lineups[g][1] for g in out.index]
    return out.reset_index()


# ----------------------------------------------------------------------------- model

def final_model(asof: pd.Timestamp, gf: pd.DataFrame) -> lgb.Booster:
    """LightGBM on every game from TRAIN_START to asof, with the backtested tree count."""
    n_trees = lgb.Booster(model_file=str(PROC / f"{LIVE_NAME}_model.txt")).num_trees()
    d = gf[(gf["date"] >= pd.Timestamp(TRAIN_START, tz="UTC")) & (gf["date"] < asof)]
    for nm in LIVE_EXTRAS:
        ex = pd.read_parquet(PROC / f"extra_features_{nm}.parquet")
        d = d.drop(columns=[c for c in ex.columns if c != "gameid" and c in d.columns]).merge(ex, on="gameid", how="left")
    X, _ = feature_frame(d)
    return lgb.train(_params(X), lgb.Dataset(X, d["blue_win"].astype(int)), num_boost_round=n_trees)


def calibrators(source: str = CALIB_SOURCE) -> tuple[dict, dict]:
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
            # Side-neutral: live "team_a" is an arbitrary order (game-1 sides are not known
            # hours ahead), so no intercept. See ratings.platt_fit.
            platt[bo] = platt_fit(t["p_series_raw"], t["a_win"], side_neutral=True)
    from lolbot.series_shape import _observed_index
    for bo in (3, 5):
        t = va[(va["best_of"] == bo) & va["p_game_a"].notna()]
        shape[bo] = shape_fit(t["p_game_a"].to_numpy(), _observed_index(t["wins_a"].to_numpy(), t["wins_b"].to_numpy(), bo), bo)
    return platt, shape


def predict(feats: pd.DataFrame, model: lgb.Booster, platt: dict, shape: dict) -> pd.DataFrame:
    X, diff = feature_frame(feats)
    X = X[model.feature_name()]
    diff = [c for c in diff if c in X.columns]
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
    bt = pd.read_parquet(PROC / f"{CALIB_SOURCE}_series_preds.parquet").set_index("series_id")
    pr["bt_p_series_a"] = bt.reindex(pr["real_series"])["p_series_a"].to_numpy()
    # bt orientation: team_a in series.parquet is the same team_a used here
    ok = pr["bt_p_series_a"].notna()
    d = (pr.loc[ok, "p_series_a"] - pr.loc[ok, "bt_p_series_a"]).abs()
    print(f"  live vs backtest ({CALIB_SOURCE}) p_series: n={ok.sum()}, mean abs diff {d.mean():.3f}, "
          f"median {d.median():.3f}, 90th pct {d.quantile(.9):.3f}")
    from lolbot.evaluate import scores
    print("  live-style predictions vs results:", scores(pr.loc[ok, "a_win"], pr.loc[ok, "p_series_a"]))
    print("  backtest predictions vs results:  ", scores(pr.loc[ok, "a_win"], pr.loc[ok, "bt_p_series_a"]))


# ----------------------------------------------------------------------------- strategy

def write_strategy(rows_file: str = f"backtest_rows_{CALIB_SOURCE}.parquet", min_bets: int = 40) -> dict:
    """Freeze the betting rule the rolling backtest would use next: per venue, the
    market/model blend fitted on all history and the threshold + league scope with the
    best historical ROI (>= min_bets bets). Written to data/paper/strategy.json."""
    from lolbot.backtest import THRESHOLDS, _fit_blend, _blend, _roi, make_bets
    from lolbot.evaluate import MAJOR_LEAGUES
    rows = pd.read_parquet(PROC / rows_file)
    strat = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rows_file": rows_file,
             "history": f"{rows['start'].min():%Y-%m-%d}..{rows['start'].max():%Y-%m-%d}", "venues": {}}
    for venue, g in rows.groupby("venue"):
        lr = _fit_blend(g)
        g = g.assign(p_blend=_blend(lr, g))
        b = make_bets(g, 0.01, 0.0, "p_blend")
        b["minor"] = ~b["league"].isin(MAJOR_LEAGUES)
        best = None
        for scope in ("all", "minor"):
            pool = b if scope == "all" else b[b["minor"]]
            for th in THRESHOLDS:
                x = pool[pool["edge"] >= th].sort_values("edge", ascending=False).drop_duplicates("series_id")
                if len(x) >= min_bets and (best is None or _roi(x) > best[2]):
                    best = (scope, th, _roi(x), len(x))
        strat["venues"][venue] = {"w_market": float(lr.coef_[0][0]), "w_model": float(lr.coef_[0][1]),
                                  "scope": best[0], "min_edge": best[1],
                                  "hist_roi": round(best[2], 4), "hist_bets": best[3]}
    if "polyus" in strat["venues"] and "kalshi" in strat["venues"]:
        # Polymarket US has only Apr-Nov 2026 history: use the Kalshi rule rather than a rule
        # picked on its own short history (its own blend weights are kept).
        k = strat["venues"]["kalshi"]
        strat["venues"]["polyus"].update(scope=k["scope"], min_edge=k["min_edge"], rule_from="kalshi",
                                         hist_roi=None, hist_bets=None)
    PAPER.mkdir(parents=True, exist_ok=True)
    (PAPER / "strategy.json").write_text(json.dumps(strat, indent=2), encoding="utf-8")
    print(json.dumps(strat, indent=2))
    return strat


# ----------------------------------------------------------------------------- markets

def _clock() -> pd.Timestamp:
    """The current time; a separate function so the dry run (scripts/dry_run_live.py) can set it."""
    return pd.Timestamp.now(tz="UTC")


def _get(url, params=None):
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
        return json.load(r)


from lolbot.price_logger import _RULES_RE, kalshi_start  # noqa: E402


def open_kalshi() -> pd.DataFrame:
    rows, cursor = [], None
    while True:
        p = {"series_ticker": "KXLOLGAME", "status": "open", "limit": 1000}
        if cursor:
            p["cursor"] = cursor
        d = _get("https://api.elections.kalshi.com/trade-api/v2/markets", p)
        for m in d.get("markets", []):
            mm = _RULES_RE.search(m.get("rules_primary") or "")
            start = kalshi_start(m)[0]
            rows.append({"venue": "kalshi", "market": m["ticker"], "event": m["event_ticker"],
                         "team": m.get("yes_sub_title"), "league_text": mm["league"] if mm else None,
                         "start": start, "bid": float(m.get("yes_bid_dollars") or 0),
                         "ask": float(m.get("yes_ask_dollars") or 0), "best_of": None})
        cursor = d.get("cursor")
        if not cursor:
            break
    k = pd.DataFrame(rows)
    if k.empty:
        return k
    opp = k.groupby("event")["team"].agg(list).to_dict()
    k["opponent"] = [next((t for t in opp[e] if t != tm), None) for e, tm in zip(k["event"], k["team"])]
    return k


def open_polymarket() -> pd.DataFrame:
    rows, offset = [], 0
    while offset <= 2000:
        evs = _get("https://gamma-api.polymarket.com/events",
                   {"tag_id": 65, "closed": "false", "active": "true", "limit": 50, "offset": offset})
        for e in evs:
            t = e.get("title") or ""
            mm = re.match(r"LoL:\s*(.+?)\s+vs\.?\s+(.+?)\s*\(BO(\d)\)(?:\s*-\s*(.+))?$", t, re.I)
            if not mm:
                continue
            for m in e.get("markets", []):
                if m.get("sportsMarketType") != "moneyline" or m.get("closed"):
                    continue
                outs = json.loads(m.get("outcomes") or "[]")
                px = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
                if len(outs) != 2 or len(px) != 2:
                    continue
                start = pd.to_datetime(m.get("gameStartTime") or e.get("startTime"), utc=True, errors="coerce")
                bid, ask = m.get("bestBid"), m.get("bestAsk")
                rows.append({"venue": "polymarket", "market": str(m["id"]), "event": e.get("slug"),
                             "team": outs[0], "opponent": outs[1], "league_text": mm.group(4),
                             "start": start, "p_mkt": px[0], "bid": float(bid) if bid else np.nan,
                             "ask": float(ask) if ask else np.nan, "best_of": int(mm.group(3))})
        if len(evs) < 50:
            break
        offset += 50
    return pd.DataFrame(rows)


def open_polyus() -> pd.DataFrame:
    """Polymarket US open LoL match markets with best bid/ask of the long (YES) side."""
    rows, offset = [], 0
    base = "https://gateway.polymarket.us"
    while offset <= 5000:
        evs = _get(f"{base}/v1/events", {"seriesId": 33, "closed": "false", "limit": 50, "offset": offset}).get("events", [])
        for e in evs:
            for m in e.get("markets") or []:
                if m.get("sportsMarketType") not in ("esports_match_winner", "moneyline") or m.get("closed"):
                    continue
                sides = m.get("marketSides") or []
                lo = [x.get("description") for x in sides if x.get("long")]
                sh = [x.get("description") for x in sides if not x.get("long")]
                if not lo or not sh:
                    continue
                try:
                    b = _get(f"{base}/v1/markets/{m['slug']}/bbo").get("marketData", {})
                    bid = float((b.get("bestBid") or {}).get("value") or "nan")
                    ask = float((b.get("bestAsk") or {}).get("value") or "nan")
                except Exception:
                    bid = ask = np.nan
                start = pd.to_datetime(e.get("startTime") or m.get("gameStartTime") or e.get("startDate"), utc=True, errors="coerce")
                rows.append({"venue": "polyus", "market": m["slug"], "event": e.get("slug"), "team": lo[0],
                             "opponent": sh[0], "league_text": None, "start": start, "bid": bid, "ask": ask,
                             "p_mkt": (bid + ask) / 2, "best_of": None})
        if len(evs) < 50:
            break
        offset += 50
    return pd.DataFrame(rows)


def team_index(tg: pd.DataFrame, asof: pd.Timestamp, days: int = 180) -> dict:
    from lolbot.matching import set_token_df
    r = tg[(tg["date"] >= asof - pd.Timedelta(days=days)) & (tg["date"] < asof)]
    set_token_df(tg["teamname"].dropna().unique())
    idx = {}
    for key, d in r.groupby("team_key"):
        d = d.sort_values("date")
        home = d.loc[~d["league"].isin(EVENT_LEAGUES), "league"]
        names = {norm(n) for n in d["teamname"].dropna()}
        idx[key] = {"names": names, "oe_names": set(names), "league": d["league"].iloc[-1],
                    "home": home.iloc[-1] if len(home) else d["league"].iloc[-1], "last": d["date"].iloc[-1]}
    # Leaguepedia names for the same teams (lolbot.identity): renamed / rebranded teams
    # match market names before their first game under the new name reaches OE.
    af = ROOT / "data" / "leaguepedia" / "team_aliases.json"
    if af.exists():
        for lp_name, key in json.loads(af.read_text(encoding="utf-8")).items():
            if key in idx:
                # Academy guard on aliases (part H): an academy / youth alias never joins a team
                # whose OE names have no such marker, nor the reverse. Leaguepedia redirects put
                # "EDward Gaming Youth Team" on the main EDward Gaming key.
                own = any(_ACAD_RE.search(t) for t in idx[key]["names"] if t in idx[key].get("oe_names", idx[key]["names"]))
                if bool(_ACAD_RE.search(norm(lp_name))) == own:
                    idx[key]["names"].add(norm(lp_name))
    return idx


# Academy / second-team markers (normalized names).
_ACAD_RE = re.compile(r"\b(youth|academy|academia|challengers?|rising|junior|juniors|prime)\b")
# Market names that must be read as another name (part H, verified renames). Normalized
# market name -> normalized OE name.
MANUAL_NAMES = {
    "lua": "lua eclub",  # LUA Gaming -> LUA EClub (LES, 2026; old OE id dormant)
    # Part J (J6), approved by the user 2026-12-22: 198 of 379 skipped 2026 markets recovered, 0 wrong.
    "los": "ls",  # LOS -> LØS (norm drops the Ø)
    "vivo keyd stars": "keyd stars",
    "los heretics": "heretics academy",
    "los heretics old": "heretics academy",
    "drx": "kiwoom drx",
}


def _mname(name: str) -> str:
    n = norm(re.sub(r"[\u200b-\u200f\u2060\ufeff]", "", name))  # invisible characters in some market names
    return MANUAL_NAMES.get(n, n)


def map_team(name: str, idx: dict) -> tuple[str | None, float]:
    n = _mname(name)
    acad = bool(_ACAD_RE.search(n))  # one-way academy guard, as in map_pair
    # Highest similarity first; among equal scores, the team that played most recently
    # (a re-registered team keeps its name under a new OE id).
    scored = sorted(((max(sim(n, t) for t in v["names"]), v["last"], k) for k, v in idx.items() if v["names"]
                     and (not acad or any(_ACAD_RE.search(t) for t in v.get("oe_names", v["names"])))),
                    reverse=True)
    scored = [(s, k) for s, _, k in scored]
    if not scored or scored[0][0] < 0.72:
        return None, scored[0][0] if scored else 0.0
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        return scored[0][1], scored[0][0]  # exact tie: most recent team wins
    if len(scored) > 1 and scored[0][0] - scored[1][0] < 0.08 and scored[0][0] < 1.0:
        return None, scored[0][0]  # ambiguous
    return scored[0][1], scored[0][0]


def map_pair(team: str, opp: str, idx: dict) -> tuple[str | None, str | None]:
    """Map both names of a match together: near-best candidates for each name, then the
    pair that scores highest with a bonus when both teams last played in the same league
    (separates main teams from their academies, which share most of a name)."""
    def cands(name):
        n = _mname(name)
        # One-way academy guard (part H): a market name with an academy marker maps only to a
        # team whose own OE names have one. (Not the reverse: markets often drop the marker,
        # e.g. "Los Heretics" for Team Heretics Academy.)
        acad = bool(_ACAD_RE.search(n))
        sc = [(max(sim(n, t) for t in v["names"]), k) for k, v in idx.items() if v["names"]
              and (not acad or any(_ACAD_RE.search(t) for t in v.get("oe_names", v["names"])))]
        if not sc:
            return []
        best = max(s for s, _ in sc)
        return [(s, k) for s, k in sc if s >= max(0.72, best - 0.06)]
    ca, cb = cands(team), cands(opp)
    best, second = None, None
    for sa, ka in ca:
        for sb, kb in cb:
            if ka == kb:
                continue
            same = idx[ka]["league"] == idx[kb]["league"]
            score = round(sa + sb + (0.12 if same else 0.0), 6)
            item = (score, min(idx[ka]["last"], idx[kb]["last"]), ka, kb)
            if best is None or item > best:
                best, second = item, best
            elif second is None or item > second:
                second = item
    if best is None:
        return None, None
    # For betting a wrong team is worse than a skipped match: skip when another pairing
    # scores almost as well.
    if second is not None and best[0] - second[0] < 0.05:
        return None, None
    return best[2], best[3]


def simulated_markets(now: pd.Timestamp) -> pd.DataFrame:
    """Kalshi match markets as they stood at `now` (from the price archive), in the same
    shape open_kalshi() returns: an end-to-end test of picks() on a past day."""
    from lolbot.backtest import MK
    mt = pd.read_parquet(MK / "matched.parquet")
    mt = mt[(mt["venue"] == "kalshi") & mt["oe_start"].notna()].copy()
    mt["start"] = pd.to_datetime(mt["oe_start"], utc=True)
    mt = mt[(mt["start"] > now) & (mt["start"] < now + pd.Timedelta(hours=48))]
    c = pd.read_parquet(MK / "kalshi_candles.parquet").rename(columns={"ticker": "market"})
    c = c[c["market"].isin(set(mt["market"])) & (c["ts"] < now) & (c["ts"] >= now - pd.Timedelta(hours=6))]
    c = c[c["bid"].notna() & c["ask"].notna()].sort_values("ts").drop_duplicates("market", keep="last")
    mt = mt.merge(c[["market", "bid", "ask"]], on="market")
    return pd.DataFrame({"venue": "kalshi", "market": mt["market"], "event": mt["event"], "team": mt["team"],
                         "opponent": mt["opponent"], "league_text": None, "start": mt["start"],
                         "bid": mt["bid"].astype(float), "ask": mt["ask"].astype(float), "best_of": None,
                         "sim_won": mt["oe_team_won"]})


def picks(min_lead: float, max_lead: float, bankroll: float, log: bool = True,
          include_openers: bool = False, simulate: str | None = None) -> pd.DataFrame:
    from lolbot.backtest import kalshi_fee
    from lolbot.evaluate import MAJOR_LEAGUES
    now = pd.Timestamp(simulate, tz="UTC") if simulate else _clock()
    if simulate:
        log = False  # a past-day simulation never writes to the paper log
    sf = PAPER / "strategy.json"
    if not sf.exists():
        print("No frozen strategy yet: run `python -m lolbot.live strategy` first.")
        return pd.DataFrame()
    strat = json.loads(sf.read_text(encoding="utf-8"))["venues"]
    games = pd.read_parquet(PROC / "games.parquet")
    tg = pd.read_parquet(PROC / "team_games.parquet")
    pg = pd.read_parquet(PROC / "player_games.parquet")
    games, tg, pg = games[games["date"] < now], tg[tg["date"] < now], pg[pg["date"] < now]
    stale_d = (now - games["date"].max()).total_seconds() / 86400
    if stale_d > 2:
        print(f"WARNING: Oracle's Elixir data ends {games['date'].max():%Y-%m-%d} ({stale_d:.0f} days ago). "
              f"Refresh it (and rerun lolbot.data / features) before trusting predictions.")
    mk = []
    sources = (("simulated kalshi", lambda: simulated_markets(now)),) if simulate else (
        ("kalshi", open_kalshi), ("polymarket", open_polymarket), ("polymarket_us", open_polyus))
    for name, fn in sources:
        try:
            mk.append(fn())
        except Exception as e:  # one venue failing must not stop the other
            print(f"{name}: ERROR {e}")
    mk = pd.concat([m for m in mk if len(m)], ignore_index=True) if any(len(m) for m in mk) else pd.DataFrame()
    print(f"open match markets: {len(mk)}")
    if mk.empty:
        return mk
    mk["start"] = pd.to_datetime(mk["start"], utc=True, errors="coerce")
    if mk["start"].isna().any():
        print(f"WARNING: {int(mk['start'].isna().sum())} markets without a readable start time (skipped): "
              f"{mk.loc[mk['start'].isna(), 'market'].head(5).tolist()}")
    lead_h = (mk["start"] - now).dt.total_seconds() / 3600
    mk = mk[(lead_h >= min_lead) & (lead_h <= max_lead)].copy()
    print(f"starting in {min_lead}-{max_lead}h: {len(mk)}")
    if mk.empty:
        return mk
    idx = team_index(tg, now)
    pairs = [map_pair(t, o, idx) for t, o in zip(mk["team"], mk["opponent"])]
    mk["team_key"] = [p[0] for p in pairs]
    mk["opp_key"] = [p[1] for p in pairs]
    unm = mk[mk["team_key"].isna() | mk["opp_key"].isna()]
    if len(unm):
        print("unmapped (skipped):", sorted(set(unm["team"]) | set(unm["opponent"]))[:20])
    mk = mk[mk["team_key"].notna() & mk["opp_key"].notna()].copy()
    if mk.empty:
        return mk
    # Best-of: Polymarket titles say; Kalshi falls back to the same pairing on Polymarket, else 3.
    bo = {frozenset((a, b)): v for a, b, v in zip(mk["team_key"], mk["opp_key"], mk["best_of"]) if pd.notna(v)}
    lp_bo = schedule_best_of(mk, idx, now)
    mk["best_of"] = [bo.get(frozenset((a, b)), v if v else 3) for a, b, v in zip(mk["team_key"], mk["opp_key"], lp_bo)]
    mk["playoffs"] = playoff_flags(mk, idx, now)
    # Regular-season Bo5 guard (H23, 2026-12-21): the model is much worse than the market there
    # (Kalshi 6h 2026: 0.607 vs 0.566, 247 series) and a stage-specific calibration failed the
    # gate. Logged but never picked until a fix passes.
    mk["reg_bo5"] = (mk["best_of"] == 5) & ~mk["playoffs"].astype(bool)
    # Bo2 guard (2026-12-22): the series-shape model prices too many draws in true Bo2 leagues
    # (34.9% vs 29.3%), and a draw settles at $0.50 on the winner markets. Logged, never picked.
    # The schedule states every match's best-of; without a row the series is unconfirmed anyway.
    mk["bo2"] = [2 in (a, b) for a, b in zip(mk["best_of"], lp_bo)]  # title or schedule says Bo2
    # League of the series (2026-12-22): the Leaguepedia tournament for this pair, else the
    # team's home league (last non-event OE league). Before, the team's last OE league was used,
    # which labels a January LCK match "DCGI" when the team's last game was that invitational.
    ev = schedule_league(mk, idx, now)
    mk["league"] = [e or idx[k].get("home", idx[k]["league"]) for e, k in zip(ev, mk["team_key"])]
    # Mapping confirmation (part H, 2026-12-22): pick only if Leaguepedia schedules this exact
    # pair within 6 h of the market's start in a covered competition whose league is one of the
    # two teams' home leagues or an event league. On 5,493 Kalshi markets of 2026 this halved
    # wrong maps (1.35% -> 0.66%) for 2.1 points more skips; 98.5% of right maps confirm.
    ev6 = schedule_league(mk, idx, now, window_h=6)
    mk["unconfirmed"] = [not (e and (e in EVENT_LEAGUES or e in {idx[a].get("home"), idx[b].get("home")}))
                         for e, a, b in zip(ev6, mk["team_key"], mk["opp_key"])]
    if simulate:
        mk["unconfirmed"] = False  # the archive replay has no schedule as of then
    elif mk["unconfirmed"].any():
        print(f"mapping confirmation: {int(mk['unconfirmed'].sum())} market rows not confirmed by the schedule (skipped)")
    mu = (mk.assign(pair=[tuple(sorted((a, b))) for a, b in zip(mk["team_key"], mk["opp_key"])])
            .sort_values("start").drop_duplicates("pair"))
    mu = pd.DataFrame({"team_a": [p[0] for p in mu["pair"]], "team_b": [p[1] for p in mu["pair"]],
                       "start": mu["start"].to_numpy(), "best_of": mu["best_of"].astype(int).to_numpy(),
                       "league": mu["league"].to_numpy(),
                       "playoffs": mu["playoffs"].astype(bool).to_numpy()})
    feats = features_for(mu, now, games, tg, pg)
    gf = pd.read_parquet(PROC / "game_features.parquet")
    pr = predict(feats, final_model(now, gf), *calibrators())
    # (final_model trains on games before `now` only; calibration is fitted on 2024-25)
    pa = {(a, b): p for a, b, p in zip(pr["team_a"], pr["team_b"], pr["p_series_a"])}
    mk["p_model"] = [pa.get((a, b), 1 - pa.get((b, a), np.nan)) for a, b in zip(mk["team_key"], mk["opp_key"])]
    # Freshness guard: one day of missing results costs +0.0076 series log loss (freshness
    # staleness test), about twice the roster-lineup gain. Skip a match if Leaguepedia shows
    # either team played after the last game in our OE data.
    mk["stale_team"] = False
    rf = ROOT / "data" / "leaguepedia" / "schedule_recent.parquet"
    if rf.exists() and not simulate:
        rs = pd.read_parquet(rf)
        oe_end = games["date"].max()
        done = rs[rs["Winner"].notna() & (rs["start"] > oe_end) & (rs["start"] < now)]
        played = {map_team(n, idx)[0] for n in pd.concat([done["Team1"], done["Team2"]]).dropna()} - {None}
        mk["stale_team"] = mk["team_key"].isin(played) | mk["opp_key"].isin(played)
        if mk["stale_team"].any():
            print(f"freshness guard: {int(mk['stale_team'].sum())} market rows skipped (a team played after OE data ends)")
    elif not simulate:
        print("freshness guard: no data/leaguepedia/schedule_recent.parquet (run `lolbot.leaguepedia recent`)")
    # Busy-team guard (H27 entry timing, 2026-12-22): picks are made up to 24 h early, and the
    # model's inputs are valid only if neither team plays another match before this one (the
    # backtest required no game by either team between the bet and the start).
    mk["busy_team"] = False
    if rf.exists() and not simulate:
        rs = pd.read_parquet(rf)
        rs = rs[rs["start"] > now - pd.Timedelta(hours=3)]
        other = [(frozenset(map_team(n, idx)[0] for n in (r.Team1, r.Team2)), r.start) for r in rs.itertuples(index=False)]
        mk["busy_team"] = [any((tk in pr_ or ok_ in pr_) and pr_ != frozenset((tk, ok_)) and st < s0 - pd.Timedelta(minutes=30)
                               for pr_, st in other)
                           for tk, ok_, s0 in zip(mk["team_key"], mk["opp_key"], mk["start"])]
        if mk["busy_team"].any():
            print(f"busy-team guard: {int(mk['busy_team'].sum())} market rows skipped (a team plays another match first)")
    # Season-opener guard: the backtest never bet in a league's first 4 weeks (the rolling
    # rule needs 3 months of history) and on 2026 openers the model lost to the market
    # (log loss 0.654 vs 0.639). Openers are logged but never picked unless asked.
    yr0 = pd.Timestamp(year=now.year, month=1, day=1, tz="UTC")
    first_this_year = games[games["date"] >= yr0].groupby("league")["date"].min()
    mk["opener"] = [(lg not in first_this_year.index) or (now - first_this_year[lg] < pd.Timedelta(days=28))
                    for lg in mk["league"]]
    L = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
    # Cheapest route (H36; in the primary strategy by the user's decision, 2026-12-22): on Kalshi the
    # same outcome can also be bought as NO on the opponent's market, at 1 - that market's YES bid.
    # The signal and stake use the YES cost; the entry is booked at the cheaper of the two.
    k_bid = {(e, t): (b, m) for v, e, t, b, m in zip(mk["venue"], mk["event"], mk["team"], mk["bid"], mk["market"])
             if v == "kalshi" and pd.notna(b) and 0 < b < 1}
    out = []
    for r in mk.itertuples(index=False):
        s = strat.get(r.venue)
        if s is None:
            continue
        mid = (r.bid + r.ask) / 2 if r.venue in ("kalshi", "polyus") else (getattr(r, "p_mkt", np.nan))
        p_bl = 1 / (1 + np.exp(-(s["w_market"] * L(mid) + s["w_model"] * L(r.p_model))))
        if r.venue == "kalshi":
            if not (0 < r.ask < 1 and r.ask - r.bid <= 0.15):  # same usable-quote rule as the backtest
                continue
            sides = [(r.team, p_bl, r.ask + float(kalshi_fee(np.array([r.ask]))[0]))]
        elif r.venue == "polyus":
            from lolbot.polyus import taker_fee
            if not (r.ask - r.bid <= 0.15):  # empty or one-sided book: no executable price
                continue
            sides = [(r.team, p_bl, r.ask + taker_fee(r.ask)), (r.opponent, 1 - p_bl, (1 - r.bid) + taker_fee(1 - r.bid))]
        else:
            ask0 = r.ask if pd.notna(r.ask) else mid + 0.01
            ask1 = (1 - r.bid) if pd.notna(r.bid) else (1 - mid) + 0.01
            sides = [(r.team, p_bl, ask0), (r.opponent, 1 - p_bl, ask1)]
        for team, p, cost in sides:
            edge = p - cost
            ok_scope = s["scope"] == "all" or r.league not in MAJOR_LEAGUES
            pick = bool(edge >= s["min_edge"] and ok_scope and 0.02 < cost < 0.98
                        and (include_openers or not r.opener) and not r.stale_team and not r.reg_bo5
                        and not r.busy_team and not r.unconfirmed and not r.bo2)
            # Eighth Kelly, cap 2.5% (halved 2026-12-22: H30, entry timing on Kalshi Jan-Jun, failed;
            # docs/strategy_2027.md section 6).
            frac = min(0.025, max(0.0, 0.125 * edge / (1 - cost))) if pick else 0.0
            # H35 (adopted by the user 2026-12-22): entries 24-48 h before the start at half stake.
            lead = (r.start - now).total_seconds() / 3600
            if lead > 24:
                frac *= 0.5
            alt, alt_market = None, None
            if r.venue == "kalshi" and (r.event, r.opponent) in k_bid:
                ob, alt_market = k_bid[(r.event, r.opponent)]
                alt = 1 - ob + float(kalshi_fee(np.array([1 - ob]))[0])
            use_alt = alt is not None and alt < cost - 1e-9
            out.append({"ts": now.isoformat(timespec="seconds"), "venue": r.venue, "market": r.market,
                        "event": r.event, "team": team,
                        "vs": r.opponent if team == r.team else r.team, "league": r.league,
                        "start": r.start.isoformat(), "p_model": round(float(r.p_model if team == r.team else 1 - r.p_model), 4),
                        "market_mid": round(float(mid if team == r.team else 1 - mid), 4), "p_blend": round(float(p), 4),
                        "cost": round(float(alt if use_alt else cost), 4), "yes_cost": round(float(cost), 4),
                        "route": "no_opponent" if use_alt else "direct",
                        "route_market": alt_market if use_alt else r.market, "best_of": int(r.best_of),
                        "bid": round(float(r.bid), 4), "ask": round(float(r.ask), 4), "edge": round(float(edge), 4), "pick": pick,
                        "stake": round(bankroll * frac, 2), "outcome_index": 0 if team == r.team else 1,
                        "opener": bool(r.opener), "reg_bo5": bool(r.reg_bo5), "busy_team": bool(r.busy_team), "stale_team": bool(r.stale_team), "bo2": bool(r.bo2),
                        "major": r.league in MAJOR_LEAGUES, "unconfirmed": bool(r.unconfirmed),
                        "lead_h": round(float((r.start - now).total_seconds() / 3600), 2),
                        "alt_route_cost": None if alt is None else round(alt, 4),
                        "won": (float(r.sim_won) if team == r.team else 1 - float(r.sim_won)) if simulate else None})
    res = pd.DataFrame(out)
    if res.empty:
        return res
    show = res.sort_values(["pick", "edge"], ascending=False)
    print(show[["venue", "team", "vs", "league", "start", "p_model", "market_mid", "p_blend", "cost", "edge", "pick",
                "stake"]].to_string(index=False))
    if log:
        PAPER.mkdir(parents=True, exist_ok=True)
        # Runs are every 10 minutes: keep the full record once per match (the run 5.5-6.5 h
        # before the start, the old fixed-6 h decision) plus every row that is a pick.
        lead = (pd.to_datetime(res["start"], utc=True) - now).dt.total_seconds() / 3600
        with open(PAPER / "considered.jsonl", "a", encoding="utf-8") as f:
            for rec in res[res["pick"] | ((lead >= 5.5) & (lead < 6.5) & (now.minute < 10))].to_dict("records"):
                f.write(json.dumps(rec) + "\n")
        # One pick per venue and series (event): the first time the edge appears is the bet
        # (H27 entry timing); later runs never add a second bet on the same series.
        pf = PAPER / "picks.jsonl"
        key = lambda d: (d["venue"], d.get("event") or d["market"])
        seen = {key(d) for d in (json.loads(x) for x in pf.read_text(encoding="utf-8").splitlines() if x.strip())} if pf.exists() else set()
        n_new = 0
        with open(pf, "a", encoding="utf-8") as f:
            for rec in res[res["pick"]].sort_values("edge", ascending=False).to_dict("records"):
                if key(rec) in seen:
                    continue
                seen.add(key(rec))
                f.write(json.dumps(rec) + "\n")
                n_new += 1
        print(f"logged {n_new} new paper picks ({int(res['pick'].sum()) - n_new} already logged) -> {pf} (no orders placed)")
    return res


def settle() -> None:
    """Fill in results for logged paper picks from public market data."""
    f = PAPER / "picks.jsonl"
    if not f.exists():
        print("no paper picks yet")
        return
    picks_ = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    done_f = PAPER / "settled.jsonl"
    done = {(d["market"], d["team"], d["ts"]) for d in
            (json.loads(x) for x in done_f.read_text(encoding="utf-8").splitlines() if x.strip())} if done_f.exists() else set()
    new = []
    for p in picks_:
        if (p["market"], p["team"], p["ts"]) in done:
            continue
        won = None
        try:
            if p["venue"] == "kalshi":
                m = _get(f"https://api.elections.kalshi.com/trade-api/v2/markets/{p['market']}")["market"]
                if m.get("result") in ("yes", "no"):
                    won = 1.0 if m["result"] == "yes" else 0.0
                elif m.get("result") == "scalar" and m.get("settlement_value_dollars") not in (None, ""):
                    won = float(m["settlement_value_dollars"])  # voided or drawn: fair-price settlement
            elif p["venue"] == "polyus":
                st = _get(f"https://gateway.polymarket.us/v1/markets/{p['market']}/settlement").get("settlement")
                if st is not None and 0 <= float(st) <= 1:  # between 0 and 1 = void or draw
                    won = float(st) if p["outcome_index"] == 0 else 1.0 - float(st)
            else:
                m = _get(f"https://gamma-api.polymarket.com/markets/{p['market']}")
                if m.get("closed"):
                    px = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
                    if px and max(px) > 0.99:
                        won = 1.0 if px[p["outcome_index"]] > 0.99 else 0.0
        except Exception as e:
            print(f"  {p['market']}: {e}")
        if won is not None:
            new.append({**p, "won": won, "void": won not in (0.0, 1.0), "pnl_per_contract": won - p["cost"]})
    if new:
        with open(done_f, "a", encoding="utf-8") as fh:
            for d in new:
                fh.write(json.dumps(d) + "\n")
    allp = [json.loads(x) for x in done_f.read_text(encoding="utf-8").splitlines() if x.strip()] if done_f.exists() else []
    if allp:
        d = pd.DataFrame(allp)
        print(f"settled paper picks: {len(d)}, flat-stake ROI {(d['won'] - d['cost']).sum() / d['cost'].sum():+.1%}, "
              f"won {d['won'].mean():.0%}; staked P&L {(d['stake'] * (d['won'] / d['cost'] - 1)).sum():+.2f}")
    print(f"{len(new)} newly settled; {len(picks_) - len(allp)} still open")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["replay", "strategy", "picks", "settle"])
    ap.add_argument("--date", default="2026-08-15")
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--min-lead", type=float, default=4.0, help="hours before start (earliest bet)")
    ap.add_argument("--max-lead", type=float, default=8.0, help="hours before start (latest bet)")
    ap.add_argument("--bankroll", type=float, default=100.0, help="for stake suggestions only")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--simulate", default=None, metavar="ISO_TIME",
                    help="end-to-end test: run picks as of a past moment with archived Kalshi prices")
    ap.add_argument("--include-openers", action="store_true",
                    help="allow picks in a league's first 4 weeks (untested in the backtest)")
    a = ap.parse_args(argv)
    if a.what == "replay":
        replay(a.date, a.days)
    elif a.what == "strategy":
        write_strategy()
    elif a.what == "picks":
        res = picks(a.min_lead, a.max_lead, a.bankroll, not a.no_log, a.include_openers, a.simulate)
        if a.simulate and len(res) and res["pick"].any():
            p = res[res["pick"]]
            print(f"simulated picks: {len(p)}, won {p['won'].mean():.0%}, flat ROI {(p['won'] - p['cost']).sum() / p['cost'].sum():+.1%}")
    else:
        settle()
    return 0


if __name__ == "__main__":
    from lolbot.runs import track
    if sys.argv[1:2] == ["picks"] and "--simulate" not in sys.argv:
        with track("paper-picks"):
            sys.exit(main())
    sys.exit(main())
