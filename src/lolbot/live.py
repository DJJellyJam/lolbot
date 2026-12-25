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
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from lolbot import alerts, bmodel, input_check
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


SCHED_MAX_AGE_H = 3.0  # an older Leaguepedia schedule may miss a finished, moved or cancelled match: no picks (user, 2026-12-24)
SCHED_NEEDS = ("Team1", "Team2", "start", "BestOf", "tournament", "Winner", "Team1Score", "Team2Score", "MatchId")


def load_schedule(now: pd.Timestamp) -> tuple[pd.DataFrame | None, str | None]:
    """(Leaguepedia schedule or None, why it can't carry the guards or None). The guards need it readable and refreshed successfully
    within SCHED_MAX_AGE_H (leaguepedia.recent_schedule writes the time)."""
    d = ROOT / "data" / "leaguepedia"
    try:
        rs = pd.read_parquet(d / "schedule_recent.parquet")
        gone = [c for c in SCHED_NEEDS if c not in rs]
        if gone or rs["start"].dt.tz is None:
            raise ValueError(f"columns missing: {gone}" if gone else "start times without a time zone")
    except Exception as e:
        return None, f"the Leaguepedia schedule can't be read ({type(e).__name__}: {str(e)[:120]})"
    try:
        t = pd.Timestamp(json.loads((d / "schedule_recent.json").read_text(encoding="utf-8"))["refreshed"])
        age = (now - t).total_seconds() / 3600
    except Exception as e:
        return rs, f"the time of the last successful schedule refresh is missing ({type(e).__name__})"
    if not -0.1 <= age <= SCHED_MAX_AGE_H:  # (a time in the future means a wrong clock)
        return rs, f"the Leaguepedia schedule was last refreshed {age:.1f} h ago ({t:%Y-%m-%d %H:%M} UTC; limit {SCHED_MAX_AGE_H:.0f} h)"
    return rs, None


def to_play(rs: pd.DataFrame | None, now: pd.Timestamp) -> pd.DataFrame | None:
    """The schedule without finished, forfeited and annulled matches: only a match that is still to be played can confirm a market."""
    if rs is None:
        return None
    from lolbot.freshguard import _flag, finished
    s = rs[(rs["start"] > now - pd.Timedelta(days=1))]
    s = s.drop(index=finished(s, now).index)
    for c in ("FF", "IsNullified"):
        if c in s:
            s = s[~s[c].map(_flag).to_numpy(bool)]
    return s


def with_keys(rs: pd.DataFrame, idx: dict) -> pd.DataFrame:
    """Adds the two teams' keys (None: name not known)."""
    key = {n: map_team(n, idx)[0] if isinstance(n, str) else None for n in pd.unique(pd.concat([rs["Team1"], rs["Team2"]]))}
    k = lambda c: pd.Series([key.get(n) for n in rs[c]], index=rs.index, dtype=object)
    return rs.assign(k1=k("Team1"), k2=k("Team2"))


def near_rows(mk: pd.DataFrame, idx: dict, rs: pd.DataFrame | None, value, window_h: float) -> list:
    """Per market row: value(schedule row) of the nearest schedule row for the same two teams within window_h, else None."""
    sched: dict = {}
    if rs is not None and "k1" not in rs:
        rs = with_keys(rs, idx)
    for r in rs.itertuples(index=False) if rs is not None else ():
        a, b, v = r.k1, r.k2, value(r)
        if a and b and v is not None:
            sched.setdefault(frozenset((a, b)), []).append((r.start, v))
    out = []
    for r in mk.itertuples(index=False):
        cand = [(abs((s - r.start).total_seconds()), v) for s, v in sched.get(frozenset((r.team_key, r.opp_key)), [])
                if pd.notna(r.start) and abs((s - r.start).total_seconds()) <= window_h * 3600]
        out.append(min(cand, key=lambda x: x[0])[1] if cand else None)
    return out


def playoff_flags(mk: pd.DataFrame, idx: dict, rs: pd.DataFrame | None, window_h: float = 12) -> list[bool]:
    """Per market row: playoff stage named in the market's league text, else the Leaguepedia schedule row for the same team pair within 12h."""
    near = near_rows(mk, idx, rs, lambda r: is_playoff_stage(r.tournament, r.MatchId), window_h)
    return [is_playoff_stage(getattr(r, "league_text", None), None) or bool(n) for r, n in zip(mk.itertuples(index=False), near)]


def schedule_best_of(mk: pd.DataFrame, idx: dict, rs: pd.DataFrame | None, window_h: float = 12) -> list:
    """Per market row: BestOf from the Leaguepedia schedule row for the same team pair within
    12 h, else None. Kalshi and Polymarket US titles do not state the best-of."""
    def bo(r):
        try:
            return int(r.BestOf) if int(r.BestOf) in (1, 2, 3, 5) else None
        except (TypeError, ValueError):
            return None
    return near_rows(mk, idx, rs, bo, window_h)


# OE "leagues" that are events, not a team's home league (international, cups, invitationals).
# A team's last OE game is often one of these (e.g. DCGI in October), so a January LCK match
# would otherwise be labeled as that event.
EVENT_LEAGUES = {"WLDs", "MSI", "FST", "EWC", "KeSPA Cup", "DCup", "DCGI", "WSCI", "WLRQ", "ASI", "AC",
                 "CCWS", "IC", "EM"}


def schedule_league(mk: pd.DataFrame, idx: dict, rs: pd.DataFrame | None, window_h: float = 12) -> list:
    """Per market row: the OE league of the Leaguepedia tournament for the same team pair
    within 12 h (lp_bridge.league_map), else None. This is the series' own league, as in the
    backtest; the fallback (the team's home league) is used when the schedule has no row."""
    from lolbot.lp_bridge import _league_token, league_map
    mf = ROOT / "data" / "leaguepedia" / "bridge_maps.json"
    lm = league_map(json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {})
    return near_rows(mk, idx, rs, lambda r: lm.get(_league_token(r.tournament)), window_h)


def _last_lineup(games: pd.DataFrame, team_key: str, before: pd.Timestamp) -> list:
    g = games[(games["date"] < before) & ((games["blue_key"] == team_key) | (games["red_key"] == team_key))]
    if g.empty:
        return [None] * 5
    r = g.sort_values("date").iloc[-1]
    s = "blue" if r["blue_key"] == team_key else "red"
    return [r[f"{s}_{p}"] for p in POS]


_ADJ: dict = {}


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

def _overlap(assumed: list, last: list) -> float:
    """Players kept from the last lineup; 5 when no lineup is known (as in training). Empty slots can be None or NaN."""
    a, b = ({x for x in lu if isinstance(x, str)} for lu in (assumed, last))
    return float(len(a & b)) if a else 5.0


def _rounds(m: pd.DataFrame) -> list[set]:
    """Match ids in groups; no team is twice in a group."""
    out: list[tuple[set, set]] = []
    for g, a, b in zip(m["gameid"], m["team_a"], m["team_b"]):
        for ids, teams in out:
            if a not in teams and b not in teams:
                break
        else:
            ids, teams = set(), set()
            out.append((ids, teams))
        ids.add(g)
        teams |= {a, b}
    return [ids for ids, _ in out]


def features_for(matchups: pd.DataFrame, asof: pd.Timestamp, games: pd.DataFrame, tg: pd.DataFrame,
                 pg: pd.DataFrame, states: pd.DataFrame | None = None, use_roster: bool = True, model: str = "trpr", guess=None) -> pd.DataFrame:
    """matchups: team_a, team_b (OE keys), start (UTC), best_of, league. Team A is put on
    blue; predictions are made side-neutral afterwards. Only data before `asof` is used.
    guess(m, line-ups) may replace the assumed line-ups (shadow of lolbot.lineup_guess)."""
    games = games[games["date"] < asof]
    tg = tg[tg["date"] < asof]
    pg = pg[pg["date"] < asof]
    m = matchups.reset_index(drop=True).copy()
    m["gameid"] = [f"live:{i}" for i in range(len(m))]
    m["series_id"] = m["gameid"]
    m["start"] = pd.to_datetime(m["start"], utc=True).astype(games["date"].dtype)  # a mix of time units would lose the date type

    # 1) team form: append result-less team-game rows, run the same team_form.
    syn_tg = pd.concat([
        pd.DataFrame({"gameid": m["gameid"], "team_key": m["team_a"], "side": "Blue", "date": m["start"]}),
        pd.DataFrame({"gameid": m["gameid"], "team_key": m["team_b"], "side": "Red", "date": m["start"]}),
    ])
    b = model == "bavg"
    mine = tg[tg["team_key"].isin(set(m["team_a"]) | set(m["team_b"]))]  # form is per team: the others aren't needed
    # A team's second upcoming match must not count the first, unplayed one as a game (fixed 2026-12-23, part N):
    # matches are split into rounds in which every team appears once.
    rnd = _rounds(m)
    form = pd.concat([team_form(pd.concat([mine, syn_tg[syn_tg["gameid"].isin(ids)]], ignore_index=True), bmodel.HL_TEAM if b else None)
                      .loc[lambda d: d["gameid"].isin(ids)] for ids in rnd])
    fcols = [c for c in form.columns if c.startswith("f_")]
    blue = form[form["side"] == "Blue"].set_index("gameid")[fcols]
    red = form[form["side"] == "Red"].set_index("gameid")[fcols]
    out = m.set_index("gameid")[["series_id", "team_a", "team_b", "start", "best_of", "league"]].copy()
    for c in fcols:
        out[f"blue_{c[2:]}"] = blue[c]
        out[f"red_{c[2:]}"] = red[c]
        out[f"diff_{c[2:]}"] = blue[c] - red[c]

    # 2) player form for each team's last lineup.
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
        k = (asof, len(games), len(pg), len(rc), str(sorted((str(a), str(x)) for a, x in raw.items())))
        if k not in _ADJ:  # the second model asks the same question in the same run
            _ADJ.clear()
            _ADJ[k] = _roster_adjust_many(raw, games, pg, rc, asof)
        adj = _ADJ[k]
    if guess is not None:
        adj = guess(m, adj)
    # A guessed line-up of a team without any known game: 5, as in training (with the primary's rule such a team has no line-up at all).
    ov = {k: 5.0 if guess is not None and not any(isinstance(x, str) for x in raw[k]) else _overlap(adj[k], raw[k]) for k in raw}
    for r in m.itertuples(index=False):
        ka, kb = (r.gameid, "Blue", r.team_a), (r.gameid, "Red", r.team_b)
        la, lb = adj[ka], adj[kb]
        overlap[r.gameid] = (ov[ka], ov[kb])
        lineups[r.gameid] = (la, lb)
        for side, team, lu in (("Blue", r.team_a, la), ("Red", r.team_b, lb)):
            for pos, pk in zip(POS, lu):
                if isinstance(pk, str):
                    tgt.append((r.gameid, side, r.start, team, pk))
    if states is None:
        states = player_states(pg[pg["player_key"].isin({x[4] for x in tgt})], bmodel.HL_PLAYER if b else None)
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
    if b:
        rt = bmodel.rate_upcoming(games, tg, syn_g).loc[out.index]
        out[list(rt.columns)] = rt
    else:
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
        teams = set(m["team_a"]) | set(m["team_b"])
        g2 = games[games["blue_key"].isin(teams) | games["red_key"].isin(teams)]  # patch results are per team
        pf = pd.concat([patch_features(pd.concat([g2, syn_p[syn_p["gameid"].isin(ids)]], ignore_index=True)).loc[lambda d: d["gameid"].isin(ids)]
                        for ids in rnd]).set_index("gameid")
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


def from_kept(kept: dict, x: pd.DataFrame, best_of: int) -> np.ndarray:
    """Series probability of the reference model from stored inputs and a stored model (lolbot.input_check)."""
    b = lgb.Booster(model_str=kept["text"])
    X = x[b.feature_name()]
    _, p = _predict(b, X, [c for c in X.columns if c.startswith("diff_")], b.num_trees())
    raw = series_prob(p, np.full(len(p), best_of))
    if str(best_of) not in kept["platt"]:
        return raw
    c, i = kept["platt"][str(best_of)]
    q = np.clip(raw, 1e-4, 1 - 1e-4)
    return 1 / (1 + np.exp(-(c * np.log(q / (1 - q)) + i)))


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
    for wait in (2, 6, None):  # a blip, a rate limit or a busy server is tried again; anything else fails at once
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if wait is None or not (e.code == 429 or e.code >= 500):
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if wait is None:
                raise
        time.sleep(wait)


from lolbot.fsio import append_jsonl, only_one, read_jsonl  # noqa: E402
from lolbot.price_logger import _RULES_RE, kalshi_start, parse_kalshi_book, parse_polyus_book  # noqa: E402


def open_kalshi() -> pd.DataFrame:
    rows, cursor, known, guessed = [], None, 0, 0
    while True:
        p = {"series_ticker": "KXLOLGAME", "status": "open", "limit": 1000}
        if cursor:
            p["cursor"] = cursor
        d = _get("https://api.elections.kalshi.com/trade-api/v2/markets", p)
        if not isinstance(d.get("markets"), list):
            raise ValueError("the answer has no list 'markets': the format has changed")
        for m in d["markets"]:
            mm = _RULES_RE.search(m.get("rules_primary") or "")
            start, how = kalshi_start(m)
            known += "yes_bid_dollars" in m and "yes_ask_dollars" in m
            guessed += how != "rules"
            rows.append({"venue": "kalshi", "market": m["ticker"], "event": m["event_ticker"],
                         "team": m.get("yes_sub_title"), "league_text": mm["league"] if mm else None,
                         "start": start, "bid": float(m.get("yes_bid_dollars") or 0),
                         "ask": float(m.get("yes_ask_dollars") or 0), "best_of": None, "opened": m.get("open_time")})
        cursor = d.get("cursor")
        if not cursor:
            break
    k = pd.DataFrame(rows)
    if k.empty:
        return k
    if known < len(k) / 2 or (k["ask"] > 1).any() or (k["bid"] > 1).any():
        raise ValueError("prices are missing or not in dollars: the format has changed")
    if guessed > len(k) / 2:
        raise ValueError("the rules text no longer states the start time: the format has changed")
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
                             "ask": float(ask) if ask else np.nan, "best_of": int(mm.group(3)), "opened": m.get("createdAt")})
        if len(evs) < 50:
            break
        offset += 50
    return pd.DataFrame(rows)


def open_polyus() -> pd.DataFrame:
    """Polymarket US open LoL match markets with best bid/ask of the long (YES) side."""
    rows, offset, failed = [], 0, []
    base = "https://gateway.polymarket.us"
    while offset <= 5000:
        evs = _get(f"{base}/v1/events", {"seriesId": 33, "closed": "false", "limit": 50, "offset": offset}).get("events")
        if not isinstance(evs, list):
            raise ValueError("the answer has no list 'events': the format has changed")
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
                    b = _get(f"{base}/v1/markets/{m['slug']}/bbo")["marketData"]
                    bid = float((b.get("bestBid") or {}).get("value") or "nan")
                    ask = float((b.get("bestAsk") or {}).get("value") or "nan")
                except Exception as e:
                    bid = ask = np.nan
                    failed.append(repr(e)[:120])
                start = pd.to_datetime(e.get("startTime") or m.get("gameStartTime") or e.get("startDate"), utc=True, errors="coerce")
                rows.append({"venue": "polyus", "market": m["slug"], "event": e.get("slug"), "team": lo[0],
                             "opponent": sh[0], "league_text": None, "start": start, "bid": bid, "ask": ask,
                             "p_mkt": (bid + ask) / 2, "best_of": None, "opened": m.get("createdAt") or e.get("createdAt")})
        if len(evs) < 50:
            break
        offset += 50
    if failed and len(failed) > len(rows) / 2:
        raise ValueError(f"{len(failed)} of {len(rows)} quotes can't be read, e.g. {failed[0]}")
    out = pd.DataFrame(rows)
    if len(out) and ((out["ask"] > 1).any() or (out["bid"] > 1).any()):
        raise ValueError("prices are not in dollars: the format has changed")
    return out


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


MAX_SPREAD = 0.15
LINEUP_START_S = 200  # the line-up shadow isn't started later than this in a run
MAX_RUN_S = 360  # prices older than this when the run has finished are not logged and never picked


def opener_flags(games: pd.DataFrame, leagues, starts, now: pd.Timestamp) -> list[bool]:
    """True while a league's season is less than 4 weeks old. The season is the year of the match, not of today (until 2026-12-24
    a January match looked at on December 31 counted as last season's and wasn't blocked)."""
    first = games.groupby([games["league"], games["date"].dt.year])["date"].min().to_dict()
    return [(lg, s.year) not in first or now - first[(lg, s.year)] < pd.Timedelta(days=28) for lg, s in zip(leagues, starts)]


def usable(bid: float, ask: float) -> bool:
    """Both sides quoted, spread 15c or less (the usable-quote rule of the backtest)."""
    return bool(pd.notna(bid) and pd.notna(ask) and bid > 0 and 0 < ask < 1 and ask - bid <= MAX_SPREAD)


def kalshi_view(kalshi: pd.DataFrame | None, team: str, opp: str, start: pd.Timestamp) -> tuple[bool | None, float | None]:
    """(is Kalshi quoting this match, its mid for `team`). Either of the match's two contracts counts.
    kalshi: open Kalshi rows with team_key / opp_key; None = Kalshi could not be read, so unknown."""
    if kalshi is None:
        return None, None
    if kalshi.empty:
        return False, None
    near = kalshi[(kalshi["start"] - start).abs() <= pd.Timedelta(hours=12)]
    for a, b, flip in ((team, opp, False), (opp, team, True)):
        for q in near[(near["team_key"] == a) & (near["opp_key"] == b)].itertuples(index=False):
            if usable(q.bid, q.ask):
                m = (q.bid + q.ask) / 2
                return True, round(float(1 - m if flip else m), 4)
    return False, None


def busy_matches(sched: pd.DataFrame, now: pd.Timestamp, key) -> list[tuple[frozenset, pd.Timestamp]]:
    """Matches still to be played or being played: on the schedule from 3 days ago on without a result. (Finished ones are the freshness
    guard's business.) Until 2026-12-24 it was 12 h: a match whose result was entered later than that was seen by neither guard."""
    from lolbot.freshguard import finished
    s = sched[sched["start"] > now - pd.Timedelta(hours=72)]
    s = s.drop(index=finished(s, now).index)
    for c in ("FF", "IsNullified"):  # forfeited or annulled: nothing will be played
        if c in s:
            s = s[~s[c].astype(str).str.strip().isin(["1", "2", "True"])]
    return [(frozenset((key(x.Team1), key(x.Team2))), x.start) for x in s.itertuples(index=False)]


def is_busy(other: list, team: str, opp: str, start: pd.Timestamp) -> bool:
    """Does either team have another match before this one?"""
    return any((team in pr or opp in pr) and pr != frozenset((team, opp)) and st < start - pd.Timedelta(minutes=30)
               for pr, st in other)


def rows_to_log(recs: list[dict], old: list[dict]) -> list[dict]:
    """New rows for considered.jsonl. Each market side is written once as kind "all_series" (the first
    run 5.5-6.5 h before the start), and each series' first pick once per venue as kind "pick"."""
    side = lambda d: ("all_series", d["venue"], d["market"], d["team"])
    ser = lambda d: ("pick", d["venue"], d.get("event") or d["market"])
    seen = {(ser if d.get("kind") == "pick" else side)(d) for d in old}
    out = []
    for d in recs:
        if 5.5 <= d["lead_h"] < 6.5 and side(d) not in seen:
            seen.add(side(d))
            out.append({"kind": "all_series", **d})
    for d in sorted((d for d in recs if d["pick"]), key=lambda d: -d["edge"]):
        if ser(d) not in seen:
            seen.add(ser(d))
            out.append({"kind": "pick", **d})
    return out


def first_per_series(recs: list[dict], old: list[dict]) -> list[dict]:
    """The best-edge record per venue and series that is not in `old` yet."""
    key = lambda d: (d["venue"], d.get("event") or d["market"])
    seen, out = {key(d) for d in old}, []
    for d in sorted(recs, key=lambda d: -d["edge"]):
        if key(d) not in seen:
            seen.add(key(d))
            out.append(d)
    return out


def dollars_within(levels: list, price: float, tick: float) -> float:
    """Dollars that buy every offer up to price + tick. levels: [price per contract, contracts]."""
    return round(sum(p * q for p, q in levels if p and q and p <= price + tick + 1e-9), 2)


def offers(d: dict) -> list:
    """Every offer that buys this pick on its booked route now: [price per contract, contracts], best first."""
    if d["venue"] == "polyus":
        b = parse_polyus_book(_get(f"https://gateway.polymarket.us/v1/markets/{d['market']}/book"))
        lv = b["asks"] if d["outcome_index"] == 0 else [[1 - p, q] for p, q in b["bids"] if p is not None]
    else:
        b = parse_kalshi_book(_get(f"https://api.elections.kalshi.com/trade-api/v2/markets/{d['route_market']}/orderbook"))
        side = b["yes_bids"] if d["route"] == "no_opponent" else b["no_bids"]  # a bid for one side offers the other
        lv = [[1 - p, q] for p, q in side if p is not None]
    return sorted([p, q] for p, q in lv if p is not None and q)


def add_depth(d: dict) -> dict:
    """Order book at the pick: dollars available at the signal price and within 1c and 2c of it
    (before fees). Failure is recorded, never raised."""
    if d["venue"] not in ("polyus", "kalshi"):
        return d
    try:
        lv = offers(d)
        return {**d, "book_best": round(lv[0][0], 4) if lv else None, "book_ts": _clock().isoformat(timespec="seconds"),
                "ladder": [[round(p, 4), q] for p, q in lv if p <= d["price"] + 0.02 + 1e-9],  # offers up to 2c worse
                **{f"usd_{c}c": dollars_within(lv, d["price"], c / 100) for c in (0, 1, 2)}}
    except Exception as e:  # depth is a measurement, not a condition
        return {**d, "book_error": str(e)[:200], "book_ts": _clock().isoformat(timespec="seconds")}


# Fill check (user, 2026-12-24): the backtest buys 2 minutes after the signal, so the book of every pick is read again about 2 minutes later.
# That price is the season's main result, the signal price is reported beside it.
FILL_AFTER_S, FILL_LATE_S, FILL_GIVE_UP_S = 120, 300, 1200
FILL_LOGS = ("picks", "shadow_picks", "reference_picks", "lineup_picks")
fill_key = lambda d: (d["venue"], d["market"], d["team"], d["ts"])


def read_fill(d: dict) -> dict:
    """The book now: best offer on the pick's route, its cost with the fee, dollars at it and up to 1c and 2c worse, and dollars still
    on offer within 1c of the signal price."""
    from lolbot.backtest import kalshi_fee
    from lolbot.polyus import taker_fee
    lv = offers(d)
    if not lv or not 0 < lv[0][0] < 1:
        return {"status": "no offer"}
    p = float(lv[0][0])
    fee = float(kalshi_fee(np.array([p]))[0]) if d["venue"] == "kalshi" else float(taker_fee(p))
    return {"status": "ok", "price_2m": round(p, 4), "cost_2m": round(p + fee, 4), "ladder_2m": [[round(a, 4), q] for a, q in lv if a <= p + 0.02 + 1e-9],
            **{f"usd_{c}c_2m": dollars_within(lv, p, c / 100) for c in (0, 1, 2)}, "usd_signal_1c_2m": dollars_within(lv, d["price"], .01)}


def fill_check(sleep=time.sleep) -> int:
    """Second look at every pick, shadow and reference pick that has none yet -> <log>_fills.jsonl. Waits for the 2 minutes to pass. A book that
    can't be read is tried again by the next runs, for 20 minutes. Returns the number of rows written."""
    n = 0
    todo = []
    for name in FILL_LOGS:
        done = {fill_key(d) for d in read_jsonl(PAPER / f"{name}_fills.jsonl")}
        todo += [(pd.Timestamp(d.get("book_ts") or d["ts"]), name, d) for d in read_jsonl(PAPER / f"{name}.jsonl")
                 if d["venue"] in ("kalshi", "polyus") and fill_key(d) not in done]
    for t, name, d in sorted(todo, key=lambda x: x[0]):
        wait = FILL_AFTER_S - (_clock() - t).total_seconds()
        if wait > 0:
            sleep(min(wait, FILL_AFTER_S))
        late = (_clock() - t).total_seconds()
        try:
            row = read_fill(d) if late <= FILL_GIVE_UP_S else {"status": "not read"}
        except Exception as e:
            print(f"fill check {d['market']}: {type(e).__name__}: {str(e)[:150]}")
            if late <= FILL_GIVE_UP_S - 600:  # the next run can still try
                continue
            row = {"status": "not read", "error": str(e)[:200]}
        append_jsonl(PAPER / f"{name}_fills.jsonl", [{**{k: d[k] for k in ("venue", "market", "team", "ts")}, "fill_ts": _clock().isoformat(timespec="seconds"),
                                                      "delay_s": round(late), "late": late > FILL_LATE_S, "price_signal": d["price"], "cost_signal": d["cost"], **row}])
        n += 1
    if n:
        print(f"fill check: {n} picks looked at again about 2 minutes later")
    return n


def model_probs(model: str, mk: pd.DataFrame, mu: pd.DataFrame, now: pd.Timestamp, games, tg, pg, guess=None, kept: dict | None = None) -> tuple[list[float], list[dict], dict]:
    """Series win probability of each market row's team, from one of the two models; the inputs behind each match with
    what is off about them (input alarm); and the trained model. guess and kept: the line-up shadow, which uses the primary's trained model."""
    feats = features_for(mu, now, games, tg, pg, model=model, guess=guess)
    if guess is not None:
        pr = bmodel.predict_kept(feats, input_check.inputs(feats, model), kept)
    elif model == "bavg":
        kept = {}
        tr = bmodel.training_features()
        pr = bmodel.predict(feats, tr[tr["date"] < now], kept=kept)
    else:  # trains on games before `now` only; calibration is fitted on 2024-25
        b, (platt, shape) = final_model(now, pd.read_parquet(PROC / "game_features.parquet")), calibrators()
        pr = predict(feats, b, platt, shape)
        kept = {"text": b.model_to_string(), "platt": {str(k): [float(v.coef_[0][0]), float(v.intercept_[0])] for k, v in platt.items()}}
    pa = {(a, b): p for a, b, p in zip(pr["team_a"], pr["team_b"], pr["p_series_a"])}
    X = input_check.inputs(feats, model)
    # A Bo2 has no two-way probability (guard 7 skips it anyway): not an alarm.
    chk = [.5 if bo == 2 else p for p, bo in zip(pr["p_series_a"], pr["best_of"])]
    why = input_check.check(X, feats, chk, games, now, input_check.load()[model])
    num = lambda v: None if v is None or not np.isfinite(v) else float(v)
    nm = tg.sort_values("date").drop_duplicates("team_key", keep="last").set_index("team_key")["teamname"].to_dict()
    info = [{"ts": now.isoformat(timespec="seconds"), "model": model + ("+lineup" if guess is not None else ""), "match": f"{nm.get(a, a)} vs {nm.get(b, b)} {s:%Y-%m-%d %H:%M}", "team_a": a, "team_b": b, "start": s.isoformat(), "best_of": int(bo),
             "league": lg_, "p_game_a": num(g), "p_series_a": num(p), "lineup_a": [x if isinstance(x, str) else None for x in la],
             "lineup_b": [x if isinstance(x, str) else None for x in lb], "data_to": games["date"].max().isoformat(), "data_games": len(games), "why": w,
             "inputs": {c: num(v) for c, v in x.items()}}
            for a, b, s, bo, lg_, g, p, la, lb, w, x in zip(pr["team_a"], pr["team_b"], pr["start"], pr["best_of"], pr["league"], pr["p_game_a"], pr["p_series_a"],
                                                            pr["lineup_a"], pr["lineup_b"], why, X.to_dict("records"))]
    return [pa.get((a, b), 1 - pa.get((b, a), np.nan)) for a, b in zip(mk["team_key"], mk["opp_key"])], info, kept


def log_track(res: pd.DataFrame, pre: str, info: list[dict] | None = None, kept: dict | None = None) -> None:
    """Writes one model's rows. pre: "" for the primary model, "reference_" for the one that runs beside it, "lineup_" for the line-up shadow."""
    # NaN is not valid JSON
    recs = [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in d.items()} for d in res.to_dict("records")]
    # One pick per venue and series (event): the first time the edge appears is the bet
    # (H27 entry timing); later runs never add a second bet on the same series.
    pf, cf, sf_ = PAPER / f"{pre}picks.jsonl", PAPER / f"{pre}considered.jsonl", PAPER / "shadow_picks.jsonl"
    new = [add_depth(d) for d in first_per_series([d for d in recs if d["pick"]], read_jsonl(pf))]
    append_jsonl(pf, new)
    depth = {(d["venue"], d["market"], d["team"]): d for d in new}
    recs = [depth.get((d["venue"], d["market"], d["team"]), d) for d in recs]
    cons = rows_to_log(recs, read_jsonl(cf))
    append_jsonl(cf, cons)
    shadow = [] if pre else first_per_series([d for d in recs if d["shadow"]], read_jsonl(sf_))
    if info:  # what every logged number was made from, so it can be recomputed later
        input_check.log_inputs(info, kept, {frozenset((d["team_key"], d["opp_key"])) for d in [*new, *cons, *shadow]}, PAPER)
    if pre:
        print(f"{pre[:-1]} model: {len(new)} new picks -> {pf}")
        return
    # Shadow book (part L, B4; never a pick): the same rule for major leagues on Polymarket US, first
    # edge per series. "major_early" = Kalshi not quoting; openers are logged too, flagged `opener`.
    book = {False: "major_early", True: "major_kalshi_live", None: "major_kalshi_unknown"}
    shadow = [add_depth({"book": book[d["kalshi_live"]], **d}) for d in shadow]
    append_jsonl(sf_, shadow)
    print(f"logged {len(new)} new paper picks ({int(res['pick'].sum()) - len(new)} already logged) -> {pf}; "
          f"{len(shadow)} new shadow picks (no orders placed)")


def picks(min_lead: float, max_lead: float, bankroll: float, log: bool = True,
          include_openers: bool = False, simulate: str | None = None) -> pd.DataFrame:
    from lolbot.backtest import kalshi_fee
    from lolbot.evaluate import MAJOR_LEAGUES
    now = pd.Timestamp(simulate, tz="UTC") if simulate else _clock()
    if simulate:
        log = False  # a past-day simulation never writes to the paper log
    # Guards that can't run: matches are logged, nothing is picked, and ERRORS.txt says why (user, 2026-12-24).
    problems: list[str] = []
    alert = (lambda kind, text: alerts.raise_alert(kind, text, ROOT, now)) if log else (lambda kind, text: print("PROBLEM:", text))

    def guard(name, fn, fallback):
        """fn(), or the fallback plus a noted problem: a guard that crashes must never let a match through."""
        try:
            return fn()
        except Exception as e:
            problems.append(f"guard '{name}' failed: {type(e).__name__}: {str(e)[:150]}")
            return fallback
    sf = PAPER / "strategy.json"
    if not sf.exists():
        print("No frozen strategy yet: run `python -m lolbot.live strategy` first.")
        return pd.DataFrame()
    cfg = json.loads(sf.read_text(encoding="utf-8"))
    games = pd.read_parquet(PROC / "games.parquet")
    tg = pd.read_parquet(PROC / "team_games.parquet")
    pg = pd.read_parquet(PROC / "player_games.parquet")
    games, tg, pg = games[games["date"] < now], tg[tg["date"] < now], pg[pg["date"] < now]
    stale_d = (now - games["date"].max()).total_seconds() / 86400
    if stale_d > 2:
        print(f"WARNING: Oracle's Elixir data ends {games['date'].max():%Y-%m-%d} ({stale_d:.0f} days ago). "
              f"Refresh it (and rerun lolbot.data / features) before trusting predictions.")
    mk, read = [], set()
    sources = (("simulated kalshi", lambda: simulated_markets(now)),) if simulate else (
        ("kalshi", open_kalshi), ("polymarket", open_polymarket), ("polymarket_us", open_polyus))
    for name, fn in sources:
        try:
            mk.append(fn())
            read.add(name)
        except Exception as e:  # one venue failing must not stop the other
            alert(f"venue {name}", f"{name} could not be read, no picks there in this run: {type(e).__name__}: {str(e)[:200]}")
    mk = pd.concat([m for m in mk if len(m)], ignore_index=True) if any(len(m) for m in mk) else pd.DataFrame()
    print(f"open match markets: {len(mk)}")
    if mk.empty:
        return mk
    mk["start"] = pd.to_datetime(mk["start"], utc=True, errors="coerce")
    all_kalshi = mk[mk["venue"] == "kalshi"].copy() if ("kalshi" in read or simulate) else None
    if mk["start"].isna().any():
        print(f"WARNING: {int(mk['start'].isna().sum())} markets without a readable start time (skipped): "
              f"{mk.loc[mk['start'].isna(), 'market'].head(5).tolist()}")
    lead_h = (mk["start"] - now).dt.total_seconds() / 3600
    mk = mk[(lead_h >= min_lead) & (lead_h <= max_lead)].copy()
    print(f"starting in {min_lead}-{max_lead}h: {len(mk)}")
    if mk.empty:
        return mk
    idx = team_index(tg, now)
    rs, why = (None, None) if simulate else guard("schedule", lambda: load_schedule(now), (None, "the Leaguepedia schedule can't be read"))
    problems += [why] if why else []
    if not simulate:
        for n in ("bridge_maps.json", "team_aliases.json"):
            guard(n, lambda n=n: json.loads((ROOT / "data" / "leaguepedia" / n).read_text(encoding="utf-8")), None)
    ahead = guard("schedule", lambda: with_keys(to_play(rs, now), idx) if rs is not None else None, None)
    if all_kalshi is not None:
        kp = [map_pair(t, o, idx) for t, o in zip(all_kalshi["team"], all_kalshi["opponent"])]
        all_kalshi["team_key"], all_kalshi["opp_key"] = [p[0] for p in kp], [p[1] for p in kp]
    pairs = [map_pair(t, o, idx) for t, o in zip(mk["team"], mk["opponent"])]
    mk["team_key"] = [p[0] for p in pairs]
    mk["opp_key"] = [p[1] for p in pairs]
    unm = mk[mk["team_key"].isna() | mk["opp_key"].isna()]
    if len(unm):
        print("unmapped (skipped):", sorted(set(unm["team"]) | set(unm["opponent"]))[:20])
    mk = mk[mk["team_key"].notna() & mk["opp_key"].notna()].copy()
    if mk.empty:
        return mk
    none = [None] * len(mk)
    # Best-of: Polymarket titles say; Kalshi falls back to the same pairing on Polymarket, else 3.
    bo = {frozenset((a, b)): v for a, b, v in zip(mk["team_key"], mk["opp_key"], mk["best_of"]) if pd.notna(v)}
    lp_bo = guard("best-of", lambda: schedule_best_of(mk, idx, ahead), none)
    mk["bo_unknown"] = [not v and frozenset((a, b)) not in bo for a, b, v in zip(mk["team_key"], mk["opp_key"], lp_bo)]  # neither source says: Bo2 and Bo5 can't be ruled out
    mk["best_of"] = [bo.get(frozenset((a, b)), v if v else 3) for a, b, v in zip(mk["team_key"], mk["opp_key"], lp_bo)]
    mk["playoffs"] = guard("playoffs", lambda: playoff_flags(mk, idx, ahead), [False] * len(mk))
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
    ev = guard("league", lambda: schedule_league(mk, idx, ahead), none)
    mk["league"] = [e or idx[k].get("home", idx[k]["league"]) for e, k in zip(ev, mk["team_key"])]
    # Mapping confirmation (part H, 2026-12-22): pick only if Leaguepedia schedules this exact
    # pair within 6 h of the market's start in a covered competition whose league is one of the
    # two teams' home leagues or an event league. On 5,493 Kalshi markets of 2026 this halved
    # wrong maps (1.35% -> 0.66%) for 2.1 points more skips; 98.5% of right maps confirm.
    ev6 = guard("mapping confirmation", lambda: schedule_league(mk, idx, ahead, window_h=6), none)
    mk["unconfirmed"] = [not (e and (e in EVENT_LEAGUES or e in {idx[a].get("home"), idx[b].get("home")}))
                         for e, a, b in zip(ev6, mk["team_key"], mk["opp_key"])]
    # The market's start can lag the schedule (a match moved forward): the earlier of the two times counts, or a match that is
    # already being played could be picked.
    st6 = guard("start time", lambda: near_rows(mk, idx, ahead, lambda r: r.start, 6), none)
    mk["started"] = [s is not None and s < now + pd.Timedelta(hours=min_lead) for s in st6]
    if simulate:
        mk["unconfirmed"] = mk["bo_unknown"] = False  # the archive replay has no schedule as of then
    elif mk["unconfirmed"].any():
        print(f"mapping confirmation: {int(mk['unconfirmed'].sum())} market rows not confirmed by the schedule (skipped)")
    mu = (mk.assign(pair=[tuple(sorted((a, b))) for a, b in zip(mk["team_key"], mk["opp_key"])])
            .sort_values("start").drop_duplicates("pair"))
    mu = pd.DataFrame({"team_a": [p[0] for p in mu["pair"]], "team_b": [p[1] for p in mu["pair"]],
                       "start": mu["start"].to_numpy(), "best_of": mu["best_of"].astype(int).to_numpy(),
                       "league": mu["league"].to_numpy(),
                       "playoffs": mu["playoffs"].astype(bool).to_numpy()})
    # The primary model, and the reference model that runs beside it all season (part N): same markets and guards,
    # its own blend weights, picks and settlement (files reference_*.jsonl). A failing reference never stops the primary.
    primary, ref = cfg.get("model", LIVE_NAME), cfg.get("reference")
    tracks = [("", primary, *model_probs(primary, mk, mu, now, games, tg, pg), cfg["venues"])]
    if ref:
        try:
            tracks.append(("reference_", ref["model"], *model_probs(ref["model"], mk, mu, now, games, tg, pg), ref["venues"]))
        except Exception as e:
            print(f"reference model {ref.get('model')}: ERROR {e!r}")
    # Input alarm (user, 2026-12-24): each model's inputs against the backtest; a match with something off is skipped for that model.
    alarm = {(model, frozenset((d["team_a"], d["team_b"]))): d["why"] for _, model, _, info, _, _ in tracks for d in info if d["why"]}
    if alarm:
        print(f"input alarm: {len(alarm)} model/match pairs skipped: " + "; ".join(f"[{m}] {' vs '.join(sorted(t))}: {' | '.join(w)}" for (m, t), w in [((d["model"], (d["match"],)), d["why"]) for _, _, _, info, _, _ in tracks for d in info if d["why"]][:5]))
        if log:
            input_check.raise_alarms([d for _, _, _, info, _, _ in tracks for d in info if d["why"]], ROOT)
    # Freshness guard: one day of missing results costs +0.0076 series log loss (freshness
    # staleness test), about twice the roster-lineup gain. Per team (part L, 2026-12-23): a finished
    # Leaguepedia match of either team that is not in our games blocks the match, whatever newer games
    # other teams have. Busy-team guard (H27): so does another match of either team before this one.
    mk["stale_team"] = mk["busy_team"] = not simulate  # until the guards have run
    if rs is not None:
        def freshness():
            from lolbot.freshguard import bridge_names, covered_fn, missing
            names, cache = bridge_names(), {}
            key = lambda n: cache.setdefault(n, names[n] if names.get(n) in idx else map_team(n, idx)[0]) if isinstance(n, str) else None
            miss = missing(rs, games, key, now, covered_fn())
            late, other = (set(miss["k1"]) | set(miss["k2"])) - {None}, busy_matches(rs, now, key)
            return (mk["team_key"].isin(late) | mk["opp_key"].isin(late),
                    [is_busy(other, tk, ok_, s0) for tk, ok_, s0 in zip(mk["team_key"], mk["opp_key"], mk["start"])], len(miss))
        got = guard("freshness and busy teams", freshness, None)
        if got is not None:
            mk["stale_team"], mk["busy_team"], n_miss = got
            if mk["stale_team"].any():
                print(f"freshness guard: {int(mk['stale_team'].sum())} market rows skipped ({n_miss} finished matches not in the data)")
            if mk["busy_team"].any():
                print(f"busy-team guard: {int(mk['busy_team'].sum())} market rows skipped (a team plays another match first)")
    # Season-opener guard: the backtest never bet in a league's first 4 weeks (the rolling
    # rule needs 3 months of history) and on 2026 openers the model lost to the market
    # (log loss 0.654 vs 0.639). Openers are logged but never picked unless asked.
    mk["opener"] = guard("season opener", lambda: opener_flags(games, mk["league"], mk["start"], now), [True] * len(mk))
    mk["guard_failed"] = bool(problems)
    if problems:
        alert("guards " + re.sub(r"[\d.:-]+", "", " ".join(dict.fromkeys(problems)))[:300], "NO PICKS in this run, matches are only logged: " + "; ".join(dict.fromkeys(problems)))
    L = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
    # Cheapest route (H36; in the primary strategy by the user's decision, 2026-12-22): on Kalshi the
    # same outcome can also be bought as NO on the opponent's market, at 1 - that market's YES bid.
    # The signal and stake use the YES cost; the entry is booked at the cheaper of the two.
    k_bid = {(e, t): (b, m) for v, e, t, b, m in zip(mk["venue"], mk["event"], mk["team"], mk["bid"], mk["market"])
             if v == "kalshi" and pd.notna(b) and 0 < b < 1}
    # First time the price logger saw each market, and saw both sides quoted (part L).
    xf = ROOT / "data" / "prices" / "market_index.json"
    index = json.loads(xf.read_text(encoding="utf-8")) if xf.exists() else {}
    hours = lambda s: None if not s else round((now - pd.Timestamp(s)).total_seconds() / 3600, 2)
    def price_all(tracks) -> list[dict]:
        out: list[dict] = []
        todo = [(pre, model, strat, r) for pre, model, p, _, _, strat in tracks for r in mk.assign(p_model=p).itertuples(index=False)]
        for pre, model, strat, r in todo:
            off = (model, frozenset((r.team_key, r.opp_key))) in alarm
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
                from lolbot.polyus import API_TAKER_THETA, taker_fee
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
                signal = bool(edge >= s["min_edge"] and 0.02 < cost < 0.98 and not r.stale_team and not r.reg_bo5
                              and not r.busy_team and not r.unconfirmed and not r.bo2 and not r.bo_unknown and not r.started and not r.guard_failed and not off)
                pick = signal and ok_scope and (include_openers or not r.opener)
                k_live, k_mid = kalshi_view(all_kalshi, r.team_key, r.opp_key, r.start)
                seen_at = index.get(f"{'polymarket_us' if r.venue == 'polyus' else r.venue}|{r.market}", {})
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
                price = (1 - ob) if use_alt else (r.ask if team == r.team else 1 - r.bid)
                b0 = r.ask if team == r.team else 1 - r.bid
                out.append({"track": pre, "model": model, "ts": now.isoformat(timespec="seconds"), "venue": r.venue, "market": r.market,
                            "event": r.event, "team": team,
                            "vs": r.opponent if team == r.team else r.team, "league": r.league,
                            "start": r.start.isoformat(), "team_key": r.team_key if team == r.team else r.opp_key,
                            "opp_key": r.opp_key if team == r.team else r.team_key, "p_model": round(float(r.p_model if team == r.team else 1 - r.p_model), 4),
                            "market_mid": round(float(mid if team == r.team else 1 - mid), 4), "p_blend": round(float(p), 4),
                            "cost": round(float(alt if use_alt else cost), 4), "yes_cost": round(float(cost), 4),
                            "route": "no_opponent" if use_alt else "direct",
                            "route_market": alt_market if use_alt else r.market, "best_of": int(r.best_of),
                            "bid": round(float(r.bid), 4), "ask": round(float(r.ask), 4), "edge": round(float(edge), 4), "pick": pick,
                            "stake": round(bankroll * frac, 2), "outcome_index": 0 if team == r.team else 1,
                            "opener": bool(r.opener), "reg_bo5": bool(r.reg_bo5), "busy_team": bool(r.busy_team), "stale_team": bool(r.stale_team), "bo2": bool(r.bo2),
                            "major": r.league in MAJOR_LEAGUES, "unconfirmed": bool(r.unconfirmed), "input_alarm": off,
                            "bo_unknown": bool(r.bo_unknown), "started": bool(r.started), "guard_failed": bool(r.guard_failed),
                            "lead_h": round(float((r.start - now).total_seconds() / 3600), 2),
                            "cost_api": round(float(b0 + taker_fee(b0, API_TAKER_THETA)), 4) if r.venue == "polyus" else None,  # at the API fee, for the record
                            "alt_route_cost": None if alt is None else round(alt, 4),
                            "price": round(float(price), 4),  # before the fee, at the route that is booked
                            "kalshi_live": k_live, "kalshi_mid": k_mid if k_mid is None or team == r.team else round(1 - k_mid, 4),
                            "market_age_h": hours(getattr(r, "opened", None)), "first_seen": seen_at.get("first_seen"),
                            "first_two_sided": seen_at.get("first_two_sided"),
                            "shadow": bool(signal and r.venue == "polyus" and r.league in MAJOR_LEAGUES),
                            "won": (float(r.sim_won) if team == r.team else 1 - float(r.sim_won)) if simulate else None})
        return out

    both = pd.DataFrame(price_all(tracks))
    if both.empty:
        return both
    res = both[both["track"] == ""].drop(columns="track").reset_index(drop=True)
    show = res.sort_values(["pick", "edge"], ascending=False)
    print(show[["venue", "team", "vs", "league", "start", "p_model", "market_mid", "p_blend", "cost", "edge", "pick",
                "stake"]].to_string(index=False))
    took = (_clock() - now).total_seconds()
    if log and took > MAX_RUN_S:  # the laptop slept in the middle, or a source was very slow: these prices are old
        alert("slow run", f"nothing logged: the prices were {took / 60:.0f} minutes old when the run was done (limit {MAX_RUN_S // 60})")
        log = False
        res = res.assign(pick=False)
    if log:
        PAPER.mkdir(parents=True, exist_ok=True)
        by = {pre: (info, kept) for pre, _, _, info, kept, _ in tracks}
        log_track(res, "", *by[""])
        rf_ = both[both["track"] == "reference_"].drop(columns="track")
        if len(rf_):
            try:
                log_track(rf_, "reference_", *by["reference_"])
            except Exception as e:
                print(f"reference model: ERROR while logging {e!r}")
        # Shadow with the likeliest line-ups (B1, 2026-12-24): after the primary has logged, never instead of it, and nothing here can stop the run.
        if cfg.get("lineup_shadow") and not simulate:
            if (_clock() - now).total_seconds() > LINEUP_START_S:
                print("lineup shadow: not run, this run is already slow")
            else:
                try:
                    from lolbot import lineup_guess
                    g_ = lineup_guess.Guesser(games, pg, now, mu)
                    pm, info, kept = model_probs(primary, mk, mu, now, games, tg, pg, guess=g_, kept=by[""][1])
                    name = primary + "+lineup"
                    alarm.update({(name, frozenset((d["team_a"], d["team_b"]))): d["why"] for d in info if d["why"]})
                    lu_ = pd.DataFrame(price_all([("lineup_", name, pm, info, kept, cfg["venues"])]))
                    print(f"lineup shadow: {g_.changed} of {2 * len(mu)} line-ups differ from the primary's")
                    if len(lu_):
                        log_track(lu_.drop(columns="track"), "lineup_", info, kept)
                except Exception as e:
                    print(f"lineup shadow: ERROR {e!r}")
    return res


def at_fill(rows: list[dict]) -> list[dict]:
    """The rows that could be bought about 2 minutes after the pick, at that price: the season's main result."""
    return [{**d, "cost_signal": d["cost"], "cost": d["cost_2m"], "usd_1c": d.get("usd_1c_2m")} for d in rows if d.get("fill") == "ok"]


def group_lines(rows: list[dict]) -> list[str]:
    """Settled rows by venue and by whether Kalshi was quoting at the pick; openers apart (strategy 4, 5d)."""
    names = {True: "Kalshi quoting", False: "Kalshi not quoting (early)", None: "Kalshi unknown"}
    by: dict = {}
    for d in rows:
        k = (d["venue"], names[d.get("kalshi_live")], bool(d.get("opener")))
        by.setdefault(k, []).append(d)
    out = []
    for (venue, live, opener), g in sorted(by.items()):
        cost, won = sum(d["cost"] for d in g), sum(d["won"] for d in g)
        usd = sorted(d.get("usd_1c") or 0 for d in g)  # an unreadable book counts as no size
        out.append(f"  {venue} | {live}{' | season opener' if opener else ''}: {len(g)}, flat-stake ROI {(won - cost) / cost:+.1%}, "
                   f"median ${usd[len(usd) // 2]:.0f} within 1c, {sum(u >= 50 for u in usd) / len(g):.0%} with $50 or more")
    return out


def settle(name: str = "picks", out: str = "settled") -> None:
    """Fill in results for logged paper picks (or the shadow book) from public market data."""
    f = PAPER / f"{name}.jsonl"
    if not f.exists():
        print(f"no paper {name} yet")
        return
    picks_ = [d for d in read_jsonl(f) if not name.endswith("considered") or d.get("kind") == "all_series"]
    done_f = PAPER / f"{out}.jsonl"
    done = {(d["market"], d["team"], d["ts"]) for d in read_jsonl(done_f)}
    fills = {fill_key(d): d for d in read_jsonl(PAPER / f"{name}_fills.jsonl")}
    new = []
    for p in picks_:
        if (p["market"], p["team"], p["ts"]) in done or (p.get("start") and pd.Timestamp(p["start"]) > _clock()):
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
            row = {**p, "won": won, "void": won not in (0.0, 1.0), "pnl_per_contract": won - p["cost"]}
            if name in FILL_LOGS:
                f2 = fills.get(fill_key(p), {"status": "not read"})
                row |= {"fill": f2["status"], "fill_late": f2.get("late"), **{k: f2.get(k) for k in ("price_2m", "cost_2m", "usd_0c_2m", "usd_1c_2m", "usd_2c_2m")}}
                row["pnl_per_contract_2m"] = won - row["cost_2m"] if f2["status"] == "ok" else None
            new.append(row)
    append_jsonl(done_f, new)
    allp = read_jsonl(done_f)
    if allp:
        d = pd.DataFrame(allp)
        if name in FILL_LOGS:
            m = pd.DataFrame(at_fill(allp))
            left = d["fill"].value_counts().to_dict() if "fill" in d else {}
            if len(m):
                print(f"MAIN RESULT, bought about 2 minutes after the pick, {name}: {len(m)} of {len(d)} ({ {k: v for k, v in left.items() if k != 'ok'} or 'all read'}), flat-stake ROI {(m['won'] - m['cost']).sum() / m['cost'].sum():+.1%}")
                print("\n".join(group_lines(at_fill(allp))))
            print("At the signal price:")
        print(f"settled paper {name}: {len(d)}, flat-stake ROI {(d['won'] - d['cost']).sum() / d['cost'].sum():+.1%}, "
              f"won {d['won'].mean():.0%}; staked P&L {(d['stake'] * (d['won'] / d['cost'] - 1)).sum():+.2f}")
        if not name.endswith("considered"):
            print("\n".join(group_lines(allp)))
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
        with only_one(ROOT / "data" / "status" / "picks.lock") as mine:
            if not mine:
                print("another picks run is still going; nothing done")
                return 0
            res = picks(a.min_lead, a.max_lead, a.bankroll, not a.no_log, a.include_openers, a.simulate)
            if not a.no_log and not a.simulate:
                fill_check()
        if a.simulate and len(res) and res["pick"].any():
            p = res[res["pick"]]
            print(f"simulated picks: {len(p)}, won {p['won'].mean():.0%}, flat ROI {(p['won'] - p['cost']).sum() / p['cost'].sum():+.1%}")
    else:
        with only_one(ROOT / "data" / "status" / "settle.lock") as mine:  # the daily update and the picks task both settle
            if not mine:
                print("another settle run is still going; nothing done")
                return 0
            settle_all()
    return 0


def settle_all() -> None:
    settle()
    settle("shadow_picks", "shadow_settled")
    settle("considered", "considered_settled")  # every series, bet or not (strategy 5a)
    settle("reference_picks", "reference_settled")
    settle("reference_considered", "reference_considered_settled")
    settle("lineup_picks", "lineup_settled")
    settle("lineup_considered", "lineup_considered_settled")


def guarded_main() -> int:
    """A crash means no pick; it is written to ERRORS.txt."""
    try:
        return main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        alerts.raise_alert(f"crash {' '.join(sys.argv[1:2])}", f"`{' '.join(sys.argv[1:2])}` stopped with {type(e).__name__}: {str(e)[:250]}. Nothing more was logged in this run (logs/paper_picks.log)", ROOT)
        return 1


if __name__ == "__main__":
    from lolbot.daily import online, wait_for_network
    from lolbot.runs import track
    if sys.argv[1:2] == ["picks"] and "--simulate" not in sys.argv:
        with track("paper-picks"):
            # a laptop that has just woken has no network for a while
            wait_for_network(90, lambda: online(("api.elections.kalshi.com",)))
            sys.exit(guarded_main())
    sys.exit(guarded_main() if sys.argv[1:2] == ["settle"] else main())
