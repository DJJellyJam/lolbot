"""Baseline: team Elo ratings, evaluated strictly forward in time.

Every prediction for a game uses only games played before it. Parameters are
tuned on a validation window (2024-2025) and then scored once on the test
window (2026+), so test results are not tuned on.

Usage:
    python -m lolbot.elo            # tune on validation, report on test, save predictions
"""
from __future__ import annotations

import itertools
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lolbot.evaluate import MAJOR_LEAGUES, calibration_table, scores, series_prob

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"

VALID = ("2024-01-01", "2026-01-01")   # tuning window
TEST_START = "2026-01-01"              # held-out window


@dataclass(frozen=True)
class EloParams:
    k: float = 32.0              # update size
    blue_adv: float = 25.0       # Elo points added to blue side
    season_regress: float = 0.25 # pull toward league mean at each team's first game of a year
    new_team_offset: float = 75  # new teams start this far below their league's mean
    new_k_mult: float = 1.5      # faster learning for a team's first `new_games` games
    new_games: int = 10
    unknown_league: float = 1400 # start rating in a league never seen before


def _expect(diff: float) -> float:
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def run_elo(games: pd.DataFrame, prm: EloParams) -> pd.DataFrame:
    """Return per-game pre-match ratings and P(blue wins), in date order."""
    g = games.sort_values(["date", "gameid"], kind="stable")
    rating: dict[str, float] = {}
    n_played: dict[str, int] = {}
    last_year: dict[str, int] = {}
    league_seen: dict[str, dict[str, pd.Timestamp]] = {}

    def league_mean(league: str, now) -> float | None:
        teams = league_seen.get(league)
        if not teams:
            return None
        cutoff = now - pd.Timedelta(days=365)
        vals = [rating[t] for t, d in teams.items() if d >= cutoff and t in rating]
        return sum(vals) / len(vals) if vals else None

    def prepare(team: str, league: str, now, year: int) -> float:
        if team not in rating:
            lm = league_mean(league, now)
            rating[team] = (lm - prm.new_team_offset) if lm is not None else prm.unknown_league
            n_played[team] = 0
            last_year[team] = year
        elif last_year[team] != year:
            lm = league_mean(league, now)
            if lm is not None:
                rating[team] = lm + (rating[team] - lm) * (1 - prm.season_regress)
            last_year[team] = year
        return rating[team]

    out_rb, out_rr, out_p = [], [], []
    for row in g.itertuples(index=False):
        now, lg = row.date, row.league
        yr = now.year if not pd.isna(now) else int(row.year)
        rb = prepare(row.blue_key, lg, now, yr)
        rr = prepare(row.red_key, lg, now, yr)
        p = _expect(rb - rr + prm.blue_adv)
        out_rb.append(rb); out_rr.append(rr); out_p.append(p)

        y = float(row.blue_win)
        kb = prm.k * (prm.new_k_mult if n_played[row.blue_key] < prm.new_games else 1.0)
        kr = prm.k * (prm.new_k_mult if n_played[row.red_key] < prm.new_games else 1.0)
        rating[row.blue_key] = rb + kb * (y - p)
        rating[row.red_key] = rr - kr * (y - p)
        for t in (row.blue_key, row.red_key):
            n_played[t] += 1
            league_seen.setdefault(lg, {})[t] = now

    res = g[["gameid", "date", "league", "series_id", "game", "blue_key", "red_key", "blue_win"]].copy()
    res["r_blue"], res["r_red"], res["p_blue"] = out_rb, out_rr, out_p
    # Side-neutral game probability (for series pricing before sides are known).
    res["p_blue_neutral"] = [_expect(a - b) for a, b in zip(out_rb, out_rr)]
    return res


def series_predictions(preds: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    """Pre-series P(team_a wins) from ratings at the series' first game."""
    first = (preds.sort_values(["date", "game"]).groupby("series_id", sort=False).head(1)
             .set_index("series_id"))
    s = series[series["best_of"].isin([1, 3, 5]) & series["a_win"].notna()].copy()
    f = first.reindex(s["series_id"])
    # team_a is the blue side of game 1 by construction in data.build_series
    p_game = np.where(f["blue_key"].values == s["team_a"].values,
                      f["p_blue_neutral"].values, 1 - f["p_blue_neutral"].values)
    s["p_game_a"] = p_game
    s["p_series_a"] = series_prob(p_game, s["best_of"].values)
    return s


def _window(df: pd.DataFrame, col: str, start: str, end: str | None = None) -> pd.DataFrame:
    m = df[col] >= pd.Timestamp(start, tz="UTC")
    if end:
        m &= df[col] < pd.Timestamp(end, tz="UTC")
    return df[m]


def tune(games: pd.DataFrame) -> tuple[EloParams, pd.DataFrame]:
    # First pass (k 20-44, regress 0.1-0.4, new_k_mult 1-2) put the optimum at the
    # top edge of regress and new_k_mult, so this grid extends past it.
    grid = {
        "k": [32, 40, 48],
        "blue_adv": [20, 30],
        "season_regress": [0.4, 0.55, 0.7],
        "new_team_offset": [50, 100],
        "new_k_mult": [2.0, 3.0],
        "new_games": [10, 20],
    }
    rows = []
    for vals in itertools.product(*grid.values()):
        prm = EloParams(**dict(zip(grid.keys(), vals)))
        pr = _window(run_elo(games, prm), "date", *VALID)
        sc = scores(pr["blue_win"], pr["p_blue"])
        rows.append({**asdict(prm), **sc})
    res = pd.DataFrame(rows).sort_values("logloss").reset_index(drop=True)
    best = EloParams(**{k: res.iloc[0][k] for k in asdict(EloParams()).keys()})
    return best, res


def main() -> int:
    games = pd.read_parquet(PROC / "games.parquet")
    series = pd.read_parquet(PROC / "series.parquet")
    print(f"games {len(games):,}  {games.date.min():%Y-%m-%d} .. {games.date.max():%Y-%m-%d}")

    best, grid = tune(games)
    print("\nTop 5 parameter sets on VALIDATION (2024-2025), game-level log loss:")
    print(grid.head(5).to_string(index=False))
    print("\nBest:", best)

    preds = run_elo(games, best)
    test = _window(preds, "date", TEST_START)
    blue_rate = _window(preds, "date", *VALID)["blue_win"].mean()
    print(f"\n=== TEST {TEST_START}+ : game level ===")
    print("coin flip      ", scores(test["blue_win"], np.full(len(test), 0.5)))
    print(f"blue-side rate  ", scores(test["blue_win"], np.full(len(test), blue_rate)))
    print("elo            ", scores(test["blue_win"], test["p_blue"]))
    major = test[test["league"].isin(MAJOR_LEAGUES)]
    print("elo (major lg) ", scores(major["blue_win"], major["p_blue"]))

    sp = series_predictions(preds, series)
    st = _window(sp, "start", TEST_START)
    print(f"\n=== TEST {TEST_START}+ : series level (what markets price) ===")
    for bo in (1, 3, 5):
        x = st[st["best_of"] == bo]
        print(f"Bo{bo}  elo", scores(x["a_win"], x["p_series_a"]))
    stm = st[st["league"].isin(MAJOR_LEAGUES)]
    print("all series      ", scores(st["a_win"], st["p_series_a"]))
    print("major leagues   ", scores(stm["a_win"], stm["p_series_a"]))
    print("\nCalibration (test, game level):")
    print(calibration_table(test["blue_win"], test["p_blue"]).to_string())

    preds.to_parquet(PROC / "elo_game_preds.parquet", index=False)
    sp.to_parquet(PROC / "elo_series_preds.parquet", index=False)
    grid.to_csv(PROC / "elo_tuning.csv", index=False)
    print(f"\nSaved predictions to {PROC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
