"""Roster-aware ratings: player Elo + team Elo hybrid, with series calibration.

Team strength for a game = w * mean(ratings of the 5 players in the lineup)
                         + (1 - w) * team rating (coaching, synergy, org).
After each game every player and the team move by k * (result - expected).
Roster changes therefore move a team's strength immediately.

Series probabilities: per-game probability -> best-of-n via the i.i.d. formula,
then a per-best-of logistic (Platt) calibration fitted on the validation window
(games are not independent, so raw Bo5 probabilities are overconfident).

Same protocol as lolbot.elo: tuned on 2024-2025, scored once on 2026+.

Usage:
    python -m lolbot.ratings
"""
from __future__ import annotations

import itertools
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from lolbot.fsio import write_parquet
from lolbot.elo import TEST_START, VALID, _window
from lolbot.evaluate import MAJOR_LEAGUES, calibration_table, scores, series_prob

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
POS = ["top", "jng", "mid", "bot", "sup"]


@dataclass(frozen=True)
class HybridParams:
    w: float = 0.6                  # weight on player ratings vs team rating
    k_player: float = 30.0
    k_team: float = 30.0
    blue_adv: float = 30.0
    season_regress: float = 0.5
    new_player_offset: float = 100.0  # new players start below their league's player mean
    new_team_offset: float = 100.0
    new_k_mult: float = 2.0
    new_games: int = 10
    unknown_league: float = 1400.0


def _expect(diff):
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


class _Pool:
    """Ratings for one kind of entity (players or teams) with league-relative priors."""

    def __init__(self, offset: float, unknown: float, regress: float):
        self.r: dict[str, float] = {}
        self.n: dict[str, int] = {}
        self.year: dict[str, int] = {}
        self.seen: dict[str, dict[str, pd.Timestamp]] = {}
        self.offset, self.unknown, self.regress = offset, unknown, regress

    def league_mean(self, league, now):
        d = self.seen.get(league)
        if not d:
            return None
        cut = now - pd.Timedelta(days=365)
        v = [self.r[e] for e, t in d.items() if t >= cut]
        return sum(v) / len(v) if v else None

    def get(self, e, league, now, year):
        if e not in self.r:
            lm = self.league_mean(league, now)
            self.r[e] = (lm - self.offset) if lm is not None else self.unknown
            self.n[e] = 0
            self.year[e] = year
        elif self.year[e] != year:
            lm = self.league_mean(league, now)
            if lm is not None:
                self.r[e] = lm + (self.r[e] - lm) * (1 - self.regress)
            self.year[e] = year
        return self.r[e]

    def peek(self, e, league, now, year):
        """What get() would return, without changing any state."""
        if e not in self.r:
            lm = self.league_mean(league, now)
            return (lm - self.offset) if lm is not None else self.unknown
        if self.year[e] != year:
            lm = self.league_mean(league, now)
            if lm is not None:
                return lm + (self.r[e] - lm) * (1 - self.regress)
        return self.r[e]

    def update(self, e, delta, league, now, k_mult_new, new_games):
        mult = k_mult_new if self.n[e] < new_games else 1.0
        self.r[e] += delta * mult
        self.n[e] += 1
        self.seen.setdefault(league, {})[e] = now


def run_hybrid(games: pd.DataFrame, prm: HybridParams,
               alt_lineups: dict | None = None) -> pd.DataFrame:
    """Pre-game strengths for every game. Games without a result (blue_win NaN, e.g.
    upcoming matches) get strengths but update nothing. `alt_lineups` maps gameid ->
    (blue players, red players) to ALSO score an assumed lineup (e.g. the team's last
    known lineup) as s_blue_alt / s_red_alt, with the same pre-game ratings."""
    g = games.sort_values(["date", "gameid"], kind="stable")
    players = _Pool(prm.new_player_offset, prm.unknown_league, prm.season_regress)
    teams = _Pool(prm.new_team_offset, prm.unknown_league, prm.season_regress)
    cols = {s: [f"{s}_{p}" for p in POS] for s in ("blue", "red")}
    lineups = {s: g[cols[s]].to_numpy() for s in cols}
    out_sb, out_sr = np.empty(len(g)), np.empty(len(g))
    alt_sb, alt_sr = np.full(len(g), np.nan), np.full(len(g), np.nan)
    alt_lineups = alt_lineups or {}

    def side_strength(tr, ps, lg, now, yr, read_only=False):
        if ps:
            look = players.peek if read_only else players.get
            pr = [look(p, lg, now, yr) for p in ps]
            return prm.w * (sum(pr) / len(pr)) + (1 - prm.w) * tr
        return tr

    for i, row in enumerate(g.itertuples(index=False)):
        now, lg = row.date, row.league
        yr = now.year
        strength, members, team_r = {}, {}, {}
        for side, tkey in (("blue", row.blue_key), ("red", row.red_key)):
            tr = teams.get(tkey, lg, now, yr)
            team_r[side] = tr
            ps = [p for p in lineups[side][i] if isinstance(p, str)]
            strength[side] = side_strength(tr, ps, lg, now, yr)
            members[side] = (tkey, ps)
        p = _expect(strength["blue"] - strength["red"] + prm.blue_adv)
        out_sb[i], out_sr[i] = strength["blue"], strength["red"]
        alt = alt_lineups.get(row.gameid)
        if alt is not None:
            alt_sb[i] = side_strength(team_r["blue"], [x for x in alt[0] if isinstance(x, str)], lg, now, yr, True)
            alt_sr[i] = side_strength(team_r["red"], [x for x in alt[1] if isinstance(x, str)], lg, now, yr, True)
        if pd.isna(row.blue_win):
            continue  # upcoming / unplayed game: no rating update
        err = float(row.blue_win) - p
        for side, sign in (("blue", 1.0), ("red", -1.0)):
            tkey, ps = members[side]
            teams.update(tkey, sign * prm.k_team * err, lg, now, prm.new_k_mult, prm.new_games)
            for pk in ps:
                players.update(pk, sign * prm.k_player * err, lg, now, prm.new_k_mult, prm.new_games)

    res = g[["gameid", "date", "league", "series_id", "game", "blue_key", "red_key", "blue_win"]].copy()
    res["s_blue"], res["s_red"] = out_sb, out_sr
    if alt_lineups:
        res["s_blue_alt"], res["s_red_alt"] = alt_sb, alt_sr
    res["p_blue"] = _expect(out_sb - out_sr + prm.blue_adv)
    res["p_blue_neutral"] = _expect(out_sb - out_sr)
    return res


def series_raw(preds: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    first = (preds.sort_values(["date", "game"]).groupby("series_id", sort=False).head(1)
             .set_index("series_id"))
    s = series[series["best_of"].isin([1, 3, 5]) & series["a_win"].notna()].copy()
    f = first.reindex(s["series_id"])
    p_game = np.where(f["blue_key"].values == s["team_a"].values,
                      f["p_blue_neutral"].values, 1 - f["p_blue_neutral"].values)
    s["p_game_a"] = p_game
    s["p_series_raw"] = series_prob(p_game, s["best_of"].values)
    return s


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def platt_fit(p_raw, a_win, side_neutral: bool = False) -> LogisticRegression:
    """Platt scaling of series probabilities for team_a.

    team_a is the game-1 BLUE side, so an intercept learns "game-1 blue wins more often"
    (about +0.1 logit). That is only usable when the game-1 side is known before the bet.
    side_neutral=True fits on both orientations without an intercept, so the calibrated
    probability depends only on team strength: P(A) + P(B) = 1 whichever team is "a"."""
    x = _logit(p_raw).reshape(-1, 1)
    y = np.asarray(a_win, float)
    if side_neutral:
        return LogisticRegression(alpha=1e-6, fit_intercept=False).fit(np.r_[x, -x], np.r_[y, 1 - y])
    return LogisticRegression(alpha=1e-6).fit(x, y)


def calibrate_series(s: pd.DataFrame, side_neutral: bool = False) -> pd.DataFrame:
    """Per-best-of Platt scaling fitted on the validation window only."""
    s = s.copy()
    s["p_series_a"] = s["p_series_raw"]
    fit = _window(s, "start", *VALID)
    fit = fit[fit["p_series_raw"].notna()]  # walk-forward models have no early predictions
    for bo in (1, 3, 5):
        tr = fit[fit["best_of"] == bo]
        if len(tr) < 200:
            continue
        lr = platt_fit(tr["p_series_raw"], tr["a_win"], side_neutral)
        m = (s["best_of"] == bo) & s["p_series_raw"].notna()
        s.loc[m, "p_series_a"] = lr.predict_proba(_logit(s.loc[m, "p_series_raw"]).reshape(-1, 1))[:, 1]
        print(f"  Bo{bo} calibration: slope {lr.coef_[0][0]:.3f} intercept {lr.intercept_[0]:.3f} (n={len(tr)})")
    return s


def tune(games: pd.DataFrame) -> tuple[HybridParams, pd.DataFrame]:
    # First pass (w 0.4-0.8, k 20-35, regress 0.4-0.6, offset 50-125) landed on the
    # top edge of w, k and offset and the bottom edge of regress; this grid goes past them.
    grid = {
        "w": [0.8, 0.9, 1.0],
        "k_player": [35, 50],
        "k_team": [35, 50],
        "blue_adv": [15, 30],
        "season_regress": [0.3, 0.4],
        "new_player_offset": [125, 200],
    }
    rows = []
    for vals in itertools.product(*grid.values()):
        prm = HybridParams(**dict(zip(grid.keys(), vals)))
        pr = _window(run_hybrid(games, prm), "date", *VALID)
        rows.append({**asdict(prm), **scores(pr["blue_win"], pr["p_blue"])})
        print(f"  {dict(zip(grid.keys(), vals))} -> {rows[-1]['logloss']}", flush=True)
    res = pd.DataFrame(rows).sort_values("logloss").reset_index(drop=True)
    best = HybridParams(**{k: type(getattr(HybridParams(), k))(res.iloc[0][k])
                           for k in asdict(HybridParams())})
    return best, res


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-tune", action="store_true",
                    help="daily refresh: reuse the best parameters in hybrid_tuning.csv (no grid search)")
    a = ap.parse_args(argv)
    games = pd.read_parquet(PROC / "games.parquet")
    series = pd.read_parquet(PROC / "series.parquet")
    if a.no_tune:
        grid = pd.read_csv(PROC / "hybrid_tuning.csv")
        r0 = grid.sort_values("logloss").iloc[0]
        best = HybridParams(**{k: type(getattr(HybridParams(), k))(r0[k]) for k in asdict(HybridParams())})
    else:
        best, grid = tune(games)
        print("\nTop 5 on VALIDATION (2024-2025):")
        print(grid.head(5).to_string(index=False))
    print("\nBest:", best)

    preds = run_hybrid(games, best)
    test = _window(preds, "date", TEST_START)
    print(f"\n=== TEST {TEST_START}+ : game level ===")
    print("hybrid          ", scores(test["blue_win"], test["p_blue"]))
    major = test[test["league"].isin(MAJOR_LEAGUES)]
    print("hybrid (major)  ", scores(major["blue_win"], major["p_blue"]))

    print("\nSeries calibration (fitted on validation):")
    sp = calibrate_series(series_raw(preds, series))
    st = _window(sp, "start", TEST_START)
    print(f"\n=== TEST {TEST_START}+ : series level ===")
    for bo in (1, 3, 5):
        x = st[st["best_of"] == bo]
        print(f"Bo{bo} raw       ", scores(x["a_win"], x["p_series_raw"]))
        print(f"Bo{bo} calibrated", scores(x["a_win"], x["p_series_a"]))
    print("all series raw       ", scores(st["a_win"], st["p_series_raw"]))
    print("all series calibrated", scores(st["a_win"], st["p_series_a"]))
    stm = st[st["league"].isin(MAJOR_LEAGUES)]
    print("major leagues calib. ", scores(stm["a_win"], stm["p_series_a"]))
    print("\nCalibration (test, game level):")
    print(calibration_table(test["blue_win"], test["p_blue"]).to_string())

    write_parquet(preds, PROC / "hybrid_game_preds.parquet")
    write_parquet(sp, PROC / "hybrid_series_preds.parquet")
    if not a.no_tune:
        grid.to_csv(PROC / "hybrid_tuning.csv", index=False)
    print(f"\nSaved predictions to {PROC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
