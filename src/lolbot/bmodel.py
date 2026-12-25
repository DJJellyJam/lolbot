"""Model "bavg" (model search and part N, 2026-12-23): the equal average, on the logit scale, of a LightGBM and a logistic
regression, each with its own player + team ratings. Settings fixed by the search (scripts/search); nothing here is tuned.

Differences from the current model (trpr): ratings use the margin of victory (towers), a strength per league that moves with
matches between teams of different leagues, and a newcomer factor that fades smoothly; team form fades faster (half-life
4 games, not 8), player form slower (70, not 10).

    python -m lolbot.bmodel build    # training features -> data/processed/bavg_features.parquet (daily update)
"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from lolbot.evaluate import series_prob
from lolbot.fsio import write_parquet
from lolbot.gbm import INTERNATIONAL, feature_frame

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
POS = ["top", "jng", "mid", "bot", "sup"]
HL_TEAM, HL_PLAYER = 4, 70
AWAY = INTERNATIONAL | {"EM", "AC", "CCWS", "DCGI", "WSCI", "ASI", "CT"}  # events: they don't set a team's home league
MEMBERS = {
    "lgb": dict(w=0.8757, k_player=51.97358, k_team=28.9726, blue_adv=38.58195, reg_p=0.41635, reg_t=0.68821, off_p=165.36074, off_t=138.25199,
                new_mult=1.59899, new_games=36, mov=0.83652, k_league=40.0, trees=927, lr=0.02, leaves=4, min_leaf=163, ff=0.93202, bf=0.65121,
                l2=1.81442, halflife=1785.71892, minor_w=1.35474, seed=7),
    "logit": dict(w=0.84581, k_player=69.05885, k_team=27.67929, blue_adv=45.0, reg_p=0.46531, reg_t=0.79319, off_p=172.86708, off_t=138.25199,
                  new_mult=1.87769, new_games=30, mov=0.73775, k_league=29.57291, C=0.01461, halflife=370.41647, minor_w=1.3662),
}
TRAIN_START = "2020-01-01"
# Column order of the model inputs (it matters for LightGBM's feature sampling).
FEATURES = (
    "diff_winrate diff_gd10 diff_gd15 diff_xpd15 diff_csd15 diff_gd20 diff_fb diff_fd diff_fh diff_ft diff_fbaron diff_drag_share diff_baron_share "
    "diff_tower_diff diff_kpm diff_dpm_deaths diff_minutes diff_vspm diff_wcpm diff_dmg_pm diff_gpm diff_cspm diff_games diff_rest_days diff_games_30d "
    "diff_p_winrate diff_p_kda diff_p_kp diff_p_gd15 diff_p_xpd15 diff_p_csd15 diff_p_dmgshare diff_p_goldshare diff_p_vspm diff_p_dpm diff_p_cspm "
    "diff_p_games_mean diff_p_games_min diff_p_games_team_mean diff_p_newcomers diff_p_overlap_prev diff_rating diff_patch_games diff_patch_resid "
    "diff_adapt_skill diff_adapt_now playoffs game_num international "
).split()
# Slope of the series probability per best-of, side-neutral, from the walk-forward predictions of 2024-25 (part N).
SLOPES: dict[int, float] = {1: 1.07857, 3: 0.86404, 5: 0.64599}


# ----------------------------------------------------------------------------- ratings

class _Pool:
    """Ratings of players or teams. A rating is stored relative to its home league's strength at the last update."""

    def __init__(self, offset, regress, strength):
        self.offset, self.regress, self.strength = offset, regress, strength
        self.r, self.n, self.year, self.home, self.snap, self.seen = {}, {}, {}, {}, {}, {}

    def now(self, e):
        h = self.home.get(e)
        return self.r[e] + (self.strength.get(h, 0.0) - self.snap[e] if h is not None else 0.0)

    def mean(self, league, day):
        v = [self.now(e) for e, t in self.seen.get(league, {}).items() if t >= day - 365]
        return sum(v) / len(v) if v else None

    def value(self, e, league, day, year):
        """Rating for a match, without changing anything."""
        if e not in self.r:
            m = self.mean(league, day)
            return m - self.offset if m is not None else 1400.0
        r = self.now(e)
        if self.year[e] != year:
            m = self.mean(league, day)
            if m is not None:
                r = m + (r - m) * (1 - self.regress)
        return r

    def enter(self, e, league, day, year):
        """Rating for a played game: new players and new seasons are stored."""
        r = self.value(e, league, day, year)
        self.r[e], self.year[e] = r, year
        self.n.setdefault(e, 0)
        if self.home.get(e) is not None:
            self.snap[e] = self.strength.get(self.home[e], 0.0)
        return r

    def move(self, e, delta, league, day):
        self.r[e] = self.now(e) + delta
        self.n[e] += 1
        if league not in AWAY:
            self.home[e] = league
        if self.home.get(e) is not None:
            self.snap[e] = self.strength.get(self.home[e], 0.0)
        self.seen.setdefault(league, {})[e] = day


def ratings(games: pd.DataFrame, c: dict) -> pd.Series:
    """Strength gap (blue minus red) before every game, by gameid. games needs `margin` (towers); rows without a result
    (upcoming matches) are read last and change nothing."""
    g = games.sort_values(["date", "gameid"], kind="stable")
    g = pd.concat([g[g["blue_win"].notna()], g[g["blue_win"].isna()]])
    day = (g["date"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy() / 86400
    year, league = g["date"].dt.year.to_numpy(), g["league"].to_numpy()
    lu = {s: g[[f"{s}_{p}" for p in POS]].to_numpy(object) for s in ("blue", "red")}
    key = {s: g[f"{s}_key"].to_numpy() for s in ("blue", "red")}
    win, margin = g["blue_win"].to_numpy(float), g["margin"].fillna(7).to_numpy(float)
    strength: dict = {}
    P, T = _Pool(c["off_p"], c["reg_p"], strength), _Pool(c["off_t"], c["reg_t"], strength)
    fade = lambda n: 1 + (c["new_mult"] - 1) * np.exp(-n / max(c["new_games"], 1)) if n < 400 else 1.0
    out = np.empty(len(g))
    for i in range(len(g)):
        played, side = win[i] == win[i], {}
        for s in ("blue", "red"):
            ps = [p for p in lu[s][i] if isinstance(p, str)]
            look = (lambda pool, e: pool.enter(e, league[i], day[i], year[i])) if played else (lambda pool, e: pool.value(e, league[i], day[i], year[i]))
            t = look(T, key[s][i])
            side[s] = (c["w"] * sum([look(P, p) for p in ps]) / len(ps) + (1 - c["w"]) * t if ps else t, ps)
        out[i] = side["blue"][0] - side["red"][0]
        if not played:
            continue
        err = win[i] - 1 / (1 + 10 ** (-(out[i] + c["blue_adv"]) / 400))
        err *= 1 - c["mov"] + c["mov"] * margin[i] / 7
        hb, hr = T.home.get(key["blue"][i]), T.home.get(key["red"][i])
        if hb is not None and hr is not None and hb != hr:
            strength[hb] = strength.get(hb, 0.0) + c["k_league"] * err
            strength[hr] = strength.get(hr, 0.0) - c["k_league"] * err
        for s, sign in (("blue", 1), ("red", -1)):
            T.move(key[s][i], sign * c["k_team"] * err * fade(T.n[key[s][i]]), league[i], day[i])
            for p in side[s][1]:
                P.move(p, sign * c["k_player"] * err * fade(P.n[p]), league[i], day[i])
    return pd.Series(out, index=g["gameid"].to_numpy())


def with_margin(games: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """Adds the tower margin (absolute); Leaguepedia stand-in rows carry towers too."""
    b = tg[tg["side"] == "Blue"].drop_duplicates("gameid").set_index("gameid")
    return games.assign(margin=(b["towers"] - b["opp_towers"]).abs().reindex(games["gameid"]).to_numpy(float))


# ----------------------------------------------------------------------------- training features

def build(games, tg, pg, gf, patch) -> pd.DataFrame:
    """One row per game with the actual lineups: the inputs both members are trained on, plus one rating gap per member."""
    from lolbot.features import player_form, team_form
    ids = pd.Index(games["gameid"])
    out = games[["gameid", "date", "league", "game", "blue_win", "playoffs"]].copy()
    f = team_form(tg, HL_TEAM)
    p = player_form(pg, HL_PLAYER, basic=True)
    for d, pre in ((f, "f_"), (p, "p_")):
        c = [x for x in d.columns if x.startswith(pre)]
        b, r = (d[d["side"] == s].drop_duplicates("gameid").set_index("gameid")[c].reindex(ids).to_numpy(float) for s in ("Blue", "Red"))
        out = pd.concat([out, pd.DataFrame(b - r, columns=[f"diff_{x[2:] if pre == 'f_' else x}" for x in c], index=out.index)], axis=1)
    pt = patch.drop_duplicates("gameid").set_index("gameid").reindex(ids)
    for c in pt.columns:
        out[c] = pt[c].to_numpy(float)
    g = with_margin(games, tg)
    for m, c in MEMBERS.items():
        out[f"rating_{m}"] = ratings(g, c).reindex(ids).to_numpy()
    return out


def training_features() -> pd.DataFrame:
    """The stored features; rebuilt when the daily update has written newer tables."""
    f, src = PROC / "bavg_features.parquet", PROC / "extra_features_patch.parquet"
    if not f.exists() or f.stat().st_mtime < src.stat().st_mtime:
        rd = lambda n: pd.read_parquet(PROC / f"{n}.parquet")
        write_parquet(build(rd("games"), rd("team_games"), rd("player_games"), None, rd("extra_features_patch")), f)
    return pd.read_parquet(f)


# ----------------------------------------------------------------------------- the two members

def _xy(d: pd.DataFrame, member: str) -> tuple[pd.DataFrame, np.ndarray]:
    X, _ = feature_frame(d.assign(diff_rating=d[f"rating_{member}"]))
    X = X[FEATURES].astype(float)
    return X, np.array([c.startswith("diff_") for c in FEATURES])


def member_probs(member: str, train: pd.DataFrame, up: pd.DataFrame, threads: int = 0, kept: dict | None = None) -> np.ndarray:
    """P(blue side wins a game), side-neutral, for the rows of `up`. kept: filled with the trained model (lolbot.input_check)."""
    from lolbot.evaluate import MAJOR_LEAGUES
    c = MEMBERS[member]
    d = train[(train["date"] >= pd.Timestamp(TRAIN_START, tz="UTC")) & train["blue_win"].notna()]
    X, diff = _xy(d, member)
    Xt, _ = _xy(up, member)
    y = d["blue_win"].to_numpy(float)
    w = .5 ** ((d["date"].max() - d["date"]).dt.total_seconds().to_numpy() / 86400 / c["halflife"])
    w *= np.where(d["league"].isin(MAJOR_LEAGUES), 1, c["minor_w"])
    w /= w.mean()
    X, Xt = X.to_numpy(), Xt.to_numpy()
    Xs = Xt.copy()
    Xs[:, diff] *= -1
    if member == "lgb":
        prm = dict(objective="binary", learning_rate=c["lr"], num_leaves=c["leaves"], min_data_in_leaf=c["min_leaf"], feature_fraction=c["ff"], bagging_fraction=c["bf"],
                   bagging_freq=1, lambda_l2=c["l2"], verbose=-1, seed=c["seed"], num_threads=threads)
        b = lgb.train(prm, lgb.Dataset(X, y, weight=w), num_boost_round=c["trees"])
        p, q = b.predict(Xt), b.predict(Xs)
        if kept is not None:
            kept[member] = {"text": b.model_to_string()}
    else:
        from sklearn.linear_model import LogisticRegression
        sd, mu = np.nanstd(X, 0) + 1e-9, np.where(diff, 0, np.nanmean(X, 0))
        z = lambda A: np.clip(np.nan_to_num((A - mu) / sd), -6, 6)
        b = LogisticRegression(C=c["C"], max_iter=300).fit(z(X), y, sample_weight=w)
        p, q = b.predict_proba(z(Xt))[:, 1], b.predict_proba(z(Xs))[:, 1]
        if kept is not None:
            kept[member] = {"coef": b.coef_[0].tolist(), "intercept": float(b.intercept_[0]), "mu": mu.tolist(), "sd": sd.tolist()}
    return .5 * (p + 1 - q)


def game_from_kept(kept: dict, x: pd.DataFrame) -> np.ndarray:
    """Chance of the blue side per game from stored inputs (input_check.inputs) and a stored model."""
    diff, z = np.array([c.startswith("diff_") for c in FEATURES]), []
    for m in MEMBERS:
        k, X = kept[m], x.assign(diff_rating=x[f"rating_{m}"])[FEATURES].to_numpy(float)
        Xs = X.copy()
        Xs[:, diff] *= -1
        if "text" in k:
            f = lgb.Booster(model_str=k["text"]).predict
        else:
            f = lambda A, k=k: 1 / (1 + np.exp(-(np.clip(np.nan_to_num((A - np.array(k["mu"])) / np.array(k["sd"])), -6, 6) @ np.array(k["coef"]) + k["intercept"])))
        z.append(_logit(.5 * (f(X) + 1 - f(Xs))))
    return 1 / (1 + np.exp(-np.mean(z, 0)))


def predict_kept(up: pd.DataFrame, x: pd.DataFrame, kept: dict) -> pd.DataFrame:
    """`predict` for other line-ups with the model already trained in this run (x: input_check.inputs(up))."""
    out = up[["series_id", "team_a", "team_b", "start", "best_of", "league", "lineup_a", "lineup_b"]].copy()
    out["p_game_a"] = game_from_kept(kept, x)
    raw = series_prob(out["p_game_a"].to_numpy(), out["best_of"].to_numpy())
    s = np.array([kept["slopes"].get(str(b), 1.0) for b in out["best_of"]])
    out["p_series_a"] = np.where(np.isnan(raw), np.nan, 1 / (1 + np.exp(-s * _logit(raw))))
    return out


def from_kept(kept: dict, x: pd.DataFrame, best_of: int) -> np.ndarray:
    """Series probability from stored inputs and a stored model: the same numbers as `predict`."""
    g = game_from_kept(kept, x)
    raw = series_prob(g, np.full(len(g), best_of))
    return 1 / (1 + np.exp(-kept["slopes"].get(str(best_of), 1.0) * _logit(raw)))


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def predict(up: pd.DataFrame, train: pd.DataFrame, slopes: dict | None = None, threads: int = 0, kept: dict | None = None) -> pd.DataFrame:
    """up: live.features_for(..., spec=SPEC). -> p_game_a and p_series_a (calibrated) per match."""
    z = np.mean([_logit(member_probs(m, train, up, threads, kept)) for m in MEMBERS], 0)
    out = up[["series_id", "team_a", "team_b", "start", "best_of", "league", "lineup_a", "lineup_b"]].copy()
    out["p_game_a"] = 1 / (1 + np.exp(-z))
    raw = series_prob(out["p_game_a"].to_numpy(), out["best_of"].to_numpy())
    s = out["best_of"].map(slopes or SLOPES).fillna(1.0).to_numpy(float)
    if kept is not None:
        kept["slopes"] = {str(k): v for k, v in (slopes or SLOPES).items()}
    out["p_series_a"] = np.where(np.isnan(raw), np.nan, 1 / (1 + np.exp(-s * _logit(raw))))
    return out


def rate_upcoming(games: pd.DataFrame, tg: pd.DataFrame, up: pd.DataFrame) -> pd.DataFrame:
    """Rating gap per member for upcoming matches (rows shaped like games, without a result)."""
    g = pd.concat([with_margin(games, tg), up.assign(margin=np.nan)], ignore_index=True)
    return pd.DataFrame({f"rating_{m}": ratings(g, c).reindex(up["gameid"]).to_numpy() for m, c in MEMBERS.items()}, index=up["gameid"].to_numpy())


if __name__ == "__main__":
    d = training_features()
    print(f"bavg_features: {len(d):,} games to {d['date'].max()}")
    sys.exit(0)
