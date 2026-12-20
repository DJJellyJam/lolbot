"""Game prop models: total kills (over/under lines) from pre-game information only.

Features (all from games strictly before the one predicted):
  * team form (EWM, halflife 10 games): kills scored, kills conceded, combined kills per
    minute, game length;
  * player "bloodiness": each player's EWM of combined kills per minute in their games,
    across all their teams (follows players through roster moves), averaged per lineup;
  * league level: EWM of total kills per minute over the league's previous games;
  * patch meta: mean combined kills per minute of earlier games on the same patch across
    all leagues (+ how many), and a 14-day global rolling mean (meta drift);
  * matchup: |rating gap| and the game model's p_blue (stomps are shorter), game number,
    playoffs.

Target: total kills. LightGBM (poisson objective) gives the mean; a negative binomial with
dispersion fitted on 2024-25 gives P(over any line). Walk-forward monthly retraining from
2024, like lolbot.gbm.

    python -m lolbot.props kills
writes data/processed/kills_preds.parquet (gameid, mu, r, total_kills, ...).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import nbinom

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
TRAIN_START = "2021-01-01"
VALID = ("2024-01-01", "2026-01-01")
TEST_START = "2026-01-01"


def _ts(s):
    return pd.Timestamp(s, tz="UTC")


def _ewm_prior(df: pd.DataFrame, key: str, cols: list[str], halflife: float) -> pd.DataFrame:
    """EWM of `cols` over each key's earlier rows only (shifted by one)."""
    g = df.groupby(key, sort=False)[cols]
    return g.transform(lambda s: s.shift(1).ewm(halflife=halflife, min_periods=1).mean())


def build_kills_frame() -> pd.DataFrame:
    tg = pd.read_parquet(PROC / "team_games.parquet",
                         columns=["gameid", "date", "league", "patch", "playoffs", "game", "side", "team_key",
                                  "kills", "opp_kills", "gamelength", "series_id", "datacompleteness"])
    tg = tg[tg["kills"].notna() & tg["opp_kills"].notna() & (tg["gamelength"] > 600)]
    tg = tg.sort_values(["date", "gameid", "side"]).reset_index(drop=True)
    tg["minutes"] = tg["gamelength"] / 60
    tg["ckpm"] = (tg["kills"] + tg["opp_kills"]) / tg["minutes"]
    team_cols = ["kills", "opp_kills", "ckpm", "minutes"]
    f = _ewm_prior(tg, "team_key", team_cols, 10).add_prefix("t_")
    f["t_games"] = tg.groupby("team_key").cumcount()
    tg = pd.concat([tg, f], axis=1)

    # One row per game: blue + red features.
    b = tg[tg["side"] == "Blue"].set_index("gameid")
    r = tg[tg["side"] == "Red"].set_index("gameid")
    g = b[["date", "league", "patch", "playoffs", "game", "series_id", "minutes"]].copy()
    g = g.join(r[[]], how="inner")
    g["total_kills"] = b["kills"] + b["opp_kills"]
    for c in ["t_kills", "t_opp_kills", "t_ckpm", "t_minutes", "t_games"]:
        g[f"blue_{c}"] = b[c]
        g[f"red_{c}"] = r.loc[g.index, c]
    # Symmetric combinations (side order should not matter for totals).
    g["exp_kills_cross"] = (g["blue_t_kills"] + g["red_t_opp_kills"] + g["red_t_kills"] + g["blue_t_opp_kills"]) / 2
    g["ckpm_mean"] = (g["blue_t_ckpm"] + g["red_t_ckpm"]) / 2
    g["ckpm_max"] = np.maximum(g["blue_t_ckpm"], g["red_t_ckpm"])
    g["minutes_mean"] = (g["blue_t_minutes"] + g["red_t_minutes"]) / 2
    g["games_min"] = np.minimum(g["blue_t_games"], g["red_t_games"])
    g = g.reset_index().sort_values("date").reset_index(drop=True)

    # League level and patch meta (earlier games only).
    g["g_ckpm"] = g["total_kills"] / g["minutes"]
    g["league_ckpm"] = g.groupby("league")["g_ckpm"].transform(lambda s: s.shift(1).ewm(halflife=100, min_periods=1).mean())
    g["league_kills"] = g.groupby("league")["total_kills"].transform(lambda s: s.shift(1).ewm(halflife=100, min_periods=1).mean())
    pc = g.groupby("patch")["g_ckpm"]
    g["patch_n"] = pc.cumcount()
    g["patch_ckpm"] = pc.transform(lambda s: s.shift(1).expanding().mean())
    roll = g.set_index("date")["g_ckpm"].shift(1).rolling("14D").mean()
    g["global14_ckpm"] = roll.to_numpy()
    g["patch_vs_global"] = g["patch_ckpm"] - g.groupby("league")["g_ckpm"].transform(
        lambda s: s.shift(1).ewm(halflife=400, min_periods=1).mean())

    # Player bloodiness: EWM of combined kills per minute in each player's games.
    pg = pd.read_parquet(PROC / "player_games.parquet",
                         columns=["gameid", "date", "side", "player_key", "teamkills", "teamdeaths", "gamelength"])
    pg = pg[pg["gamelength"] > 600].sort_values(["date", "gameid"])
    pg["ckpm"] = (pg["teamkills"] + pg["teamdeaths"]) / (pg["gamelength"] / 60)
    pg["p_ckpm"] = pg.groupby("player_key")["ckpm"].transform(lambda s: s.shift(1).ewm(halflife=15, min_periods=3).mean())
    lineup = pg.groupby("gameid")["p_ckpm"].agg(["mean", "count"]).rename(columns={"mean": "players_ckpm", "count": "players_n"})
    g = g.merge(lineup, left_on="gameid", right_index=True, how="left")

    # Matchup strength from the win model's features / predictions.
    gf = pd.read_parquet(PROC / "game_features.parquet", columns=["gameid", "diff_rating"])
    g = g.merge(gf, on="gameid", how="left")
    g["abs_rating_gap"] = g["diff_rating"].abs()
    gp = PROC / "gbm_game_preds.parquet"
    if gp.exists():
        p = pd.read_parquet(gp, columns=["gameid", "p_blue"])
        g = g.merge(p, on="gameid", how="left")
        g["fav_p"] = np.maximum(g["p_blue"], 1 - g["p_blue"])
    g["league_cat"] = g["league"].astype("category")
    return g


FEATURES = ["blue_t_kills", "blue_t_opp_kills", "red_t_kills", "red_t_opp_kills", "exp_kills_cross",
            "ckpm_mean", "ckpm_max", "minutes_mean", "games_min", "league_ckpm", "league_kills",
            "patch_n", "patch_ckpm", "global14_ckpm", "patch_vs_global", "players_ckpm", "players_n",
            "abs_rating_gap", "game", "playoffs", "league_cat"]
PARAMS = dict(objective="poisson", learning_rate=0.03, num_leaves=15, min_data_in_leaf=300,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
              verbose=-1, seed=7, num_threads=0)


def nb_logpmf(k, mu, r):
    return (gammaln(k + r) - gammaln(r) - gammaln(k + 1) + r * np.log(r / (r + mu)) + k * np.log(mu / (r + mu)))


def p_over(line, mu, r):
    """P(total > line) for half-point lines under NB(mean mu, dispersion r)."""
    p = r / (r + mu)
    return nbinom.sf(np.floor(line), r, p)


def fit_kills(g: pd.DataFrame, features=FEATURES) -> pd.DataFrame:
    X = g[features]
    y = g["total_kills"].astype(float)
    tr = (g["date"] >= _ts(TRAIN_START)) & (g["date"] < _ts(VALID[0]))
    va = (g["date"] >= _ts(VALID[0])) & (g["date"] < _ts(VALID[1]))
    dtr = lgb.Dataset(X[tr], y[tr], categorical_feature=["league_cat"])
    m = lgb.train(PARAMS, dtr, 5000, valid_sets=[lgb.Dataset(X[va], y[va], reference=dtr)],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    n_trees = m.best_iteration
    print(f"kills: {n_trees} trees (early-stopped on 2024-25)")
    imp = pd.Series(m.feature_importance("gain"), index=features)
    print("  top features:", (imp / imp.sum()).sort_values(ascending=False).head(8).round(3).to_dict())

    # Walk-forward monthly from 2024 with the fixed tree count.
    mu = np.full(len(g), np.nan)
    months = pd.date_range(_ts(VALID[0]), g["date"].max() + pd.offsets.MonthBegin(1), freq="MS")
    for m0, m1 in zip(months[:-1], months[1:]):
        cur = (g["date"] >= m0) & (g["date"] < m1)
        if not cur.any():
            continue
        trn = (g["date"] >= _ts(TRAIN_START)) & (g["date"] < m0)
        mod = lgb.train(PARAMS, lgb.Dataset(X[trn], y[trn], categorical_feature=["league_cat"]), n_trees)
        mu[cur.to_numpy()] = mod.predict(X[cur])
    g = g.assign(mu=mu)

    # NB dispersion fitted on validation predictions only.
    v = g[va & g["mu"].notna()]
    res = minimize_scalar(lambda lr: -nb_logpmf(v["total_kills"], v["mu"], np.exp(lr)).mean(),
                          bounds=(0, 8), method="bounded")
    r = float(np.exp(res.x))
    g["r"] = r
    print(f"  NB dispersion r={r:.1f}")
    return g


def report(g: pd.DataFrame) -> None:
    te = g["date"] >= _ts(TEST_START)
    va = (g["date"] >= _ts(VALID[0])) & (g["date"] < _ts(VALID[1]))
    # Baseline: league EWM mean with its own NB dispersion (fitted on validation).
    v = g[va & g["league_kills"].notna()]
    rb = float(np.exp(minimize_scalar(lambda lr: -nb_logpmf(v["total_kills"], v["league_kills"], np.exp(lr)).mean(),
                                      bounds=(0, 8), method="bounded").x))
    for name, msk in (("valid 2024-25", va), ("test 2026", te)):
        d = g[msk & g["mu"].notna() & g["league_kills"].notna()]
        y = d["total_kills"]
        out = {"n": len(d), "mae_model": round((y - d["mu"]).abs().mean(), 2),
               "mae_league": round((y - d["league_kills"]).abs().mean(), 2),
               "nll_model": round(-nb_logpmf(y, d["mu"], d["r"]).mean(), 4),
               "nll_league": round(-nb_logpmf(y, d["league_kills"], rb).mean(), 4)}
        # Over/under log loss at a line near each game's league average (like a book's line).
        line = np.floor(d["league_kills"]) + 0.5
        yo = (y > line).astype(float)
        pm = np.clip(p_over(line, d["mu"], d["r"]), 1e-4, 1 - 1e-4)
        pb = np.clip(p_over(line, d["league_kills"], rb), 1e-4, 1 - 1e-4)
        ll = lambda q: round(float(-np.mean(yo * np.log(q) + (1 - yo) * np.log(1 - q))), 4)
        out.update(ou_ll_model=ll(pm), ou_ll_league=ll(pb), over_rate=round(yo.mean(), 3),
                   over_pred=round(pm.mean(), 3))
        print(f"  {name}: {out}")


FB_FEATURES = ["blue_fb", "red_fb", "blue_fb_against", "red_fb_against", "diff_fb", "blue_ekpm", "red_ekpm",
               "league_blue_fb", "diff_rating", "p_blue", "game", "playoffs", "league_cat"]


def build_fb_frame() -> pd.DataFrame:
    """First blood: one row per game, target = blue team got first blood."""
    tg = pd.read_parquet(PROC / "team_games.parquet",
                         columns=["gameid", "date", "league", "playoffs", "game", "side", "team_key",
                                  "firstblood", "opp_firstblood", "kills", "opp_kills", "gamelength", "series_id"])
    tg = tg[tg["firstblood"].notna() & tg["opp_firstblood"].notna()]
    tg = tg.sort_values(["date", "gameid", "side"]).reset_index(drop=True)
    tg["fb"] = tg["firstblood"].astype(float)
    tg["fb_against"] = tg["opp_firstblood"].astype(float)
    # early kill tempo proxy: kills per minute of the team's games
    tg["ekpm"] = (tg["kills"] + tg["opp_kills"]) / (tg["gamelength"] / 60)
    f = _ewm_prior(tg, "team_key", ["fb", "fb_against", "ekpm"], 12)
    tg = pd.concat([tg[["gameid", "date", "league", "playoffs", "game", "side", "series_id", "fb"]],
                    f.add_prefix("t_")], axis=1)
    b = tg[tg["side"] == "Blue"].set_index("gameid")
    r = tg[tg["side"] == "Red"].set_index("gameid")
    g = b[["date", "league", "playoffs", "game", "series_id"]].join(r[[]], how="inner")
    g["blue_got_fb"] = b["fb"]
    g["blue_fb"], g["red_fb"] = b["t_fb"], r.loc[g.index, "t_fb"]
    g["blue_fb_against"], g["red_fb_against"] = b["t_fb_against"], r.loc[g.index, "t_fb_against"]
    g["blue_ekpm"], g["red_ekpm"] = b["t_ekpm"], r.loc[g.index, "t_ekpm"]
    g["diff_fb"] = (g["blue_fb"] + g["red_fb_against"]) - (g["red_fb"] + g["blue_fb_against"])
    g = g.reset_index().sort_values("date").reset_index(drop=True)
    g["league_blue_fb"] = g.groupby("league")["blue_got_fb"].transform(
        lambda s: s.shift(1).ewm(halflife=200, min_periods=1).mean())
    gf = pd.read_parquet(PROC / "game_features.parquet", columns=["gameid", "diff_rating"])
    g = g.merge(gf, on="gameid", how="left")
    if (PROC / "gbm_game_preds.parquet").exists():
        g = g.merge(pd.read_parquet(PROC / "gbm_game_preds.parquet", columns=["gameid", "p_blue"]),
                    on="gameid", how="left")
    g["league_cat"] = g["league"].astype("category")
    return g


def fit_binary(g: pd.DataFrame, features, target, name) -> pd.DataFrame:
    params = dict(PARAMS, objective="binary")
    X, y = g[features], g[target].astype(int)
    tr = (g["date"] >= _ts(TRAIN_START)) & (g["date"] < _ts(VALID[0]))
    va = (g["date"] >= _ts(VALID[0])) & (g["date"] < _ts(VALID[1]))
    dtr = lgb.Dataset(X[tr], y[tr], categorical_feature=["league_cat"])
    m = lgb.train(params, dtr, 5000, valid_sets=[lgb.Dataset(X[va], y[va], reference=dtr)],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    n_trees = max(m.best_iteration, 20)
    imp = pd.Series(m.feature_importance("gain"), index=features)
    print(f"{name}: {n_trees} trees; top features:",
          (imp / imp.sum()).sort_values(ascending=False).head(6).round(3).to_dict())
    p = np.full(len(g), np.nan)
    months = pd.date_range(_ts(VALID[0]), g["date"].max() + pd.offsets.MonthBegin(1), freq="MS")
    for m0, m1 in zip(months[:-1], months[1:]):
        cur = (g["date"] >= m0) & (g["date"] < m1)
        if cur.any():
            trn = (g["date"] >= _ts(TRAIN_START)) & (g["date"] < m0)
            mod = lgb.train(params, lgb.Dataset(X[trn], y[trn], categorical_feature=["league_cat"]), n_trees)
            p[cur.to_numpy()] = mod.predict(X[cur])
    g = g.assign(p=p)
    from lolbot.evaluate import scores
    for per, msk in (("valid 2024-25", va), ("test 2026", g["date"] >= _ts(TEST_START))):
        d = g[msk & g["p"].notna()]
        base = d["league_blue_fb"].fillna(0.5).clip(0.01, 0.99)
        print(f"  {per}: model {scores(d[target], d['p'])}  | league base rate logloss "
              f"{scores(d[target], base)['logloss']}  | spread of p: 10-90% "
              f"{d['p'].quantile(.1):.3f}-{d['p'].quantile(.9):.3f}")
    return g


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["kills", "fb"])
    a = ap.parse_args(argv)
    if a.what == "fb":
        g = fit_binary(build_fb_frame(), FB_FEATURES, "blue_got_fb", "first blood")
        g[["gameid", "date", "league", "series_id", "game", "blue_got_fb", "p"]].rename(
            columns={"p": "p_blue_fb"}).to_parquet(PROC / "fb_preds.parquet", index=False)
        print(f"wrote {PROC / 'fb_preds.parquet'}")
        return 0
    g = build_kills_frame()
    print(f"{len(g):,} games with kill data")
    g = fit_kills(g)
    report(g)
    g[["gameid", "date", "league", "series_id", "game", "total_kills", "mu", "r", "league_kills",
       "minutes"]].to_parquet(PROC / "kills_preds.parquet", index=False)
    print(f"wrote {PROC / 'kills_preds.parquet'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
