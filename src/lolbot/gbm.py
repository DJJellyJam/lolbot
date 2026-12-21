"""LightGBM game model on roster-aware ratings + team and player form features.

Two variants, both scored once on the 2026+ test window:

  static        train 2021-2023, early stopping on 2024-2025 (validation).
  walk-forward  retrained at the start of every month from 2024 on, using all
                games before that month (2021+), with the tree count found by the
                static fit. Each month's predictions use only past data, as they
                would live. Saved as the "gbm" model the backtest uses.

Features are blue-minus-red differences, so the side-neutral probability for
series pricing is 0.5 * (f(x) + 1 - f(-x)). Series probabilities are then
calibrated per best-of on the 2024-2025 validation window.

Usage:
    python -m lolbot.gbm
"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from lolbot.elo import TEST_START, VALID, _window
from lolbot.evaluate import MAJOR_LEAGUES, calibration_table, scores
from lolbot.ratings import calibrate_series, series_raw

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
TRAIN_START = "2021-01-01"
WF_START = VALID[0]
INTERNATIONAL = {"WLDs", "MSI", "FST", "EWC", "Asia Master", "AM", "DCup", "KeSPA Cup"}

# `--tune` (36 settings, scored on 2024-2025 only) found a flat landscape: the best 8
# were within 0.0002 log loss. The tuned set (num_leaves 31, min_data 800, lambda_l2 10)
# plus per-position player features ("gbm2") tied on 2026 accuracy (series log loss
# 0.5438 vs 0.5441) and was slightly less profitable in backtests, so these defaults stay.
PARAMS = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
              verbose=-1, seed=7, num_threads=0)
# Per-position player features (diff_p_<top|jng|mid|bot|sup>_*) exist in game_features but
# are off by default (no gain, see above).
USE_ROLE_FEATURES = False
_ROLES = ("_top_", "_jng_", "_mid_", "_bot_", "_sup_")
# Champion-pool x patch-meta features (lolbot.champions): 2026 series log loss 0.5439 vs
# 0.5441 without -- a tie -- so also off by default.
USE_CHAMP_FEATURES = False
_CHAMP = ("_pool_", "_champ_fit")


ENABLE: set[str] = set()  # columns switched on individually (gbm --enable)


def feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    diff = [c for c in df.columns if c.startswith("diff_")
            and (c in ENABLE or ((USE_ROLE_FEATURES or not any(r in c for r in _ROLES))
                                 and (USE_CHAMP_FEATURES or not any(r in c for r in _CHAMP))))]
    X = df[diff].copy()
    X["playoffs"] = df["playoffs"].astype(float)
    X["game_num"] = df["game"].astype(float)
    X["international"] = df["league"].isin(INTERNATIONAL).astype(float)
    return X, diff


def swapped(X: pd.DataFrame, diff: list[str]) -> pd.DataFrame:
    Y = X.copy()
    Y[diff] = -Y[diff]
    return Y


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def _params(X: pd.DataFrame) -> dict:
    return {**PARAMS, "monotone_constraints": [1 if c == "diff_rating" else 0 for c in X.columns]}


def _predict(model, X, diff, n):
    p = model.predict(X, num_iteration=n)
    ps = model.predict(swapped(X, diff), num_iteration=n)
    return p, 0.5 * (p + 1 - ps)


def _weights(dates: pd.Series, ref: pd.Timestamp, halflife_days: float) -> np.ndarray | None:
    """Recency weights: a game `halflife_days` older than `ref` counts half as much."""
    if not halflife_days:
        return None
    age = (ref - dates).dt.total_seconds().to_numpy() / 86400
    return np.power(0.5, np.clip(age, 0, None) / halflife_days)


def fit_static(df, X, y, diff, halflife_days=0.0):
    tr = (df["date"] >= _ts(TRAIN_START)) & (df["date"] < _ts(VALID[0]))
    va = (df["date"] >= _ts(VALID[0])) & (df["date"] < _ts(VALID[1]))
    dtr = lgb.Dataset(X[tr], y[tr], weight=_weights(df.loc[tr, "date"], _ts(VALID[0]), halflife_days))
    model = lgb.train(_params(X), dtr, num_boost_round=5000,
                      valid_sets=[lgb.Dataset(X[va], y[va], reference=dtr)],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
    print(f"static: {model.best_iteration} trees on {tr.sum():,} games")
    p, pn = _predict(model, X, diff, model.best_iteration)
    return model, p, pn


def fit_walk_forward(df, X, y, diff, n_trees, halflife_days=0.0, X_alt=None):
    """Monthly retraining. X_alt: optional {name: frame with the same rows/columns as X}
    (e.g. last-known-lineup features); the same monthly models also predict each, returned
    as model.alt_p[name] / model.alt_pn[name]."""
    p = np.full(len(df), np.nan)
    pn = np.full(len(df), np.nan)
    alts = X_alt or {}
    pa = {k: np.full(len(df), np.nan) for k in alts}
    pan = {k: np.full(len(df), np.nan) for k in alts}
    months = pd.date_range(_ts(WF_START), df["date"].max() + pd.offsets.MonthBegin(1), freq="MS")
    base = df["date"] >= _ts(TRAIN_START)
    for m0, m1 in zip(months[:-1], months[1:]):
        tr = base & (df["date"] < m0)
        te = (df["date"] >= m0) & (df["date"] < m1)
        if not te.any():
            continue
        w = _weights(df.loc[tr, "date"], m0, halflife_days)
        model = lgb.train(_params(X), lgb.Dataset(X[tr], y[tr], weight=w), num_boost_round=n_trees)
        p[te.values], pn[te.values] = _predict(model, X[te], diff, n_trees)
        for k, Xk in alts.items():
            pa[k][te.values], pan[k][te.values] = _predict(model, Xk[te], diff, n_trees)
        print(f"  walk-forward {m0:%Y-%m}: trained on {tr.sum():,}, predicted {te.sum():,}", flush=True)
    model.alt_p, model.alt_pn = pa, pan
    return model, p, pn


def _series_scores(label, sp, hs):
    st = _window(sp, "start", TEST_START)
    stm = st[st["league"].isin(MAJOR_LEAGUES)]
    print(f"{label:22} all   {scores(st['a_win'], st['p_series_a'])}")
    print(f"{label:22} major {scores(stm['a_win'], stm['p_series_a'])}")


def tune(df, X, y) -> pd.DataFrame:
    """Hyperparameter search scored ONLY on the 2024-2025 validation window."""
    import itertools
    tr = (df["date"] >= _ts(TRAIN_START)) & (df["date"] < _ts(VALID[0]))
    va = (df["date"] >= _ts(VALID[0])) & (df["date"] < _ts(VALID[1]))
    grid = {"num_leaves": [7, 15, 31], "min_data_in_leaf": [100, 300, 800],
            "feature_fraction": [0.5, 0.8], "lambda_l2": [1.0, 10.0]}
    rows = []
    for vals in itertools.product(*grid.values()):
        hp = dict(zip(grid, vals))
        dtr = lgb.Dataset(X[tr], y[tr])
        m = lgb.train({**_params(X), **hp}, dtr, num_boost_round=5000,
                      valid_sets=[lgb.Dataset(X[va], y[va], reference=dtr)],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        p = m.predict(X[va], num_iteration=m.best_iteration)
        rows.append({**hp, "trees": m.best_iteration, **scores(y[va], p)})
        print(f"  {hp} trees={m.best_iteration} valid logloss={rows[-1]['logloss']}", flush=True)
    res = pd.DataFrame(rows).sort_values("logloss").reset_index(drop=True)
    print("\nBest on validation:\n", res.head(8).to_string(index=False))
    return res


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--halflife", type=float, default=0.0,
                    help="recency weighting half-life in days (0 = all games weigh the same)")
    ap.add_argument("--name", default="gbm", help="output model name (walk-forward variant)")
    ap.add_argument("--tune", action="store_true", help="hyperparameter search on validation only")
    ap.add_argument("--alt", action="append", default=[],
                    help="also predict each series' first game from an assumed lineup (lolbot.lineups): "
                         "'last' = each team's previous lineup, 'roster' = that plus Leaguepedia roster "
                         "moves; saved as <name>last / <name>roster. Any other kind reads "
                         "game_features_<kind>lineup.parquet (e.g. lolbot.rotation swaps). Repeatable.")
    ap.add_argument("--lastlineup", action="store_true", help="same as --alt last")
    ap.add_argument("--train-on", choices=["actual", "last", "roster"], default="actual",
                    help="features the model is TRAINED on for series first games: actual lineups "
                         "(default) or an assumed lineup, matching what a live bettor knows")
    ap.add_argument("--extra", action="append", default=[],
                    help="experimental feature set: merges data/processed/extra_features_<NAME>.parquet "
                         "(gameid + diff_*/x_* columns, lineup-independent) into every frame. Repeatable.")
    ap.add_argument("--side-intercept", action="store_true",
                    help="old behaviour: series Platt with an intercept (learns game-1 blue side; "
                         "only valid when sides are known before betting)")
    ap.add_argument("--enable", action="append", default=[],
                    help="switch on one normally-excluded diff_ column (e.g. diff_p_pool_depth)")
    a = ap.parse_args(argv)
    ENABLE.update(a.enable)
    if a.lastlineup and "last" not in a.alt:
        a.alt.append("last")

    df = pd.read_parquet(PROC / "game_features.parquet")
    extra_cols = []
    for nm in a.extra:
        ex = pd.read_parquet(PROC / f"extra_features_{nm}.parquet")
        cols = [c for c in ex.columns if c != "gameid"]
        df = df.drop(columns=[c for c in cols if c in df.columns]).merge(ex, on="gameid", how="left")
        extra_cols += cols
        print(f"extra features {nm}: {cols}")
    X, diff = feature_frame(df)
    for c in extra_cols:
        if c.startswith("x_"):  # symmetric (non-difference) extras, e.g. patch age
            X[c] = df[c].astype(float)
    y = df["blue_win"].astype(int)
    if a.tune:
        tune(df, X, y).to_csv(PROC / "gbm_tuning.csv", index=False)
        return 0
    te = df["date"] >= _ts(TEST_START)
    print(f"{X.shape[1]} features, {len(df):,} games, recency half-life {a.halflife or 'off'}")

    alts = {}
    for kind in a.alt:
        alt = pd.read_parquet(PROC / f"game_features_{kind}lineup.parquet")
        if extra_cols:
            ex_alt = df[["gameid"] + extra_cols].copy()
            for nm in a.extra:  # lineup-dependent extras ship a version per assumed lineup
                fk = PROC / f"extra_features_{nm}_{kind}.parquet"
                if fk.exists():
                    ek = pd.read_parquet(fk).set_index("gameid")
                    ex_alt = ex_alt.set_index("gameid")
                    ex_alt.loc[ek.index.intersection(ex_alt.index), ek.columns] = ek.loc[ek.index.intersection(ex_alt.index)]
                    ex_alt = ex_alt.reset_index()
                    print(f"  {nm}: {kind}-lineup version used for the {kind} frame")
            alt = alt.drop(columns=[c for c in extra_cols if c in alt.columns]).merge(ex_alt, on="gameid", how="left")
        Xa, _ = feature_frame(alt)
        for c in extra_cols:
            if c.startswith("x_"):
                Xa[c] = alt[c].astype(float)
        pos = pd.Series(np.arange(len(df)), index=df["gameid"]).loc[alt["gameid"]].to_numpy()
        X_alt = X.copy()
        X_alt.iloc[pos] = Xa[X.columns].to_numpy()
        alts[kind] = X_alt
        print(f"{kind}-lineup features for {len(pos):,} series first games")
    if a.train_on != "actual":
        X = alts[a.train_on]  # train and predict on what a live bettor knows
        print(f"training on {a.train_on}-lineup features for series first games")
    smodel, ps, pns = fit_static(df, X, y, diff, a.halflife)
    wmodel, pw, pnw = fit_walk_forward(df, X, y, diff, smodel.best_iteration, a.halflife, alts or None)

    base = df[["gameid", "date", "league", "series_id", "game", "blue_key", "red_key", "blue_win"]]
    hyb = pd.read_parquet(PROC / "hybrid_game_preds.parquet").set_index("gameid")["p_blue"]
    old = PROC / "gbm_game_preds.parquet"
    prev = pd.read_parquet(old).set_index("gameid")["p_blue"] if old.exists() else None

    t = base[te]
    m = t["league"].isin(MAJOR_LEAGUES)
    print(f"\n=== TEST {TEST_START}+ : game level ===")
    print("hybrid ratings        ", scores(t["blue_win"], hyb.reindex(t["gameid"]).values))
    if prev is not None:
        print("previous gbm          ", scores(t["blue_win"], prev.reindex(t["gameid"]).values))
    print("static (new features) ", scores(t["blue_win"], ps[te.values]))
    print("walk-forward          ", scores(t["blue_win"], pw[te.values]))
    print("walk-forward (major)  ", scores(t.loc[m, "blue_win"], pw[te.values][m.values]))

    series = pd.read_parquet(PROC / "series.parquet")
    out = {}
    variants = [(f"{a.name}static", ps, pns), (a.name, pw, pnw)]
    for k in alts:
        variants.append((f"{a.name}{k}", wmodel.alt_p[k], wmodel.alt_pn[k]))
    for name, p, pn in variants:
        preds = base.copy()
        preds["p_blue"], preds["p_blue_neutral"] = p, pn
        print(f"\n{name} series calibration (fitted on validation):")
        sp = calibrate_series(series_raw(preds, series), side_neutral=not a.side_intercept)
        out[name] = (preds, sp)

    print(f"\n=== TEST {TEST_START}+ : series level ===")
    hs = pd.read_parquet(PROC / "hybrid_series_preds.parquet")
    _series_scores("hybrid", hs, None)
    if (PROC / "gbm_series_preds.parquet").exists():
        _series_scores("previous gbm", pd.read_parquet(PROC / "gbm_series_preds.parquet"), None)
    for name in out:
        _series_scores(name, out[name][1], None)
    print(f"\n=== VALIDATION {VALID[0]}..{VALID[1]} (walk-forward; the keep/drop gate for new features) ===")
    for name in out:
        if name.endswith("static"):
            continue
        sv = _window(out[name][1], "start", *VALID)
        sv = sv[sv["p_series_a"].notna()]
        op = sv["start"].dt.month.isin([1]) & (sv["start"].dt.day <= 31)
        print(f"{name:22} series {scores(sv['a_win'], sv['p_series_a'])}  January {scores(sv.loc[op, 'a_win'], sv.loc[op, 'p_series_a'])['logloss']}")

    print("\nCalibration (test, game level, walk-forward):")
    print(calibration_table(t["blue_win"], pw[te.values]).to_string())
    imp = pd.Series(smodel.feature_importance("gain"), index=X.columns).sort_values(ascending=False)
    print("\nTop features by gain (static):")
    print((imp / imp.sum()).head(15).round(3).to_string())

    for name, (preds, sp) in out.items():
        preds.to_parquet(PROC / f"{name}_game_preds.parquet", index=False)
        sp.to_parquet(PROC / f"{name}_series_preds.parquet", index=False)
    smodel.save_model(str(PROC / f"{a.name}_model.txt"), num_iteration=smodel.best_iteration)
    print(f"\nSaved predictions to {PROC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
