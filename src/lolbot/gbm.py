"""LightGBM game model on roster-aware rating gap + pre-game team form features.

Train: 2021-2023.  Early stopping + series calibration: 2024-2025 (validation).
Test: 2026+ (scored once). Features are blue-minus-red differences, so the
side-neutral probability for series pricing is the average of the model with
the teams in each orientation: 0.5 * (f(x) + 1 - f(-x)).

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
INTERNATIONAL = {"WLDs", "MSI", "FST", "EWC", "Asia Master", "AM", "DCup", "KeSPA Cup"}

PARAMS = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
              verbose=-1, seed=7)


def feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    diff = [c for c in df.columns if c.startswith("diff_")]
    X = df[diff].copy()
    X["playoffs"] = df["playoffs"].astype(float)
    X["game_num"] = df["game"].astype(float)
    X["international"] = df["league"].isin(INTERNATIONAL).astype(float)
    return X, diff


def swapped(X: pd.DataFrame, diff: list[str]) -> pd.DataFrame:
    Y = X.copy()
    Y[diff] = -Y[diff]
    return Y


def main() -> int:
    df = pd.read_parquet(PROC / "game_features.parquet")
    X, diff = feature_frame(df)
    y = df["blue_win"].astype(int)
    tr = (df["date"] >= pd.Timestamp(TRAIN_START, tz="UTC")) & (df["date"] < pd.Timestamp(VALID[0], tz="UTC"))
    va = (df["date"] >= pd.Timestamp(VALID[0], tz="UTC")) & (df["date"] < pd.Timestamp(VALID[1], tz="UTC"))
    te = df["date"] >= pd.Timestamp(TEST_START, tz="UTC")
    mono = [1 if c == "diff_rating" else 0 for c in X.columns]

    dtr = lgb.Dataset(X[tr], y[tr])
    dva = lgb.Dataset(X[va], y[va], reference=dtr)
    model = lgb.train({**PARAMS, "monotone_constraints": mono}, dtr, num_boost_round=5000,
                      valid_sets=[dva], callbacks=[lgb.early_stopping(200, verbose=False)])
    print(f"trained {model.best_iteration} trees on {tr.sum():,} games "
          f"(valid {va.sum():,}, test {te.sum():,})")

    p_blue = model.predict(X, num_iteration=model.best_iteration)
    p_swap = model.predict(swapped(X, diff), num_iteration=model.best_iteration)
    preds = df[["gameid", "date", "league", "series_id", "game", "blue_key", "red_key", "blue_win"]].copy()
    preds["p_blue"] = p_blue
    preds["p_blue_neutral"] = 0.5 * (p_blue + 1 - p_swap)

    hyb = pd.read_parquet(PROC / "hybrid_game_preds.parquet").set_index("gameid")["p_blue"]
    t = preds[te]
    print(f"\n=== TEST {TEST_START}+ : game level ===")
    print("hybrid ratings ", scores(t["blue_win"], hyb.reindex(t["gameid"]).values))
    print("gbm            ", scores(t["blue_win"], t["p_blue"]))
    m = t["league"].isin(MAJOR_LEAGUES)
    print("hybrid (major) ", scores(t.loc[m, "blue_win"], hyb.reindex(t.loc[m, "gameid"]).values))
    print("gbm (major)    ", scores(t.loc[m, "blue_win"], t.loc[m, "p_blue"]))

    series = pd.read_parquet(PROC / "series.parquet")
    print("\nSeries calibration (fitted on validation):")
    sp = calibrate_series(series_raw(preds, series))
    hs = pd.read_parquet(PROC / "hybrid_series_preds.parquet").set_index("series_id")["p_series_a"]
    st = _window(sp, "start", TEST_START)
    print(f"\n=== TEST {TEST_START}+ : series level ===")
    print("hybrid all     ", scores(st["a_win"], hs.reindex(st["series_id"]).values))
    print("gbm all        ", scores(st["a_win"], st["p_series_a"]))
    stm = st[st["league"].isin(MAJOR_LEAGUES)]
    print("hybrid major   ", scores(stm["a_win"], hs.reindex(stm["series_id"]).values))
    print("gbm major      ", scores(stm["a_win"], stm["p_series_a"]))
    print("\nCalibration (test, game level):")
    print(calibration_table(t["blue_win"], t["p_blue"]).to_string())

    imp = pd.Series(model.feature_importance("gain"), index=X.columns).sort_values(ascending=False)
    print("\nTop features by gain:")
    print((imp / imp.sum()).head(12).round(3).to_string())

    preds.to_parquet(PROC / "gbm_game_preds.parquet", index=False)
    sp.to_parquet(PROC / "gbm_series_preds.parquet", index=False)
    model.save_model(str(PROC / "gbm_model.txt"), num_iteration=model.best_iteration)
    print(f"\nSaved predictions and model to {PROC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
