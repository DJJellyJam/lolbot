"""Scoring helpers for probabilistic predictions (all models use these)."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6

# Leagues where Kalshi/Polymarket liquidity is concentrated; reported separately.
MAJOR_LEAGUES = {"LCK", "LPL", "LEC", "LCS", "LTA N", "LTA S", "LTA", "LCP", "PCS", "VCS",
                 "CBLOL", "LJL", "WLDs", "MSI", "FST", "EWC", "Asia Master"}


def series_prob(p: np.ndarray | float, best_of: np.ndarray | int) -> np.ndarray:
    """P(win a best-of-n series) given an i.i.d. per-game win probability p."""
    p = np.asarray(p, dtype=float)
    n = np.asarray(best_of)
    q = 1 - p
    bo1 = p
    bo3 = p**2 * (1 + 2 * q)
    bo5 = p**3 * (1 + 3 * q + 6 * q**2)
    return np.select([n == 1, n == 3, n == 5], [bo1, bo3, bo5], default=np.nan)


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    m = ~(np.isnan(y) | np.isnan(p))
    y, p = y[m], p[m]
    if len(y) == 0:
        return {"n": 0}
    ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    brier = np.mean((p - y) ** 2)
    acc = np.mean((p > 0.5) == (y == 1))
    return {"n": int(len(y)), "logloss": round(float(ll), 4), "brier": round(float(brier), 4),
            "acc": round(float(acc), 4), "ece": round(float(ece(y, p)), 4)}


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return total


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)}).dropna()
    df["bin"] = pd.cut(df["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    return (df.groupby("bin", observed=True)
              .agg(n=("y", "size"), mean_pred=("p", "mean"), win_rate=("y", "mean"))
              .round(3))
