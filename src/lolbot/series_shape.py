"""Exact-score distribution of a best-of series, for decider / totals / handicap markets.

Treating the games of a series as independent coin flips with the model's per-game
probability p overstates how often a series goes the distance (2024-25 Bo3: 41%
predicted vs 36% actual; Bo5: 31% vs 26%). Games in one series share whatever made one
team stronger that day, so here the per-game probability for the whole series is
itself uncertain:

    p_series_day ~ Beta(kappa * p_eff, kappa * (1 - p_eff)),   logit p_eff = a * logit p

and each game is a coin flip with that p. `a` (sharpening) and `kappa` (how much the
day-strength varies; large = independent games) are fitted per best-of on the
2024-2025 validation window only, by maximising the likelihood of the exact scores.

Closed form: P(A wins need-j) = C(need-1+j, j) * E[p^need (1-p)^j], with
E[p^x (1-p)^y] = B(alpha + x, beta + y) / B(alpha, beta).

    python -m lolbot.series_shape [--model gbm]

writes data/processed/<model>_series_shape.parquet with, per series, the probability of
every exact score (columns "a_2_0", "a_2_1", "a_1_2", ... from team A's side).
"""
from __future__ import annotations

import argparse
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, expit, logit

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
VALID = ("2024-01-01", "2026-01-01")
TEST_START = "2026-01-01"


def score_labels(bo: int) -> list[tuple[int, int]]:
    """(wins_a, wins_b) for every possible final score of a best-of-`bo`."""
    need = bo // 2 + 1
    return [(need, j) for j in range(need)] + [(j, need) for j in range(need - 1, -1, -1)]


def score_probs(p: np.ndarray, bo: int, a: float, log_kappa: float) -> np.ndarray:
    """Matrix [n_series, n_scores] of exact-score probabilities (order = score_labels)."""
    need = bo // 2 + 1
    pe = expit(a * logit(np.clip(p, 1e-4, 1 - 1e-4)))
    k = np.exp(log_kappa)
    al, be = k * pe, k * (1 - pe)
    base = betaln(al, be)
    cols = []
    for wa, wb in score_labels(bo):
        if wa == need:   # A wins the last game: A has need wins, B has wb
            cols.append(comb(need - 1 + wb, wb) * np.exp(betaln(al + need, be + wb) - base))
        else:            # B wins
            cols.append(comb(need - 1 + wa, wa) * np.exp(betaln(al + wa, be + need) - base))
    m = np.column_stack(cols)
    return m / m.sum(axis=1, keepdims=True)


def _observed_index(wins_a: np.ndarray, wins_b: np.ndarray, bo: int) -> np.ndarray:
    labels = {s: i for i, s in enumerate(score_labels(bo))}
    return np.array([labels.get((int(x), int(y)), -1) for x, y in zip(wins_a, wins_b)])


def fit(p: np.ndarray, idx: np.ndarray, bo: int) -> tuple[float, float]:
    ok = idx >= 0
    p, idx = p[ok], idx[ok]

    def nll(theta):
        m = score_probs(p, bo, theta[0], theta[1])
        return -np.log(m[np.arange(len(idx)), idx] + 1e-12).mean()

    r = minimize(nll, x0=[1.0, np.log(20.0)], method="Nelder-Mead",
                 options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 2000})
    return float(r.x[0]), float(r.x[1])


def evaluate(p, idx, bo, a, lk) -> dict:
    ok = idx >= 0
    m = score_probs(p[ok], bo, a, lk)
    need = bo // 2 + 1
    labels = score_labels(bo)
    dec = np.array([wa + wb == bo for wa, wb in labels])
    a_wins = np.array([wa == need for wa, _ in labels])
    obs = idx[ok]
    pd_ = m[:, dec].sum(1)
    pw = m[:, a_wins].sum(1)
    y_dec = dec[obs].astype(float)
    y_w = a_wins[obs].astype(float)
    ll = lambda y, q: float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
    return {"n": int(ok.sum()), "score_ll": round(float(-np.log(m[np.arange(len(obs)), obs]).mean()), 4),
            "decider_ll": round(ll(y_dec, pd_), 4), "decider_pred": round(float(pd_.mean()), 3),
            "decider_act": round(float(y_dec.mean()), 3), "win_ll": round(ll(y_w, pw), 4)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gbm")
    a_ = ap.parse_args(argv)
    s = pd.read_parquet(PROC / f"{a_.model}_series_preds.parquet")
    s = s[s["p_game_a"].notna()].copy()
    va = (s["start"] >= pd.Timestamp(VALID[0], tz="UTC")) & (s["start"] < pd.Timestamp(VALID[1], tz="UTC"))
    te = s["start"] >= pd.Timestamp(TEST_START, tz="UTC")
    out = []
    for bo in (3, 5):
        b = s["best_of"] == bo
        idx = _observed_index(s["wins_a"].to_numpy(), s["wins_b"].to_numpy(), bo)
        p = s["p_game_a"].to_numpy()
        a, lk = fit(p[(va & b).to_numpy()], idx[(va & b).to_numpy()], bo)
        print(f"Bo{bo}: sharpening a={a:.3f}, kappa={np.exp(lk):.1f} (fitted on 2024-25)")
        for name, (aa, kk) in (("iid", (1.0, np.log(1e6))), ("shape", (a, lk))):
            for per, msk in (("valid", va & b), ("test 2026", te & b)):
                print(f"   {name:<6}{per:<10} {evaluate(p[msk.to_numpy()], idx[msk.to_numpy()], bo, aa, kk)}")
        m = score_probs(p[b.to_numpy()], bo, a, lk)
        cols = [f"a_{wa}_{wb}" for wa, wb in score_labels(bo)]
        out.append(pd.concat([s.loc[b, ["series_id", "start", "best_of", "p_game_a", "p_series_a",
                                        "wins_a", "wins_b"]].reset_index(drop=True),
                              pd.DataFrame(m, columns=cols)], axis=1))
    res = pd.concat(out, ignore_index=True)
    res.to_parquet(PROC / f"{a_.model}_series_shape.parquet", index=False)
    print(f"wrote {PROC / f'{a_.model}_series_shape.parquet'} ({len(res):,} series)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
