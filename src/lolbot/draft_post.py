"""H13: post-draft game-win model for per-map markets.

p_post = logistic( a*logit(p_pre) + b . draft_diffs ), refitted monthly on all earlier
games (walk-forward). p_pre is the adopted pre-draft model's game prediction with the
actual lineup and sides (trpr_game_preds; at draft time both are known). Draft diffs are
blue minus red over the five players, all pre-game (lolbot.draft build -> draft_post):

  ch_games   mean log(1 + decayed games on the champion picked)
  ch_wr      mean (shrunk win rate on that champion - 0.5)
  ch_meta    mean (champion's win rate on this patch, shrunk - 0.5)
  ch_top3    number of players on one of their top-3 champions
  ban_best   number of players whose most-played champion was banned in this game

Each group is scored alone on top of p_pre and all together; 2024-25 is the gate, 2026
is shown separately.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from lolbot.ratings import PROC

GROUPS = {"ch_games": ["d_ch_games"], "ch_wr": ["d_ch_wr"], "ch_meta": ["d_ch_meta"],
          "ch_top3": ["d_ch_top3"], "ban_best": ["d_ban_best"]}


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _ece(y, p, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any())


def frame(pre: str = "trpr") -> pd.DataFrame:
    post = pd.read_parquet(PROC / "draft_post.parquet")
    post["ch_games"] = np.log1p(post["on_games"])
    post["ch_wr"] = post["on_wr"] - 0.5
    post["ch_meta"] = post["on_strength"] - 0.5
    agg = post.groupby(["gameid", "side"]).agg(ch_games=("ch_games", "mean"), ch_wr=("ch_wr", "mean"),
                                                ch_meta=("ch_meta", "mean"), ch_top3=("on_top3", "sum"),
                                                ban_best=("banned_off_best", "sum"), n=("ch_games", "size"))
    agg = agg[agg["n"] == 5]
    b = agg.xs("Blue", level="side")
    r = agg.xs("Red", level="side")
    ix = b.index.intersection(r.index)
    d = pd.DataFrame({f"d_{c}": (b.loc[ix, c] - r.loc[ix, c]) for c in ["ch_games", "ch_wr", "ch_meta", "ch_top3", "ban_best"]})
    gp = pd.read_parquet(PROC / f"{pre}_game_preds.parquet").dropna(subset=["p_blue"])
    f = gp.merge(d, left_on="gameid", right_index=True)
    f["lp"] = _logit(f["p_blue"].to_numpy())
    f["month"] = f["date"].dt.tz_convert(None).dt.to_period("M")
    return f.sort_values("date").reset_index(drop=True)


def walk(f: pd.DataFrame, cols: list[str], min_train: int = 3000) -> np.ndarray:
    out = np.full(len(f), np.nan)
    X = f[["lp"] + cols].to_numpy()
    y = f["blue_win"].to_numpy()
    for m in sorted(f["month"].unique()):
        tr = (f["month"] < m).to_numpy()
        if tr.sum() < min_train:
            continue
        te = (f["month"] == m).to_numpy()
        lr = LogisticRegression(C=1.0, max_iter=500).fit(X[tr], y[tr])
        out[te] = lr.predict_proba(X[te])[:, 1]
    return out


def run() -> None:
    f = frame()
    print(f"post-draft frame: {len(f):,} games with all 10 picks and a pre-draft prediction")
    variants = {"pre only (recalibrated)": []}
    variants.update({g: c for g, c in GROUPS.items()})
    variants["all draft"] = sum(GROUPS.values(), [])
    preds = {k: walk(f, c) for k, c in variants.items()}
    y = f["blue_win"].to_numpy()
    rows = []
    for period, mask in (("2024-25 (gate)", f["date"].dt.year.isin([2024, 2025])), ("2026 (test)", f["date"].dt.year == 2026)):
        m = mask.to_numpy() & np.isfinite(preds["all draft"])
        base = _ll(y[m], preds["pre only (recalibrated)"][m])
        for k, p in preds.items():
            l = _ll(y[m], p[m])
            dd = l - base
            rows.append({"period": period, "variant": k, "n": int(m.sum()), "logloss": l.mean(),
                         "d_vs_pre": dd.mean(), "se": dd.std() / np.sqrt(m.sum()), "ece": _ece(y[m], p[m])})
    res = pd.DataFrame(rows)
    res["t"] = res["d_vs_pre"] / res["se"].replace(0, np.nan)
    print(res.round(5).to_string(index=False))
    lr = LogisticRegression(C=1.0, max_iter=500).fit(f[["lp"] + variants["all draft"]], f["blue_win"])
    print("full-sample coefficients:", dict(zip(["lp"] + variants["all draft"], lr.coef_[0].round(3))))
    out = f[["gameid", "date", "league", "series_id", "game", "blue_win", "p_blue"]].copy()
    out["p_post"] = preds["ch_meta"]          # the kept variant (H13)
    out["p_post_all"] = preds["all draft"]
    out["p_pre_recal"] = preds["pre only (recalibrated)"]
    out.to_parquet(PROC / "postdraft_game_preds.parquet", index=False)
    res.to_csv(PROC / "postdraft_results.csv", index=False)
