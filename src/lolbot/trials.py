"""Paired comparison of feature trials against a baseline on the 2024-25 validation window.

  series   honest series log loss (<name>last or <name>roster) paired per series, with SE
  game     game-level log loss on games 2+ (sides known; per-map markets), paired per game

    python -m lolbot.trials --base trbase --trials trpatch trsched trside --kind last
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from lolbot.elo import VALID
from lolbot.evaluate import scores
from lolbot.ratings import PROC


def _ll(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _win(d, col):
    return d[(d[col] >= pd.Timestamp(VALID[0], tz="UTC")) & (d[col] < pd.Timestamp(VALID[1], tz="UTC"))]


def compare(base: str, trials: list[str], kind: str = "last", base_kind: str | None = None) -> pd.DataFrame:
    rows = []
    b = _win(pd.read_parquet(PROC / f"{base}{base_kind or kind}_series_preds.parquet"), "start").dropna(subset=["p_series_a", "a_win"])
    bg = _win(pd.read_parquet(PROC / f"{base}_game_preds.parquet"), "date").dropna(subset=["p_blue", "blue_win"])
    bg = bg[bg["game"] >= 2]
    for t in trials:
        s = _win(pd.read_parquet(PROC / f"{t}{kind}_series_preds.parquet"), "start").set_index("series_id")
        bb = b.set_index("series_id")
        idx = bb.index.intersection(s.dropna(subset=["p_series_a"]).index)
        d = _ll(bb.loc[idx, "a_win"], s.loc[idx, "p_series_a"]) - _ll(bb.loc[idx, "a_win"], bb.loc[idx, "p_series_a"])
        g = _win(pd.read_parquet(PROC / f"{t}_game_preds.parquet"), "date").set_index("gameid")
        bgi = bg.set_index("gameid")
        gi = bgi.index.intersection(g.dropna(subset=["p_blue"]).index)
        dg = _ll(bgi.loc[gi, "blue_win"], g.loc[gi, "p_blue"]) - _ll(bgi.loc[gi, "blue_win"], bgi.loc[gi, "p_blue"])
        sc = scores(bb.loc[idx, "a_win"], s.loc[idx, "p_series_a"])
        rows.append({"trial": t, "kind": kind, "n_series": len(idx), "series_ll": sc["logloss"],
                     "d_series_ll": d.mean(), "se": d.std() / np.sqrt(len(d)), "t": d.mean() / (d.std() / np.sqrt(len(d))),
                     "ece": sc["ece"], "base_ece": scores(bb.loc[idx, "a_win"], bb.loc[idx, "p_series_a"])["ece"],
                     "n_games2+": len(gi), "d_game2_ll": dg.mean(), "se_game": dg.std() / np.sqrt(len(dg))})
    df = pd.DataFrame(rows)
    print(df.round(5).to_string(index=False))
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="trbase")
    ap.add_argument("--trials", nargs="+", required=True)
    ap.add_argument("--kind", default="last")
    ap.add_argument("--base-kind", default=None, help="lineup kind of the baseline (default: same as --kind)")
    a = ap.parse_args(argv)
    compare(a.base, a.trials, a.kind, a.base_kind)
    return 0


if __name__ == "__main__":
    sys.exit(main())
