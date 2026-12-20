"""How much does stale data cost? (and, later, the fast January update routine)

  staleness   For every day D in a window and lag L in {0,1,3,7} days, predict the series
              played on day D using only data from before D - L (the live pipeline in
              lolbot.live, one fixed monthly model). Same series at every lag, so the
              comparison is paired.

    python -m lolbot.freshness staleness --start 2026-07-01 --days 31
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from lolbot.evaluate import scores
from lolbot.live import PROC, calibrators, features_for, final_model, predict
from lolbot.lineups import player_states

LAGS = (0, 1, 3, 7)


def staleness(start: str, days: int, lags=LAGS) -> pd.DataFrame:
    games = pd.read_parquet(PROC / "games.parquet")
    tg = pd.read_parquet(PROC / "team_games.parquet")
    pg = pd.read_parquet(PROC / "player_games.parquet")
    gf = pd.read_parquet(PROC / "game_features.parquet")
    series = pd.read_parquet(PROC / "series.parquet")
    series = series[series["best_of"].isin([1, 3, 5]) & series["a_win"].notna()]
    d0 = pd.Timestamp(start, tz="UTC")
    model = final_model(d0, gf)          # one model for all runs: this measures the data
    platt, shape = calibrators()
    out = []
    for i in range(-max(lags), days):
        asof = d0 + pd.Timedelta(days=i)
        t0 = time.time()
        targets = []
        for L in lags:
            day = asof + pd.Timedelta(days=L)
            if not (d0 <= day < d0 + pd.Timedelta(days=days)):
                continue
            s = series[(series["start"] >= day) & (series["start"] < day + pd.Timedelta(days=1))]
            targets.append(s.assign(lag=L))
        if not targets:
            continue
        tgt = pd.concat(targets, ignore_index=True)
        if tgt.empty:
            continue
        mu = tgt[["team_a", "team_b", "start", "best_of", "league"]]
        st = player_states(pg[pg["date"] < asof])
        feats = features_for(mu, asof, games, tg, pg, states=st)
        pr = predict(feats, model, platt, shape)
        tgt = tgt.reset_index(drop=True)
        tgt["p_series"] = pr["p_series_a"].to_numpy()
        tgt["p_game"] = pr["p_game_a"].to_numpy()
        tgt["asof"] = asof
        out.append(tgt[["series_id", "start", "league", "best_of", "lag", "asof", "a_win", "p_series", "p_game"]])
        print(f"asof {asof:%Y-%m-%d}: {len(tgt)} series ({tgt['lag'].value_counts().sort_index().to_dict()}) "
              f"{time.time() - t0:.0f}s", flush=True)
    res = pd.concat(out, ignore_index=True)
    res.to_parquet(PROC / f"staleness_{start}_{days}d.parquet", index=False)
    report(res)
    return res


def report(res: pd.DataFrame) -> None:
    n_l = res["lag"].nunique()
    full = res.groupby("series_id")["lag"].nunique()
    r = res[res["series_id"].isin(full[full == n_l].index)]
    print(f"\npaired series (present at every lag): {r['series_id'].nunique()}")
    base = r[r["lag"] == 0].set_index("series_id")
    eps = 1e-6
    ll = lambda y, p: -(y * np.log(np.clip(p, eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - p, eps, 1 - eps)))
    for L, d in r.groupby("lag"):
        d = d.set_index("series_id").loc[base.index]
        diff = ll(d["a_win"], d["p_series"]) - ll(base["a_win"], base["p_series"])
        se = diff.std() / np.sqrt(len(diff))
        print(f"lag {L}d: {scores(d['a_win'], d['p_series'])}  extra log loss vs fresh {diff.mean():+.4f} "
              f"(se {se:.4f}); mean |p - p_fresh| {np.abs(d['p_series'] - base['p_series']).mean():.4f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["staleness", "report"])
    ap.add_argument("--start", default="2026-07-01")
    ap.add_argument("--days", type=int, default=31)
    a = ap.parse_args(argv)
    if a.what == "staleness":
        staleness(a.start, a.days)
    else:
        report(pd.read_parquet(PROC / f"staleness_{a.start}_{a.days}d.parquet"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
