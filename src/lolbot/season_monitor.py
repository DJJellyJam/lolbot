"""Season-change monitor: does this January's play differ from last year's? (research log, part M)

    python -m lolbot.season_monitor [--year 2027]     # run after January 31; also in February for a later look

Compares games from January 1 with the same leagues in the previous calendar year. Reports only; which
adjustments are allowed was fixed before validation (research log, part M).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lolbot.evaluate import MAJOR_LEAGUES

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
SIZE = {"length_min": 1.0, "kills_per_min": 0.05, "blue_win": 0.03, "gold15_wins": 0.03, "bo3_decider": 0.05}  # kills: relative
MIN_NOW, MIN_PREV, Z = 20, 50, 3.0


def game_table() -> pd.DataFrame:
    t = pd.read_parquet(PROC / "team_games.parquet", columns=["gameid", "date", "league", "side", "gamelength", "kills", "opp_kills", "result", "golddiffat15", "series_id"])
    b = t[(t["side"] == "Blue") & (t["gamelength"] > 600)].copy()
    b["length_min"] = b["gamelength"] / 60
    b["kills_per_min"] = (b["kills"] + b["opp_kills"]) / b["length_min"]
    b["blue_win"] = b["result"].astype(float)
    gd = b["golddiffat15"]
    b["gold15_wins"] = np.where(gd.isna() | (gd == 0), np.nan, (gd > 0) == (b["blue_win"] == 1))
    s = pd.read_parquet(PROC / "series.parquet")
    s = s[(s["best_of"] == 3) & (s["wins_a"].clip(0) + s["wins_b"].clip(0)).isin([2, 3])]
    dec = (s["wins_a"] + s["wins_b"] == 3).astype(float).set_axis(s["series_id"])
    first = ~b.sort_values("date").duplicated("series_id")
    b["bo3_decider"] = np.where(first.reindex(b.index), b["series_id"].map(dec), np.nan)
    return b


def shifts(b: pd.DataFrame, year: int, until: str = "01-31") -> pd.DataFrame:
    """One row per statistic and group: previous mean, this year's difference, z, shift yes/no."""
    a0, a1 = pd.Timestamp(f"{year}-01-01", tz="UTC"), pd.Timestamp(f"{year}-{until}", tz="UTC") + pd.Timedelta(days=1)
    p0 = pd.Timestamp(f"{year - 1}-01-01", tz="UTC")
    now, prev = b[(b["date"] >= a0) & (b["date"] < a1)], b[(b["date"] >= p0) & (b["date"] < a0)]
    out = []
    for grp, f in (("all", None), ("major", True), ("minor", False)):
        n1, p1 = (x if f is None else x[x["league"].isin(MAJOR_LEAGUES) == f] for x in (now, prev))
        for c in SIZE:
            D, V, W, P = [], [], [], []
            for lg, d in n1[n1[c].notna()].groupby("league"):
                q = p1[(p1["league"] == lg) & p1[c].notna()]
                if len(d) < (MIN_NOW if c != "bo3_decider" else 10) or len(q) < (MIN_PREV if c != "bo3_decider" else 25):
                    continue
                var = lambda x: x.groupby("series_id")[c].mean().var(ddof=1) / x["series_id"].nunique()
                D.append(d[c].mean() - q[c].mean()); P.append(q[c].mean()); W.append(len(d)); V.append(var(d) + var(q))
            if not D:
                continue
            w = np.array(W) / sum(W); diff, se = float(w @ D), float(np.sqrt((w**2) @ V)); base = float(w @ P)
            size = abs(diff / base) if c == "kills_per_min" else abs(diff)
            out.append(dict(year=year, group=grp, stat=c, leagues=len(D), games=sum(W), before=base, change=diff, z=diff / se, shift=bool(abs(diff / se) > Z and size >= SIZE[c])))
    return pd.DataFrame(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=pd.Timestamp.now().year)
    ap.add_argument("--until", default="01-31", help="MM-DD, last day included")
    a = ap.parse_args(argv)
    r = shifts(game_table(), a.year, a.until)
    if r.empty:
        print(f"no league has {MIN_NOW} games in {a.year} yet")
        return 0
    print(r.round(3).to_string(index=False))
    n = int(r[(r["group"] == "all")]["shift"].sum())
    print(f"pooled shifts: {n} of {len(SIZE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
