"""Per-team freshness: is every finished match of a team in the model's data?

The old guard compared Leaguepedia with the newest game in the whole data set, so one league's
newer game hid another team's missing match. Here each finished match on the Leaguepedia schedule is
looked up by team and time: the team needs at least as many games against that opponent (within
12 h) as the match's score says were played.

    missing(sched, games, name_key, now) -> DataFrame of finished matches not (fully) in `games`

Used by live.picks (guard) and by lolbot.watch (when to run an extra update). Forfeited and annulled
matches have no games to wait for and are ignored.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WINDOW_H = 12          # schedule time vs real start; delays of a few hours are common
UNCOVERED_DAYS = 4     # competitions OE never has: the model can't ever get these games (guard 5)


def _num(x) -> int:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return 0


def _flag(x) -> bool:
    return str(x).strip().lower() not in ("", "0", "none", "nan", "false", "no", "<na>")


def finished(sched: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Matches with a winner (or a drawn Bo2's full score) that started before `now` and were played."""
    s = sched[sched["start"].notna() & (sched["start"] < now)].copy()
    s["n"] = [_num(a) + _num(b) for a, b in zip(s["Team1Score"], s["Team2Score"])]
    won = s["Winner"].map(_flag)
    drawn = np.array([_num(b) == 2 and n == 2 for b, n in zip(s["BestOf"], s["n"])], dtype=bool)
    s = s[won.to_numpy(bool) | drawn]
    for c in ("FF", "IsNullified"):
        if c in s:
            s = s[~s[c].map(_flag).to_numpy(bool)]
    return s


def missing(sched: pd.DataFrame, games: pd.DataFrame, name_key, now: pd.Timestamp, covered=None) -> pd.DataFrame:
    """Finished matches not fully in `games`, with k1 / k2 = the teams' keys (None: name not known).
    name_key(name) -> team key; covered(tournament) -> is it a competition the data ever gets."""
    f = finished(sched, now)
    cache: dict = {}
    key = lambda n: cache.setdefault(n, name_key(n) if isinstance(n, str) else None)
    f = f.assign(k1=[key(n) for n in f["Team1"]], k2=[key(n) for n in f["Team2"]])
    f["covered"] = [True if covered is None else bool(covered(t)) for t in f["tournament"]]
    f = f[(f["k1"].notna() | f["k2"].notna())
          & (f["covered"] | (f["start"] > now - pd.Timedelta(days=UNCOVERED_DAYS)))]
    if f.empty:
        return f.assign(have=pd.Series(dtype=int))
    w = pd.Timedelta(hours=WINDOW_H)
    g = games[games["date"] >= f["start"].min() - w][["date", "blue_key", "red_key"]]
    t = pd.concat([g.set_axis(["date", "team", "opp"], axis=1), g[["date", "red_key", "blue_key"]].set_axis(["date", "team", "opp"], axis=1)])
    by = {k: d for k, d in t.groupby("team")}

    def played(team, opp, start):
        d = by.get(team)
        if d is None:
            return 0
        d = d[(d["date"] - start).abs() <= w]
        return len(d) if opp is None else int((d["opp"] == opp).sum())

    # Two matches of one pair within the window (double headers) need the sum of their games. An opponent
    # whose name isn't known: all the team's games in the window must cover all its matches there.
    need, got = [], []
    name = lambda k: k if isinstance(k, str) else None  # pandas turns None into NaN, which is "true"
    for r in f.itertuples(index=False):
        a, b = (name(r.k1), name(r.k2)) if name(r.k1) else (name(r.k2), None)
        same = f[(f["start"] - r.start).abs() <= w]
        same = same[[{x, y} == {a, b} if b else a in (x, y) for x, y in zip(same["k1"], same["k2"])]]
        need.append(int(same["n"].clip(lower=1).sum()))
        got.append(played(a, b, r.start))
    f["need"], f["have"] = need, got
    return f[f["have"] < f["need"]]


def bridge_names() -> dict:
    """Leaguepedia team name -> OE team key, learned from games both sources have. A bare name joined to its OE ID since the map was built
    (it is rebuilt once a day) is followed to the ID."""
    from lolbot.team_ids import joins
    p, j = ROOT / "data" / "leaguepedia" / "bridge_maps.json", joins()
    return {n: j.get(k, k) for n, k in json.loads(p.read_text(encoding="utf-8")).get("team", {}).items()} if p.exists() else {}


def covered_fn():
    from lolbot.lp_bridge import _league_token, league_map
    p = ROOT / "data" / "leaguepedia" / "bridge_maps.json"
    lm = set(league_map(json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}))
    return lambda t: _league_token(t) in lm
