"""One key per team: OE lists a new team by its bare name until it has an ID, so the model sees two teams with half a history each and the
freshness guard looks for a match under the wrong one (15 of 438 teams in 2026).

    joined(d) -> {"name:X": "oe:team:..."}      d: team_key, teamname, date, opp_key (one row per team and game)

A bare name is joined to an OE ID only when that ID's team has exactly the same name (after normalising), it is the only such ID within 180
days, and the two never met. IDs are never joined to each other.
"""
from __future__ import annotations

import pandas as pd

GAP = pd.Timedelta(days=180)


def joined(d: pd.DataFrame) -> dict[str, str]:
    from lolbot.matching import norm
    bare = d["team_key"].str.startswith("name:")
    names = {x: norm(x) for x in d["teamname"].dropna().unique()}
    want = {names[x] for x in d.loc[bare, "teamname"].dropna().unique()}
    d = d.assign(n=d["teamname"].map(names), bare=bare)
    d = d[d["n"].isin(want) & (d["n"].str.len() >= 2) & ~d["team_key"].str.startswith("unknown:")]
    met = {frozenset(x) for x in zip(d["team_key"], d["opp_key"])}
    s = d.groupby(["n", "team_key", "bare"])["date"].agg(["min", "max"]).reset_index()
    out = {}
    for _, g in s.groupby("n"):
        for a in g[g["bare"]].itertuples():
            b = g[~g["bare"] & (g["min"] - a.max <= GAP) & (a.min - g["max"] <= GAP)]
            if len(b) == 1 and frozenset((a.team_key, b["team_key"].iloc[0])) not in met:
                out[a.team_key] = b["team_key"].iloc[0]
    return out
