"""How long does each source take to have a finished match? Measurement only (user, 2026-12-24; part R3).

Called after every run of the update watcher (10 minutes). For each finished match on the Leaguepedia schedule it notes when each source
first had it: `schedule` (a winner on the schedule), `scoreboard` (all games in full on Leaguepedia), `oe` (all games in OE's files).
The scoreboard and OE times are those of our own downloads, so they are at most one download late. -> data/status/source_lag.json

    python -m lolbot.source_lag          # table of the delays so far
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from lolbot.fsio import write_json

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "data" / "status" / "source_lag.json"
SOURCES = ("schedule", "scoreboard", "oe")


def note(state: dict, sched: pd.DataFrame, sb: pd.DataFrame, in_oe: set[str], now: pd.Timestamp, covered) -> int:
    """sb: full scoreboard games (GameId, MatchId, DateTime_UTC, Gamelength_Number); in_oe: their GameIds that OE has. A match that already
    had a source at the first sight is stored with None there: the delay isn't known."""
    from lolbot.freshguard import finished
    new, ts = 0, now.isoformat()
    by = {k: d for k, d in sb.groupby("MatchId")}
    f = finished(sched, now)
    for r in f.itertuples(index=False):
        if not isinstance(r.MatchId, str) or not covered(r.tournament):
            continue
        d = by.get(r.MatchId)
        n = len(d) if d is not None else 0
        got = {"schedule": True, "scoreboard": n >= r.n > 0, "oe": n > 0 and n >= r.n and set(d["GameId"]) <= in_oe}
        e = state.get(r.MatchId)
        if e is None:
            fresh = now - r.start < pd.Timedelta(hours=12) and bool(state)
            e = state[r.MatchId] = {"start": r.start.isoformat(), "tournament": r.tournament, "end": None, "seen": {s: (ts if fresh else None) for s in SOURCES if got[s]}}
            new += 1
        for s in SOURCES:
            if got[s] and s not in e["seen"]:
                e["seen"][s] = ts
        if e["end"] is None and got["scoreboard"]:
            i = d["DateTime_UTC"].idxmax()
            e["end"] = (d.loc[i, "DateTime_UTC"] + pd.Timedelta(minutes=float(d.loc[i, "Gamelength_Number"]))).isoformat()
    return new


def run(now: pd.Timestamp | None = None) -> str:
    from lolbot import lp_bridge as B
    from lolbot.freshguard import covered_fn
    now = now or pd.Timestamp.now(tz="UTC").floor("s")
    state = json.loads(STORE.read_text(encoding="utf-8")) if STORE.exists() else {}
    sched = pd.read_parquet(B.LP / "schedule_recent.parquet")
    lim = now - pd.Timedelta(days=14)
    g = pd.read_parquet(B.LP / "sb_games.parquet", filters=[("DateTime_UTC", ">=", lim)])
    p = pd.read_parquet(B.LP / "sb_players.parquet", columns=["GameId", "Champion"], filters=[("DateTime_UTC", ">=", lim)])
    g = g[g["GameId"].isin(p[p["Champion"].notna()].groupby("GameId").size().loc[lambda x: x >= 10].index) & g["Gamelength_Number"].notna()]
    in_oe: set[str] = set()
    if len(g):
        g = g.assign(champ_key=[B._champ_key((str(a) + "," + str(b)).split(",")) for a, b in zip(g["Team1Picks"], g["Team2Picks"])])
        x = pd.read_parquet(B.PROC / "player_games.parquet", columns=["gameid", "date", "champion"], filters=[("date", ">=", lim)])
        x = x[~x["gameid"].str.startswith("lp:")]
        if len(x):
            in_oe = set(B.match_games(g, x.groupby("gameid").agg(date=("date", "first"), champ_key=("champion", B._champ_key)).reset_index())["GameId"])
    new = note(state, sched, g, in_oe, now, covered_fn())
    write_json(state, STORE, indent=0)
    return f"source delays: {len(state)} matches followed, {new} new"


def table() -> str:
    state = json.loads(STORE.read_text(encoding="utf-8")) if STORE.exists() else {}
    rows = [{s: (pd.Timestamp(e["seen"][s]) - pd.Timestamp(e["end"])).total_seconds() / 3600 for s in SOURCES if e["seen"].get(s) and e["end"]} for e in state.values()]
    d = pd.DataFrame(rows, columns=list(SOURCES))
    return f"hours after the end of the match, {len(d)} matches\n" + d.describe(percentiles=[.5, .9]).loc[["count", "50%", "90%", "max"]].round(1).to_string()


if __name__ == "__main__":
    print(table())
    sys.exit(0)
