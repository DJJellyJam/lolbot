"""One key per team: OE lists a new team by its bare name until it has an ID, so the model sees two teams with half a history each and the
freshness guard looks for a match under the wrong one.

Rule (user, 2026-12-24). A bare name is a CANDIDATE for an OE ID when that ID's team has exactly the same name (after normalising), is the
only such ID within 180 days, and the two never met. It is JOINED only if
  - the two share at least 3 players (the same player ID, or the same name once the team's tag is taken off: OE writes "GOB Brokk" before
    the player has an ID and "Brokk" after), or
  - they share at least one, and every starter of the ID's first match who is new to the team is listed as joining it on Leaguepedia.
Only the games since the name's last break of more than 180 days count and are joined: older ones may be another team with the same name.
All others stay separate and are listed for the user. Names last used before 2026 are left as they are. IDs are never joined to each other.
Every join is logged once: logs/team_joins.log; the present state: data/status/team_joins.json.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STATE, LOG = ROOT / "data" / "status" / "team_joins.json", ROOT / "logs" / "team_joins.log"
GAP = pd.Timedelta(days=180)
SINCE = pd.Timestamp("2026-01-01", tz="UTC")
MIN_SHARED = 3
APPROVED: dict[str, str] = {}  # {"name:X": "oe:team:..."} pairs the user has approved by hand


def joined(d: pd.DataFrame) -> dict[str, str]:
    """The candidates: {"name:X": "oe:team:..."}. d: team_key, teamname, date, opp_key (one row per team and game)."""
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


def _people(p: pd.DataFrame) -> dict[str, str]:
    """{player key: name in lower case without the team's tag}. p: the rows of both versions of the team. A tag is a first word that at
    least two of its players have."""
    n = {k: " ".join(str(v).lower().split()) for k, v in zip(p["player_key"], p["playername"]) if isinstance(v, str)}
    first = Counter(v.split()[0] for v in set(n.values()) if " " in v)
    return {k: v.split(" ", 1)[1] if " " in v and first[v.split()[0]] >= 2 else v for k, v in n.items()}


def stint(dates: pd.Series) -> pd.Timestamp:
    """Start of the last unbroken stretch of games (no break of more than GAP)."""
    d = dates.drop_duplicates().sort_values()
    return d[(d.diff() > GAP) | (d == d.iloc[0])].iloc[-1]


def evidence(a: str, b: str, tg: pd.DataFrame, pg: pd.DataFrame, moves: pd.DataFrame | None) -> dict:
    """What speaks for `a` (bare name) and `b` (ID) being one team, and the decision."""
    from lolbot.lineups import _base
    from lolbot.matching import norm
    x, y = tg[tg["team_key"] == a], tg[tg["team_key"] == b]
    since = stint(x["date"])
    x = x[x["date"] >= since]
    p, q = pg[(pg["team_key"] == a) & (pg["date"] >= since)], pg[pg["team_key"] == b]
    n = _people(pd.concat([p, q]))
    P, Q = ({k: n[k] for k in d["player_key"].unique() if k in n} for d in (p, q))
    shared = {v for k, v in Q.items() if k in P or v in set(P.values())}
    f = q[q["gameid"] == q.sort_values("date")["gameid"].iloc[0]]
    new = {n.get(k, k) for k in f["player_key"]} - shared
    listed: set[str] = set()
    if moves is not None and len(moves):
        m = moves[(moves["direction"].str.lower() == "join") & moves["team"].map(norm).eq(norm(y["teamname"].iloc[-1])) & (moves["date"] >= x["date"].min() - GAP) & (moves["date"] <= f["date"].min() + pd.Timedelta(days=2))]
        listed = {_base(v) for v in m["player"]}
    explained = bool(shared) and all(_base(v) in listed for v in new)
    why = f"{len(shared)} shared players" if len(shared) >= MIN_SHARED else f"{len(shared)} shared players, every new starter is listed as joining" if explained else "approved by the user" if APPROVED.get(a) == b else ""
    span = lambda t: f"{t['gameid'].nunique()} games {t['date'].min():%Y-%m-%d} to {t['date'].max():%Y-%m-%d}"
    return {"name": a, "id": b, "id_name": str(y["teamname"].iloc[-1]), "games_name": span(x), "games_id": span(y), "since": since.isoformat(), "shared": sorted(shared), "join": bool(why), "why": why or f"only {len(shared)} shared players and no clear roster move"}


def decide(tg: pd.DataFrame, pg: pd.DataFrame, moves: pd.DataFrame | None = None) -> list[dict]:
    t = tg[~tg["gameid"].str.startswith("lp:")]
    s = t[t["team_key"].str.startswith("name:")].groupby("team_key")["date"].agg(stint)
    t = t[(t["date"] >= SINCE - 2 * GAP) & (t["date"] >= t["team_key"].map(s).fillna(t["date"]))]
    o = t[["gameid", "side", "team_key"]].assign(side=t["side"].map({"Blue": "Red", "Red": "Blue"})).rename(columns={"team_key": "opp_key"})
    d = t.merge(o, on=["gameid", "side"])
    last = d.groupby("team_key")["date"].max()
    c = {k: v for k, v in sorted(joined(d).items()) if last[k] >= SINCE}
    p = pg[pg["team_key"].isin(set(c) | set(c.values())) & pg["gameid"].isin(t["gameid"])]
    return [evidence(k, v, t, p, moves) for k, v in c.items()]


def apply(tg: pd.DataFrame, pg: pd.DataFrame, moves: pd.DataFrame | None = None, log: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Both tables with the joined names under the team's ID (stand-in rows included)."""
    e = decide(tg, pg, moves)
    for x in e:
        if x["join"]:
            s = pd.Timestamp(x["since"])
            tg, pg = (d.assign(team_key=d["team_key"].mask((d["team_key"] == x["name"]) & (d["date"] >= s), x["id"])) for d in (tg, pg))
    if log:
        _log(e)
    return tg, pg, e


def joins() -> dict[str, str]:
    """The joins in force: {"name:X": "oe:team:..."}."""
    from lolbot.data import JOIN_NAMES
    try:
        return {x["name"]: x["id"] for x in json.loads(STATE.read_text(encoding="utf-8")) if x["join"]} if JOIN_NAMES else {}
    except (OSError, ValueError):
        return {}


KEPT_SEPARATE = {"name:Ground Zero Academy"}  # decided by the user, 2026-12-24


def open_cases() -> list[str]:
    """Candidates the rule doesn't join and the user hasn't decided on, for the daily status."""
    try:
        return [f"{x['name'][5:]}: {x['why']}" for x in json.loads(STATE.read_text(encoding="utf-8")) if not x["join"] and x["name"] not in KEPT_SEPARATE]
    except (OSError, ValueError):
        return []


def _log(e: list[dict]) -> None:
    from lolbot.fsio import write_json
    try:
        old = {(x["name"], x["id"], x["join"]) for x in json.loads(STATE.read_text(encoding="utf-8"))}
    except (OSError, ValueError):
        old = set()
    now = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    new = [x for x in e if (x["name"], x["id"], x["join"]) not in old]
    if new:
        LOG.parent.mkdir(exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            for x in new:
                f.write(f"{now} {'JOINED' if x['join'] else 'LEFT SEPARATE, for the user to decide'}: {x['name']} ({x['games_name']}) and {x['id']} {x['id_name']} ({x['games_id']}): {x['why']}; {', '.join(x['shared'])}\n")
    STATE.parent.mkdir(parents=True, exist_ok=True)
    write_json(e, STATE, indent=1)
    print(f"  team names joined to their OE ID: {sum(x['join'] for x in e)}; left separate: {[x['name'][5:] for x in e if not x['join']]}")
