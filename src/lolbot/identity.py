"""2027 team identity check: which OE team (history) does each 2027 team continue?

For every team in Leaguepedia's 2027 tournament rosters, plus every team with a roster
move since --since, the current 5-player roster is rebuilt from Leaguepedia (tournament
roster links, else Join/Leave history), each player is mapped to an OE player by name, and
the team is matched to OE teams two ways:

  by name    the live name matcher (lolbot.live.map_team) over teams active in 2026
  by roster  the OE team whose last 2026 lineup shares the most players

Status: same (both agree), renamed (roster continuity >= 3 but the name points elsewhere
or nowhere), new (no OE team; rated from its players' histories), unknown (neither).
Output: data/leaguepedia/team_identity_2027.csv and team_aliases.json (Leaguepedia name ->
OE team key, used by lolbot.live to map market names before a team's first OE game).

    python -m lolbot.identity [--since 2026-10-01]
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from lolbot.lineups import LP_ROLE, POS, _base
from lolbot.matching import norm, set_token_df, sim

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
LP = ROOT / "data" / "leaguepedia"
MAIN_2027 = ["LCK/2027 Season/Cup", "LPL/2027 Season/League Cup", "LEC/2027 Season/Winter Season",
             "LCS/2027 Season/Lock-In", "CBLOL/2027 Season/Cup"]


def current_rosters(rc: pd.DataFrame, since: str) -> dict[str, dict[str, str]]:
    """Leaguepedia team -> {position: player base name} from the latest Join/Leave per
    (team, player), for teams with a move since `since`."""
    rc = rc[rc["role"].fillna("").str.lower().isin(LP_ROLE)].copy()
    rc["pos"] = rc["role"].str.lower().map(LP_ROLE)
    rc["base"] = rc["player"].map(_base)
    starter = ~rc["role_modifier"].fillna("").str.lower().str.contains("sub|trainee|stand", regex=True)
    active = rc.groupby("team")["date"].max()
    teams = active[active >= pd.Timestamp(since, tz="UTC")].index
    last = rc[rc["team"].isin(teams)].sort_values("date").groupby(["team", "base"]).tail(1)
    on = last[(last["direction"].str.lower() == "join") & starter.reindex(last.index, fill_value=True)]
    out = {}
    for team, d in on.sort_values("date").groupby("team"):
        out[team] = {r.pos: r.base for r in d.itertuples(index=False)}  # latest join per position wins
    return out


def run(since: str) -> pd.DataFrame:
    from lolbot.live import map_team, team_index
    pg = pd.read_parquet(PROC / "player_games.parquet", columns=["gameid", "date", "player_key", "playername",
                                                                  "team_key", "teamname", "position", "league"])
    tg = pd.read_parquet(PROC / "team_games.parquet", columns=["team_key", "teamname", "date", "league"])
    asof = pg["date"].max()
    recent = pg[pg["date"] >= asof - pd.Timedelta(days=365)].copy()
    recent["base"] = recent["playername"].map(_base)
    # OE player base name -> most recent player_key (and their team)
    pl = recent.sort_values("date").drop_duplicates("base", keep="last").set_index("base")
    # each OE team's last lineup in 2026
    last_game = recent.sort_values("date").groupby("team_key")["gameid"].last()
    lu = recent[recent["gameid"].isin(set(last_game.values))]
    lu = lu[lu.set_index(["team_key", "gameid"]).index.isin(list(last_game.items()))]
    team_lineup = lu.groupby("team_key")["player_key"].agg(set).to_dict()
    team_name = tg.sort_values("date").groupby("team_key")["teamname"].last().to_dict()
    team_league = tg.sort_values("date").groupby("team_key")["league"].last().to_dict()
    idx = team_index(tg, asof + pd.Timedelta(days=1), days=365)

    rosters: dict[str, dict] = {}
    tr = pd.read_parquet(LP / "tournament_rosters_2027.parquet") if (LP / "tournament_rosters_2027.parquet").exists() else pd.DataFrame()
    src = {}
    for r in tr[tr["OverviewPage"].isin(MAIN_2027)].itertuples(index=False):
        names = [x for x in str(r.RosterLinks or "").split(";;") if x]
        roles = [x for x in str(r.Roles or "").split(";;") if x]
        ro = {}
        for n, ro_ in zip(names, roles):
            p = LP_ROLE.get(ro_.lower())
            if p and p not in ro:
                ro[p] = _base(n)
        rosters[r.Team] = ro
        src[r.Team] = r.OverviewPage
    rc = pd.read_parquet(LP / "roster_changes.parquet")
    for team, ro in current_rosters(rc, since).items():
        if not rosters.get(team):
            rosters[team] = ro
            src.setdefault(team, "roster moves")

    out = []
    for team, ro in sorted(rosters.items()):
        pkeys = {pos: (pl.loc[b, "player_key"] if b in pl.index else None) for pos, b in ro.items()}
        known = {k for k in pkeys.values() if k is not None}
        name_key, name_score = map_team(team, idx)
        overlap = sorted(((len(known & s), k) for k, s in team_lineup.items() if known & s), reverse=True)
        roster_key, n_ov = (overlap[0][1], overlap[0][0]) if overlap else (None, 0)
        same_ov = len(known & team_lineup.get(name_key, set())) if name_key else 0
        if name_key and name_score >= 0.9:
            # A confident name match keeps the team's history; turnover is handled by the
            # player ratings (80% of strength) but team form features carry over as-is.
            key = name_key
            if len(ro) >= 4 and same_ov <= 1:
                status = "same name, rebuilt roster"
            elif not ro:
                status = "same (no 2027 roster listed yet)"
            else:
                status = "same"
        elif roster_key and n_ov >= 3:
            status, key = "renamed (roster continuity)", roster_key
        elif name_key:
            status, key = "weak name match - check", name_key
        elif ro and len(known) > 0:
            status, key = "new team (players have history)", None
        elif ro:
            status, key = "new team (no player history)", None
        else:
            status, key = "unknown (no roster yet)", None
        out.append({"team": team, "source": src.get(team), "roster": ";".join(f"{p}:{ro.get(p, '?')}" for p in POS),
                    "players_known": len(known), "players_listed": len(ro),
                    "name_match": team_name.get(name_key), "name_score": round(name_score, 2),
                    "roster_match": team_name.get(roster_key), "roster_overlap": n_ov, "overlap_with_name_match": same_ov,
                    "status": status, "oe_team_key": key, "oe_league": team_league.get(key)})
    df = pd.DataFrame(out)
    df.to_csv(LP / "team_identity_2027.csv", index=False)
    aliases = {r.team: r.oe_team_key for r in df.itertuples(index=False)
               if r.oe_team_key and r.status.startswith(("same", "renamed"))}
    (LP / "team_aliases.json").write_text(json.dumps(aliases, indent=1), encoding="utf-8")
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="2026-10-01")
    a = ap.parse_args(argv)
    df = run(a.since)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(df["status"].value_counts().to_string())
    main_ = df[df["source"].isin(MAIN_2027)]
    print(f"\nmain 2027 leagues ({len(main_)} teams):")
    print(main_[["source", "team", "status", "name_match", "overlap_with_name_match", "roster_match", "roster_overlap", "players_known",
                 "players_listed"]].sort_values(["source", "team"]).to_string(index=False))
    odd = df[~df["source"].isin(MAIN_2027) & ~df["status"].str.startswith("same")]
    print(f"\nother teams with roster moves since the cutoff, not a plain continuation ({len(odd)}):")
    print(odd[["team", "status", "name_match", "roster_match", "roster_overlap", "players_known",
               "players_listed"]].head(60).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
