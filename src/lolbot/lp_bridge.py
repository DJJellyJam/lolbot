"""Leaguepedia bridge: recent games from Leaguepedia in Oracle's Elixir format.

OE is updated about daily and needs a download; Leaguepedia's Cargo tables usually have
a game's scoreboard within hours. This module turns Leaguepedia games that OE does not
have yet into OE-format rows (12 per game), so the normal pipeline (lolbot.data ->
ratings -> features -> live) can use them until OE catches up.

  ScoreboardGames    teams, winner, start time, length, kills, gold, objectives, picks/bans
  ScoreboardPlayers  per player: team, side (1 = blue), role, champion, K/D/A, gold, CS,
                     damage to champions, vision score

Leaguepedia has no gold/XP/CS differences at 10/15/20 minutes, no first-objective flags
and no ward stats; those columns stay empty (the form features skip missing values).

Identity: a Leaguepedia game is matched to an OE game when the ten picked champions are
the same and the starts are within 3 hours. Matched games give the maps from Leaguepedia
team / player names to OE ids, from tournament pages to OE league codes, and a linear
calibration of "earned gold per minute" (Leaguepedia has total gold only). Only maps from
games before the bridge window are used.

Files (data/leaguepedia/):
  sb_games.parquet, sb_players.parquet   cached scoreboards (incremental)
  bridge_maps.json                       name -> OE id maps and calibrations
  bridge_raw.parquet                     OE-format rows for games OE does not have yet

    python -m lolbot.lp_bridge fetch --since 2026-12-01 [--until ...]
    python -m lolbot.lp_bridge maps --before 2026-12-01
    python -m lolbot.lp_bridge rows           # games after the last OE game, not in OE
    python -m lolbot.lp_bridge names --since 2027-01-01 --until 2027-02-01   # name check
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lolbot.fsio import write_parquet
from lolbot.leaguepedia import cargo

ROOT = Path(__file__).resolve().parents[2]
LP = ROOT / "data" / "leaguepedia"
PROC = ROOT / "data" / "processed"

GAME_FIELDS = ("GameId,MatchId,Tournament,OverviewPage,Team1,Team2,WinTeam,DateTime_UTC,"
               "Gamelength_Number,Team1Kills,Team2Kills,Team1Gold,Team2Gold,Team1Dragons,"
               "Team2Dragons,Team1Barons,Team2Barons,Team1Towers,Team2Towers,Team1RiftHeralds,"
               "Team2RiftHeralds,Team1VoidGrubs,Team2VoidGrubs,Team1Inhibitors,Team2Inhibitors,"
               "Team1Bans,Team2Bans,Team1Picks,Team2Picks,Patch,N_GameInMatch,Winner")
PLAYER_FIELDS = ("GameId,Link,Name,Team,Side,Role,Champion,Kills,Deaths,Assists,Gold,CS,"
                 "DamageToChampions,VisionScore,PlayerWin,DateTime_UTC")
ROLE = {"Top": "top", "Jungle": "jng", "Mid": "mid", "Bot": "bot", "Support": "sup"}
MATCH_HOURS = 3
PATCH_GAP = 10.0  # Leaguepedia patch minus OE patch (all 9,995 shared games of 2026)

# Leaguepedia tournament token -> OE league, for competitions OE covers. The learned map
# (champion-matched games) only knows a competition once OE has published some of its games,
# so a yearly event (Worlds, MSI, First Stand, KeSPA Cup...) was skipped in its first days
# and its teams then tripped the live freshness guard. This fixed table (learned from all
# 2026 games, 2026-12-21) is the fallback; the learned map wins where both exist.
# "provisional": a 2027 page name OE has not used yet; replace once OE publishes it.
KNOWN_LEAGUES = {
    "lpl": "LPL", "lck": "LCK", "lec": "LEC", "lcs": "LCS", "lcp": "LCP", "pcs": "PCS", "vcs": "VCS",
    "cblol": "CBLOL", "ljl": "LJL", "lck cl": "LCKC", "lck academy series": "LAS", "ldl": "LDL",
    "emea masters": "EM", "arabian league": "AL", "prime league 1st division": "PRM", "lfl": "LFL",
    "north american challengers league": "NACL", "hellenic legends league": "HLL",
    "circuito desafiante": "CD", "road of legends": "ROL", "asia masters": "AM", "tcl": "TCL",
    "nlc": "NLC", "les": "LES", "hitpoint 2nd division challengers": "HC", "hitpoint masters": "HM",
    "hitpoint winter": "HW", "liga regional sur": "LRS", "liga regional norte": "LRN",
    "lplol": "LPLOL", "nexus league": "NL", "lit": "LIT", "esports balkan league": "EBL",
    "rift legends": "RL",
    # international and one-off events (yearly)
    "season world championship": "WLDs", "mid-season invitational": "MSI", "first stand": "FST",
    "esports world cup": "EWC", "lol kespa cup": "KeSPA Cup", "demacia cup": "DCup",
    "demacia cup global invitational": "DCGI", "world star challengers invitational": "WSCI",
    "americas cup": "AC", "comedy central winter snowdown": "CCWS", "asian games": "ASI",
    "circuito tormenta": "CT",
    # provisional 2027 page names (same competition, new page title)
    "first stand: all in": "FST", "ljl elite": "LJL",
}


def league_map(maps: dict) -> dict:
    """Tournament token -> OE league: the fixed table, overridden by the learned map."""
    return {**KNOWN_LEAGUES, **maps.get("league", {})}


def _norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=[c for c in df.columns if c.endswith("__precision")])
    return df.rename(columns={c: c.replace(" ", "_") for c in df.columns})


def _save(name: str, df: pd.DataFrame, key: list[str]) -> None:
    if df.empty:
        return
    df = df.copy()
    df["DateTime_UTC"] = pd.to_datetime(df["DateTime_UTC"], utc=True, errors="coerce")
    f = LP / f"{name}.parquet"
    if f.exists():
        df = pd.concat([pd.read_parquet(f), df], ignore_index=True)
    df = df.drop_duplicates(key, keep="last").sort_values(["DateTime_UTC", "GameId"])
    write_parquet(df, f)


def fetch(since: str, until: str | None = None, chunk_days: int = 3) -> None:
    """Scoreboards in short date windows (deep offset paging is very slow on Cargo);
    each window is saved as soon as it is fetched, so an interrupted run keeps its work."""
    LP.mkdir(parents=True, exist_ok=True)
    t = pd.Timestamp(since, tz="UTC")
    end = pd.Timestamp(until, tz="UTC") if until else pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)
    while t < end:
        t2 = min(t + pd.Timedelta(days=chunk_days), end)
        w = f"DateTime_UTC >= '{t:%Y-%m-%d %H:%M:%S}' AND DateTime_UTC < '{t2:%Y-%m-%d %H:%M:%S}'"
        g = _norm_cols(pd.DataFrame(cargo("ScoreboardGames", GAME_FIELDS, where=w, order_by="DateTime_UTC,GameId")))
        p = _norm_cols(pd.DataFrame(cargo("ScoreboardPlayers", PLAYER_FIELDS, where=w,
                                          order_by="DateTime_UTC,GameId,Side,Role")))
        _save("sb_games", g, ["GameId"])
        _save("sb_players", p, ["GameId", "Side", "Role", "Link"])
        print(f"{t:%Y-%m-%d}..{t2:%Y-%m-%d}: {len(g)} games, {len(p)} player rows", flush=True)
        t = t2


# ----------------------------------------------------------------------------- matching

def _champ_key(champs) -> str:
    return "|".join(sorted(str(c).strip().lower() for c in champs if isinstance(c, str) and c.strip()))


def lp_games() -> pd.DataFrame:
    g = pd.read_parquet(LP / "sb_games.parquet")
    g["champ_key"] = [_champ_key((str(a) + "," + str(b)).split(",")) for a, b in zip(g["Team1Picks"], g["Team2Picks"])]
    return g


def oe_games() -> pd.DataFrame:
    """OE's own games. The stand-in rows of earlier runs are in the tables too and must not count as OE games: until
    2026-12-24 a stand-in game matched its own copy, so it dropped out at every second run, and stayed next to OE's
    version (counted twice) once OE had the game."""
    pg = pd.read_parquet(PROC / "player_games.parquet", columns=["gameid", "date", "champion"])
    pg = pg[~pg["gameid"].str.startswith("lp:")]
    ck = pg.groupby("gameid")["champion"].agg(_champ_key).rename("champ_key")
    gm = pd.read_parquet(PROC / "games.parquet")
    return gm[~gm["gameid"].str.startswith("lp:")].merge(ck, on="gameid", how="left")


def match_games(lg: pd.DataFrame, og: pd.DataFrame) -> pd.DataFrame:
    """LP GameId -> OE gameid where the 10 champions agree and starts are within 3 h."""
    a = lg[["GameId", "DateTime_UTC", "champ_key"]].dropna()
    a = a[a["champ_key"].str.count(r"\|") == 9]
    b = og[["gameid", "date", "champ_key"]].dropna()
    m = a.merge(b, on="champ_key")
    m = m[(m["DateTime_UTC"] - m["date"]).abs() <= pd.Timedelta(hours=MATCH_HOURS)]
    m = m.drop_duplicates("GameId", keep=False).drop_duplicates("gameid", keep=False)
    return m[["GameId", "gameid"]]


def same_match(lg: pd.DataFrame, og: pd.DataFrame, team: dict, hours: float = 12) -> pd.Series:
    """True for Leaguepedia games of which OE seems to have another version: a game with the same number between the same two teams within
    12 hours, although the champions or the start time don't agree."""
    pair = lambda a, b: [frozenset(x) for x in zip(a, b)]
    a = pd.DataFrame({"i": lg.index, "t": lg["DateTime_UTC"], "k": pair(lg["Team1"].map(team), lg["Team2"].map(team)), "n": pd.to_numeric(lg["N_GameInMatch"], errors="coerce")})
    b = pd.DataFrame({"d": og["date"], "k": pair(og["blue_key"], og["red_key"]), "n": pd.to_numeric(og["game"], errors="coerce")})
    ok = np.array([len(x) == 2 and all(isinstance(y, str) for y in x) for x in a["k"]], bool)  # an array: an empty list would drop the columns
    m = a[ok].merge(b, on=["k", "n"])
    return lg.index.to_series().isin(m.loc[(m["t"] - m["d"]).abs() <= pd.Timedelta(hours=hours), "i"])


def _league_token(overview: str) -> str:
    """'LCK/2026 Season/Rounds 1-2' -> 'lck'; '2026 Season World Championship/...' -> 'season world championship'."""
    s = str(overview).split("/")[0]
    s = re.sub(r"\b(19|20)\d\d\b", "", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def patch_number(s) -> float:
    """Leaguepedia patch label -> year.patch with two digits, as OE writes it: '14.1' and '26.01' are patch 1 of their year, '14.10' is patch 10,
    '25.S1.3' is patch 3 (labels used in 2024, 2026 and early 2025). nan for a blank."""
    m = re.fullmatch(r"\s*(\d+)\.(?:S\d+\.)?(\d{1,2})\s*", str(s), re.I)
    return round(int(m[1]) + int(m[2]) / 100, 2) if m else float("nan")


def patches(lg: pd.DataFrame) -> pd.Series:
    """Patch number of every game; a blank takes the last one seen before it in the same competition, else anywhere."""
    d = lg[["OverviewPage", "DateTime_UTC"]].assign(p=lg["Patch"].map(patch_number)).sort_values("DateTime_UTC", kind="stable")
    d["p"] = d["p"].fillna(d.groupby("OverviewPage")["p"].ffill()).ffill().bfill()
    return d["p"].reindex(lg.index)


def build_maps(before: str) -> dict:
    lg, og = lp_games(), oe_games()
    t0 = pd.Timestamp(before, tz="UTC")
    lg, og = lg[lg["DateTime_UTC"] < t0], og[og["date"] < t0]
    mt = match_games(lg, og)
    print(f"maps: {len(mt):,} Leaguepedia games matched to OE (before {before}) "
          f"out of {len(lg):,} Leaguepedia / {len(og):,} OE")
    x = mt.merge(lg, on="GameId").merge(og[["gameid", "league", "blue_key", "red_key", "blue_name", "red_name", "patch"]], on="gameid")
    # Leaguepedia numbers patches by year (26.24), OE by season (16.24): the usual gap over the newest shared games.
    gap = (x["Patch"].map(patch_number) - x["patch"]).round(2)[x["DateTime_UTC"].rank(ascending=False) <= 200].dropna()
    # Team1 is blue in Leaguepedia scoreboards; check against the champions in OE.
    team = pd.concat([x[["Team1", "blue_key"]].set_axis(["lp", "oe"], axis=1),
                      x[["Team2", "red_key"]].set_axis(["lp", "oe"], axis=1)])
    agree = team.groupby("lp")["oe"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    team_map = team.groupby("lp")["oe"].agg(lambda s: s.value_counts().index[0])
    league_map = (x.assign(tok=x["OverviewPage"].map(_league_token)).groupby("tok")["league"]
                  .agg(lambda s: s.value_counts().index[0]))
    # Players: same game, side and role.
    lp_p = pd.read_parquet(LP / "sb_players.parquet")
    lp_p = lp_p[lp_p["GameId"].isin(mt["GameId"])].merge(mt, on="GameId")
    lp_p["side"] = lp_p["Side"].map({"1": "Blue", "2": "Red", 1: "Blue", 2: "Red"})
    lp_p["position"] = lp_p["Role"].map(ROLE)
    oe_p = pd.read_parquet(PROC / "player_games.parquet",
                           columns=["gameid", "side", "position", "player_key", "earned gpm", "gamelength", "vspm", "cspm", "dpm"])
    pp = lp_p.merge(oe_p, on=["gameid", "side", "position"])
    player_map = pp.groupby("Link")["player_key"].agg(lambda s: s.value_counts().index[0])
    # Earned gold per minute from total gold per minute (OE excludes starting and passive gold).
    mins = pp["gamelength"] / 60
    gpm = pd.to_numeric(pp["Gold"], errors="coerce") / mins
    ok = gpm.notna() & pp["earned gpm"].notna()
    slope, icpt = np.polyfit(gpm[ok], pp.loc[ok, "earned gpm"], 1)
    chk = {}
    for lp_col, oe_col in (("VisionScore", "vspm"), ("CS", "cspm"), ("DamageToChampions", "dpm")):
        v = pd.to_numeric(pp[lp_col], errors="coerce") / mins
        k = v.notna() & pp[oe_col].notna()
        chk[oe_col] = {"corr": float(np.corrcoef(v[k], pp.loc[k, oe_col])[0, 1]),
                       "ratio": float((pp.loc[k, oe_col] / v[k].replace(0, np.nan)).median())}
    maps = {"before": before, "n_matched": int(len(mt)), "team": team_map.to_dict(),
            "team_agreement": float(agree.mean()), "league": league_map.to_dict(),
            "player": player_map.to_dict(), "earned_gpm": [float(slope), float(icpt)], "check": chk,
            "patch_gap": float(gap.mode().iloc[0]) if len(gap) else PATCH_GAP}
    print(f"  teams {len(team_map)}, players {len(player_map)}, league tokens {len(league_map)}; "
          f"team-map agreement {agree.mean():.1%}; earned gpm = {slope:.3f} * gold/min {icpt:+.1f}; "
          f"per-minute checks {json.dumps({k: {a: round(b, 3) for a, b in v.items()} for k, v in chk.items()})}")
    return maps


# ----------------------------------------------------------------------------- OE-format rows

def to_oe_rows(lg: pd.DataFrame, lp_p: pd.DataFrame, maps: dict, og: pd.DataFrame) -> pd.DataFrame:
    """OE-format rows (10 players + 2 team rows per game) for the given Leaguepedia games."""
    from lolbot.live import is_playoff_stage
    a, b = maps["earned_gpm"]
    tm, pm, lm = maps["team"], maps["player"], maps["league"]
    # Fallback league: the OE team's most recent league.
    last_league = {}
    for side in ("blue", "red"):
        s = og.sort_values("date")[[f"{side}_key", "league"]].dropna()
        last_league.update(dict(zip(s[f"{side}_key"], s["league"])))
    pl = lp_p.copy()
    pl["side"] = pl["Side"].astype(str).map({"1": "Blue", "2": "Red"})
    pl["position"] = pl["Role"].map(ROLE)
    for c in ("Kills", "Deaths", "Assists", "Gold", "CS", "DamageToChampions", "VisionScore"):
        pl[c] = pd.to_numeric(pl[c], errors="coerce")
    rows = []
    for g in lg.assign(pno=patches(lg)).itertuples(index=False):
        ps = pl[pl["GameId"] == g.GameId]
        if len(ps) != 10 or ps["position"].isna().any() or ps.duplicated(["side", "position"]).any():
            continue
        mins = float(g.Gamelength_Number) if pd.notna(g.Gamelength_Number) else np.nan
        if not mins or np.isnan(mins):
            continue
        t1, t2 = tm.get(g.Team1), tm.get(g.Team2)
        league = lm.get(_league_token(g.OverviewPage)) or last_league.get(t1) or last_league.get(t2) or str(g.OverviewPage).split("/")[0]
        win1 = str(g.Winner) == "1"
        gid = f"lp:{g.MatchId}_game_{int(g.N_GameInMatch) if pd.notna(g.N_GameInMatch) else 1}"
        base = {"gameid": gid, "datacompleteness": "leaguepedia", "league": league,
                "year": g.DateTime_UTC.year, "split": np.nan,
                "playoffs": int(is_playoff_stage(g.Tournament, g.MatchId)), "date": g.DateTime_UTC,
                "game": int(g.N_GameInMatch) if pd.notna(g.N_GameInMatch) else 1,
                "patch": round(g.pno - maps.get("patch_gap", PATCH_GAP), 2), "gamelength": mins * 60}
        team_tot = {}
        for side, n, opp in (("Blue", "1", "2"), ("Red", "2", "1")):
            sp = ps[ps["side"] == side]
            team_name = getattr(g, f"Team{n}")
            k = pd.to_numeric(getattr(g, f"Team{n}Kills"), errors="coerce")
            ok = pd.to_numeric(getattr(g, f"Team{opp}Kills"), errors="coerce")
            gold = sp["Gold"].sum()
            team_tot[side] = {"dmg": sp["DamageToChampions"].sum(), "egpm": a * gold / mins + 5 * b}
            num = lambda f, nn=n: pd.to_numeric(getattr(g, f"Team{nn}{f}"), errors="coerce")
            bans = str(getattr(g, f"Team{n}Bans")).split(",") + [None] * 5
            picks = str(getattr(g, f"Team{n}Picks")).split(",") + [None] * 5
            row = dict(base, side=side, position="team", playername=np.nan, playerid=np.nan,
                       teamname=team_name, teamid=tm.get(team_name, np.nan), champion=np.nan,
                       result=int(win1 == (n == "1")), kills=k, deaths=ok,
                       assists=sp["Assists"].sum(), teamkills=k, teamdeaths=ok,
                       dragons=num("Dragons"), opp_dragons=num("Dragons", opp),
                       heralds=num("RiftHeralds"), void_grubs=num("VoidGrubs"),
                       opp_void_grubs=num("VoidGrubs", opp), barons=num("Barons"),
                       opp_barons=num("Barons", opp), towers=num("Towers"), opp_towers=num("Towers", opp),
                       inhibitors=num("Inhibitors"), opp_inhibitors=num("Inhibitors", opp),
                       damagetochampions=team_tot[side]["dmg"], dpm=team_tot[side]["dmg"] / mins,
                       vspm=sp["VisionScore"].sum() / mins, cspm=sp["CS"].sum() / mins,
                       **{"earned gpm": team_tot[side]["egpm"], "team kpm": k / mins, "ckpm": (k + ok) / mins})
            for i in range(5):
                row[f"ban{i + 1}"] = bans[i].strip() if isinstance(bans[i], str) and bans[i].strip() else np.nan
                row[f"pick{i + 1}"] = picks[i].strip() if isinstance(picks[i], str) and picks[i].strip() else np.nan
            rows.append(row)
        for r in ps.itertuples(index=False):
            side = r.side
            n = "1" if side == "Blue" else "2"
            team_name = getattr(g, f"Team{n}")
            tk = pd.to_numeric(getattr(g, f"Team{n}Kills"), errors="coerce")
            egpm = a * r.Gold / mins + b
            rows.append(dict(base, side=side, position=r.position, playername=r.Name,
                             playerid=pm.get(r.Link, np.nan), teamname=team_name,
                             teamid=tm.get(team_name, np.nan), champion=r.Champion,
                             result=int(win1 == (n == "1")), kills=r.Kills, deaths=r.Deaths,
                             assists=r.Assists, teamkills=tk,
                             teamdeaths=pd.to_numeric(getattr(g, f"Team{'2' if n == '1' else '1'}Kills"), errors="coerce"),
                             damagetochampions=r.DamageToChampions, dpm=r.DamageToChampions / mins,
                             damageshare=r.DamageToChampions / team_tot[side]["dmg"] if team_tot[side]["dmg"] else np.nan,
                             vspm=r.VisionScore / mins, cspm=r.CS / mins,
                             **{"earned gpm": egpm,
                                "earnedgoldshare": egpm / team_tot[side]["egpm"] if team_tot[side]["egpm"] else np.nan}))
    out = pd.DataFrame(rows)
    if len(out):
        out["source_file"] = "leaguepedia"
    return out


def name_fallbacks(maps: dict, lg: pd.DataFrame, lp_p: pd.DataFrame, og: pd.DataFrame,
                   asof: pd.Timestamp) -> dict:
    """Map Leaguepedia teams / players that the champion-matched maps miss by name, using
    only OE games before `asof` (last 365 days): a team by normalized name (exact, else a
    unique similarity >= 0.9), a player by name within the mapped team, else by a name
    that is unique among OE players."""
    from lolbot.matching import norm, sim
    maps = {**maps, "team": dict(maps["team"]), "player": dict(maps["player"])}
    recent = og[(og["date"] < asof) & (og["date"] >= asof - pd.Timedelta(days=365))]
    names = pd.concat([recent[["blue_name", "blue_key"]].set_axis(["name", "key"], axis=1),
                       recent[["red_name", "red_key"]].set_axis(["name", "key"], axis=1)]).dropna()
    names["n"] = names["name"].map(norm)
    by_norm = names.groupby("n")["key"].agg(lambda s: s.value_counts().index[0])
    n_team = 0
    for t in pd.unique(pd.concat([lg["Team1"], lg["Team2"]]).dropna()):
        if t in maps["team"]:
            continue
        k = by_norm.get(norm(t))
        if k is None:
            nt = norm(t)
            sc = sorted(((sim(nt, nm), key) for nm, key in by_norm.items() if nm), reverse=True)[:2]
            if sc and sc[0][0] >= 0.9 and (len(sc) < 2 or sc[0][1] == sc[1][1] or sc[1][0] < 0.9):
                k = sc[0][1]
        if k is not None:
            maps["team"][t] = k
            n_team += 1
    pg = pd.read_parquet(PROC / "player_games.parquet", columns=["date", "team_key", "playername", "player_key"])
    pg = pg[(pg["date"] < asof) & (pg["date"] >= asof - pd.Timedelta(days=365))].dropna(subset=["playername"])
    pg["pn"] = pg["playername"].str.strip().str.lower()
    by_team = pg.groupby(["team_key", "pn"])["player_key"].agg(lambda s: s.value_counts().index[0]).to_dict()
    uniq = pg.groupby("pn")["player_key"].nunique()
    by_name = pg[pg["pn"].isin(uniq[uniq == 1].index)].groupby("pn")["player_key"].first().to_dict()
    n_pl = 0
    for r in lp_p[["Link", "Name", "Team"]].drop_duplicates().itertuples(index=False):
        if r.Link in maps["player"] or not isinstance(r.Name, str):
            continue
        pn = r.Name.strip().lower()
        k = by_team.get((maps["team"].get(r.Team), pn)) or by_name.get(pn)
        if k:
            maps["player"][r.Link] = k
            n_pl += 1
    print(f"bridge: name fallbacks mapped {n_team} more teams and {n_pl} more players")
    return maps


def rows(after: pd.Timestamp | None = None, maps_before: str | None = None,
         until: pd.Timestamp | None = None, write: bool = True, exclude_oe: bool = True) -> pd.DataFrame:
    """OE-format rows for Leaguepedia games that OE does not have, started after `after`
    (default: 2 days before the last OE game) and before `until`."""
    og = oe_games()
    after = after if after is not None else og["date"].max() - pd.Timedelta(days=2)
    mf = LP / "bridge_maps.json"
    if maps_before:
        maps = build_maps(maps_before)
    elif mf.exists() and (pd.Timestamp.now().timestamp() - mf.stat().st_mtime) < 86400:
        maps = json.loads(mf.read_text(encoding="utf-8"))
    else:  # rebuilt daily from every Leaguepedia game OE also has, up to `after`
        maps = build_maps(str(after.date()))
        mf.write_text(json.dumps(maps), encoding="utf-8")
    maps = {**maps, "league": league_map(maps)}
    lg = lp_games()
    from lolbot import data as D
    wide = bool(D.KEEP_STAND_INS or D.LEAGUE_CUT_DAYS) and until is None
    last = og.groupby("league")["date"].max()
    first = min(after, D.stand_in_cut(last.max()), last.max() - pd.Timedelta(days=D.LEAGUE_CUT_DAYS or 0)) if wide else after
    lg = lg[lg["DateTime_UTC"] >= first]
    # Only competitions OE covers (their tournament token was matched to an OE league);
    # Leaguepedia also lists events OE never has (national-team cups, lower divisions, shows).
    cover = lg["OverviewPage"].map(_league_token).isin(set(maps["league"]))
    if (~cover).any():
        print(f"bridge: skipping {(~cover).sum()} games from competitions OE does not cover: "
              f"{sorted(lg.loc[~cover, 'OverviewPage'].str.split('/').str[0].unique())[:8]}")
    lg = lg[cover]
    if wide:
        lg = lg[lg["DateTime_UTC"] >= D.league_cuts(lg["OverviewPage"].map(_league_token).map(maps["league"]), last, last.max()).clip(upper=after)]
    if until is not None:
        lg = lg[lg["DateTime_UTC"] < until]
    in_oe = set(match_games(lg, og[og["date"] >= first - pd.Timedelta(hours=MATCH_HOURS)])["GameId"]) if exclude_oe else set()
    lg = lg[~lg["GameId"].isin(in_oe)]
    if first < after:  # an old game is more often in OE in another form than one of the last two days
        old = True if D.KEEP_STAND_INS else (lg["DateTime_UTC"] < after).to_numpy()
        lg = lg[~(same_match(lg, og, maps["team"]).to_numpy() & old)]
    lp_p = pd.read_parquet(LP / "sb_players.parquet")
    lp_p = lp_p[lp_p["GameId"].isin(lg["GameId"])]
    maps = name_fallbacks(maps, lg, lp_p, og, after)
    out = to_oe_rows(lg, lp_p, maps, og)
    n_games = out["gameid"].nunique() if len(out) else 0
    if len(out):
        t = out[out["position"] == "team"]
        print(f"bridge: {n_games} games after {after:%Y-%m-%d %H:%M} not in OE "
              f"({len(in_oe)} already in OE skipped); teams mapped to OE ids "
              f"{t['teamid'].notna().mean():.1%}, players mapped "
              f"{out.loc[out['position'] != 'team', 'playerid'].notna().mean():.1%}")
    else:
        print(f"bridge: no Leaguepedia games after {after:%Y-%m-%d %H:%M} missing from OE")
    if write:
        write_parquet(out if len(out) else pd.DataFrame({"gameid": pd.Series(dtype=str)}), LP / "bridge_raw.parquet")
    return out


def _processed(raw: pd.DataFrame):
    """OE-format raw rows -> (team_games, player_games, games) with the lolbot.data builders."""
    from lolbot import data
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"], utc=True)
    raw["gameid"] = raw["gameid"].astype(str)
    tg = data.build_team_games(raw)
    pg = data.build_player_games(raw, set(tg["gameid"]))
    games = data.build_games(tg, pg)
    tg = tg.merge(games[["gameid", "series_id"]], on="gameid", how="left")
    return tg, pg, games


# Model inputs that stand-in rows cannot fill: Leaguepedia has no gold/XP/CS differences at
# 10/15/20 minutes, no first-objective flags and no control-ward counts. In stand-in rows
# they are NaN; the exponentially weighted form ignores NaN, so these features keep their
# value from the team's/player's last OE game while everything else updates (H22).
NO_LP = ("diff_gd10", "diff_gd15", "diff_xpd15", "diff_csd15", "diff_gd20", "diff_fb", "diff_fd",
         "diff_fh", "diff_ft", "diff_fbaron", "diff_wcpm", "diff_p_gd15", "diff_p_xpd15", "diff_p_csd15")


def _variant_models(asof: pd.Timestamp, gf: pd.DataFrame, mask_rate: float = 0.25, seed: int = 0):
    """H22 alternatives to the live model: (nodiff) trained without NO_LP; (mask) trained
    with NO_LP set to NaN on a random `mask_rate` of games, so NaN is a state it has seen."""
    import lightgbm as lgb
    from lolbot.gbm import _params, feature_frame
    from lolbot.live import LIVE_EXTRAS, LIVE_NAME, TRAIN_START
    n_trees = lgb.Booster(model_file=str(PROC / f"{LIVE_NAME}_model.txt")).num_trees()
    d = gf[(gf["date"] >= pd.Timestamp(TRAIN_START, tz="UTC")) & (gf["date"] < asof)]
    for nm in LIVE_EXTRAS:
        ex = pd.read_parquet(PROC / f"extra_features_{nm}.parquet")
        d = d.drop(columns=[c for c in ex.columns if c != "gameid" and c in d.columns]).merge(ex, on="gameid", how="left")
    X, _ = feature_frame(d)
    y = d["blue_win"].astype(int)
    Xn = X.drop(columns=[c for c in NO_LP if c in X.columns])
    nodiff = lgb.train(_params(Xn), lgb.Dataset(Xn, y), num_boost_round=n_trees)
    Xm = X.copy()
    hit = np.random.default_rng(seed).random(len(Xm)) < mask_rate
    Xm.loc[hit, [c for c in NO_LP if c in Xm.columns]] = np.nan
    mask = lgb.train(_params(Xm), lgb.Dataset(Xm, y), num_boost_round=n_trees)
    return nodiff, mask


def validate(start: str, days: int, lag: int) -> pd.DataFrame:
    """Paired test on series played in [start, start + days): predictions with fresh OE,
    with OE `lag` days stale, and with stale OE + Leaguepedia bridge rows for the missing
    days. Maps come only from games before start - lag."""
    from lolbot.evaluate import scores
    from lolbot.lineups import player_states
    from lolbot.live import calibrators, features_for, final_model, predict
    d0 = pd.Timestamp(start, tz="UTC")
    games = pd.read_parquet(PROC / "games.parquet")
    tg = pd.read_parquet(PROC / "team_games.parquet")
    pg = pd.read_parquet(PROC / "player_games.parquet")
    gf = pd.read_parquet(PROC / "game_features.parquet")
    series = pd.read_parquet(PROC / "series.parquet")
    series = series[series["best_of"].isin([1, 3, 5]) & series["a_win"].notna()]
    br = rows(after=d0 - pd.Timedelta(days=lag), maps_before=str((d0 - pd.Timedelta(days=lag)).date()),
              until=d0 + pd.Timedelta(days=days), write=False, exclude_oe=False)
    btg, bpg, bgames = _processed(br)
    model = final_model(d0, gf)
    m_nodiff, m_mask = _variant_models(d0, gf)
    platt, shape = calibrators()
    out = []
    for i in range(days):
        day = d0 + pd.Timedelta(days=i)
        cut = day - pd.Timedelta(days=lag)
        tgt = series[(series["start"] >= day) & (series["start"] < day + pd.Timedelta(days=1))].reset_index(drop=True)
        if tgt.empty:
            continue
        mu = tgt[["team_a", "team_b", "start", "best_of", "league"]]
        variants = {
            "fresh": (games[games["date"] < day], tg[tg["date"] < day], pg[pg["date"] < day]),
            "stale": (games[games["date"] < cut], tg[tg["date"] < cut], pg[pg["date"] < cut]),
            "bridge": (pd.concat([games[games["date"] < cut], bgames[(bgames["date"] >= cut) & (bgames["date"] < day)]], ignore_index=True),
                       pd.concat([tg[tg["date"] < cut], btg[(btg["date"] >= cut) & (btg["date"] < day)]], ignore_index=True),
                       pd.concat([pg[pg["date"] < cut], bpg[(bpg["date"] >= cut) & (bpg["date"] < day)]], ignore_index=True)),
        }
        win = bgames[(bgames["date"] >= cut) & (bgames["date"] < day)]
        touched = set(win["blue_key"].dropna()) | set(win["red_key"].dropna())
        hit = (mu["team_a"].isin(touched) | mu["team_b"].isin(touched)).to_numpy()
        for name, (g_, t_, p_) in variants.items():
            g_ = g_.sort_values(["date", "gameid"], kind="stable").reset_index(drop=True)
            feats = features_for(mu, day, g_, t_, p_, states=player_states(p_))
            preds = {name: predict(feats, model, platt, shape)["p_series_a"].to_numpy()}
            if name == "bridge":
                # H22: for series with a stand-in game, (nodiff) a model without the features
                # stand-in rows lack, (mask) the masked-trained model with those features NaN.
                pn = predict(feats, m_nodiff, platt, shape)["p_series_a"].to_numpy()
                fm = feats.copy()
                fm.loc[hit, [c for c in NO_LP if c in fm.columns]] = np.nan
                pm_ = predict(fm, m_mask, platt, shape)["p_series_a"].to_numpy()
                preds["bridge_nodiff"] = np.where(hit, pn, preds[name])
                preds["bridge_mask"] = np.where(hit, pm_, preds[name])
            for vn, pv in preds.items():
                out.append(tgt[["series_id", "start", "league", "best_of", "a_win"]].assign(
                    variant=vn, p_series=pv, day=day, touched=hit))
        nb = bgames[(bgames["date"] >= cut) & (bgames["date"] < day)]["gameid"].nunique()
        no = games[(games["date"] >= cut) & (games["date"] < day)]["gameid"].nunique()
        print(f"{day:%Y-%m-%d}: {len(tgt)} series; missing days have {no} OE games, bridge supplies {nb}", flush=True)
    res = pd.concat(out, ignore_index=True)
    res.to_parquet(PROC / f"bridge_validate_{start}_{days}d_lag{lag}.parquet", index=False)
    eps = 1e-6
    ll = lambda y, p: -(y * np.log(np.clip(p, eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - p, eps, 1 - eps)))
    piv = res.pivot_table(index="series_id", columns="variant", values="p_series")
    y = res.drop_duplicates("series_id").set_index("series_id")["a_win"].loc[piv.index]
    print(f"\n{len(piv)} series, lag {lag} days")
    for v in ("fresh", "stale", "bridge", "bridge_nodiff", "bridge_mask"):
        d = ll(y, piv[v]) - ll(y, piv["fresh"])
        print(f"  {v:6s} {scores(y, piv[v])}  vs fresh {d.mean():+.4f} (se {d.std() / np.sqrt(len(d)):.4f})")
    from lolbot.evaluate import MAJOR_LEAGUES
    lg = res.drop_duplicates("series_id").set_index("series_id")["league"].loc[piv.index]
    for scope, m in (("all", np.ones(len(piv), bool)), ("major", lg.isin(MAJOR_LEAGUES).to_numpy()),
                     ("minor", ~lg.isin(MAJOR_LEAGUES).to_numpy())):
        cost = (ll(y[m], piv["stale"][m]) - ll(y[m], piv["fresh"][m])).mean()
        for v in ("bridge", "bridge_nodiff", "bridge_mask"):
            d = ll(y[m], piv[v][m]) - ll(y[m], piv["stale"][m])
            print(f"  {scope:5s} n {m.sum():4d} {v:13s} vs stale {d.mean():+.4f} (se {d.std() / np.sqrt(m.sum()):.4f}); "
                  f"share of the staleness cost ({cost:+.4f}) recovered {(-d.mean() / cost) if cost > 0 else float('nan'):.0%}")
    return res


def check_names(since: str, until: str) -> pd.DataFrame:
    """Leaguepedia schedule for [since, until): does each competition map to an OE league
    (stand-in rows are made only for those), and does each team map to an OE team (stand-in
    maps, then the live market matcher)? Writes data/leaguepedia/schedule_check.parquet."""
    from lolbot.leaguepedia import schedule
    from lolbot.live import team_index, map_team
    sc = schedule(since, until)
    sc.to_parquet(LP / "schedule_check.parquet", index=False)
    mf = LP / "bridge_maps.json"
    maps = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else build_maps(since)
    lm = league_map(maps)
    sc["tok"] = sc["tournament"].map(_league_token)
    sc["oe_league"] = sc["tok"].map(lm)
    sc["provisional"] = sc["tok"].isin({"first stand: all in", "ljl elite"}) & ~sc["tok"].isin(set(maps.get("league", {})))
    tg = pd.read_parquet(PROC / "team_games.parquet", columns=["team_key", "teamname", "date", "league"])
    idx = team_index(tg, pd.Timestamp(since, tz="UTC"), days=365)
    og = oe_games()
    teams = pd.unique(pd.concat([sc["Team1"], sc["Team2"]]).dropna())
    fb = name_fallbacks({**maps, "player": {}}, pd.DataFrame({"Team1": teams, "Team2": teams}),
                        pd.DataFrame(columns=["Link", "Name", "Team"]), og, pd.Timestamp(since, tz="UTC"))
    tmap = {t: fb["team"].get(t) or map_team(t, idx)[0] for t in teams}
    sc["t1_ok"], sc["t2_ok"] = sc["Team1"].map(tmap).notna(), sc["Team2"].map(tmap).notna()
    print(f"\nLeaguepedia schedule {since} .. {until}: {len(sc)} matches in {sc['tournament'].nunique()} tournament pages")
    g = sc.groupby("tok").agg(matches=("MatchId", "size"), oe=("oe_league", "first"), prov=("provisional", "any"),
                              teams_ok=("t1_ok", "mean"), first=("start", "min"), page=("tournament", "first"))
    g["teams_ok"] = (sc.groupby("tok")[["t1_ok", "t2_ok"]].mean().mean(axis=1)).round(2)
    pd.set_option("display.width", 250)
    print(g.sort_values(["oe", "matches"], ascending=[True, False]).to_string())
    cov = sc[sc["oe_league"].notna()]
    miss = sorted(set(cov.loc[~cov["t1_ok"], "Team1"]) | set(cov.loc[~cov["t2_ok"], "Team2"]))
    print(f"\ncovered competitions: {len(cov)} matches; teams without an OE id there ({len(miss)}): {miss}")
    return sc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fetch", "maps", "rows", "validate", "names"])
    ap.add_argument("--start", default="2026-07-01")
    ap.add_argument("--days", type=int, default=21)
    ap.add_argument("--lag", type=int, default=3)
    ap.add_argument("--since")
    ap.add_argument("--until")
    ap.add_argument("--before")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        since = a.since or (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        fetch(since, a.until)
    elif a.cmd == "maps":
        before = a.before or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
        maps = build_maps(before)
        (LP / "bridge_maps.json").write_text(json.dumps(maps), encoding="utf-8")
    elif a.cmd == "validate":
        validate(a.start, a.days, a.lag)
    elif a.cmd == "names":
        check_names(a.since or "2027-01-01", a.until or "2027-02-01")
    else:
        rows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
