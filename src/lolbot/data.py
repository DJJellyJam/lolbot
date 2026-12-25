"""Build clean tables from the raw Oracle's Elixir CSVs.

Reads every data/oracles_elixir/*_LoL_esports_match_data_from_OraclesElixir.csv
and writes to data/processed/:

    team_games.parquet    one row per team per game (+ opponent's stats as opp_*)
    player_games.parquet  one row per player per game
    games.parquet         one row per game (blue vs red, lineups, series id)
    series.parquet        one row per series (match), with inferred best-of

Identity: OE ids (oe:team:..., oe:player:...) when present, else "name:<name>".
Dates in OE are treated as UTC.

Usage:
    python -m lolbot.data
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lolbot.fsio import write_parquet

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "oracles_elixir"
OUT_DIR = ROOT / "data" / "processed"
BRIDGE = ROOT / "data" / "leaguepedia" / "bridge_raw.parquet"

POSITIONS = ["top", "jng", "mid", "bot", "sup"]

META = ["gameid", "datacompleteness", "league", "year", "split", "playoffs", "date",
        "game", "patch", "side", "position", "playername", "playerid", "teamname",
        "teamid", "champion", "firstPick", "ban1", "ban2", "ban3", "ban4", "ban5",
        "pick1", "pick2", "pick3", "pick4", "pick5", "gamelength", "result"]
STATS = ["kills", "deaths", "assists", "teamkills", "teamdeaths", "firstblood",
         "firstdragon", "dragons", "opp_dragons", "elders", "firstherald", "heralds",
         "void_grubs", "opp_void_grubs", "firstbaron", "barons", "opp_barons",
         "atakhans", "opp_atakhans", "firsttower", "towers", "opp_towers",
         "firstmidtower", "firsttothreetowers", "turretplates", "opp_turretplates",
         "inhibitors", "opp_inhibitors", "damagetochampions", "dpm", "damageshare",
         "damagetakenperminute", "wpm", "wcpm", "vspm", "earned gpm", "earnedgoldshare",
         "gspd", "gpr", "cspm", "ckpm", "team kpm",
         "golddiffat10", "xpdiffat10", "csdiffat10", "golddiffat15", "xpdiffat15",
         "csdiffat15", "golddiffat20", "xpdiffat20", "golddiffat25"]

SERIES_RE = re.compile(r"^(?P<series>.+)_game_\d+$")


# Stand-in rows of matches OE never publishes: None = kept until 2 days before OE's newest game (the rule so far); a date = every one since then
# is kept (part R3: passed its test, waits for the user's OK).
KEEP_STAND_INS: str | None = None
JOIN_NAMES = True  # since 2026-12-24, approved by the user: one key for a team OE listed by name before it had an ID (lolbot.team_ids)


# Days before OE's newest game that a league OE has fallen behind on may still use stand-in games: each league's cut is then 2 days before OE's newest
# game OF THAT LEAGUE, never further back than this. None = one cut for all leagues. On since 2026-12-24 (user's condition met: research log, part S).
LEAGUE_CUT_DAYS: float | None = 14


def stand_in_cut(last_oe: pd.Timestamp) -> pd.Timestamp:
    """Stand-in games are used from here on."""
    c = last_oe - pd.Timedelta(days=2)
    return min(c, pd.Timestamp(KEEP_STAND_INS, tz="UTC")) if KEEP_STAND_INS else c


def league_cuts(leagues, last_oe_league: pd.Series, last_oe: pd.Timestamp) -> pd.Series:
    """The cut of each entry of `leagues` (a Series of OE league names)."""
    c, two = stand_in_cut(last_oe), pd.Timedelta(days=2)
    if not LEAGUE_CUT_DAYS:
        return pd.Series(c, index=leagues.index)
    floor = last_oe - pd.Timedelta(days=LEAGUE_CUT_DAYS)
    own = pd.to_datetime(leagues.map(last_oe_league), utc=True) - two
    return own.fillna(floor).clip(lower=min(floor, c), upper=c)


def in_both(bridge: pd.DataFrame, oe: pd.DataFrame) -> set[str]:
    """Stand-in games that OE has as well: the same ten champions, or the same ten kill/death/assist lines (the sources
    sometimes disagree on a champion), starts within 3 hours. (The stand-in rows are made before OE's new file is read,
    so without this a game is counted twice until the next update.)"""
    def key(d):
        d = d[(d["position"] != "team") & d["champion"].notna()]
        v = {"c": d["champion"].astype(str).str.strip().str.lower()}
        if {"kills", "deaths", "assists"} <= set(d):
            x = d[["kills", "deaths", "assists"]].apply(pd.to_numeric, errors="coerce").fillna(-1).astype(int).astype(str)
            v["s"] = x["kills"] + "/" + x["deaths"] + "/" + x["assists"]
        g = d.assign(**v).groupby("gameid")
        base = pd.DataFrame({"date": pd.to_datetime(g["date"].first(), utc=True, errors="coerce"), "n": g.size()})
        k = pd.concat([base.assign(k=g[c].agg(lambda s: "|".join(sorted(s)))) for c in v])
        return k[(k["n"] == 10) & ~k["k"].str.contains("-1/")].reset_index()
    m = key(bridge).merge(key(oe), on="k", suffixes=("", "_oe"))
    return set(m.loc[(m["date"] - m["date_oe"]).abs() <= pd.Timedelta(hours=3), "gameid"])


def raw_files() -> list[Path]:
    return sorted(RAW_DIR.glob("*_LoL_esports_match_data_from_OraclesElixir.csv"))


def load_raw(paths: list[Path] | None = None, include_bridge: bool = True) -> pd.DataFrame:
    paths = paths or raw_files()
    if not paths:
        raise FileNotFoundError(f"No Oracle's Elixir CSVs in {RAW_DIR}")
    frames = []
    for p in paths:
        cols = pd.read_csv(p, nrows=0).columns
        use = [c for c in META + STATS if c in cols]
        df = pd.read_csv(p, usecols=use, low_memory=False)
        df["source_file"] = p.name
        frames.append(df)
        print(f"  read {p.name}: {len(df):,} rows")
    # Recent games OE does not have yet, rebuilt from Leaguepedia (lolbot.lp_bridge rows).
    # They are only ever games after OE's last game and not matched to an OE game.
    if include_bridge and BRIDGE.exists():
        br = pd.read_parquet(BRIDGE)
        if len(br):
            seen = pd.concat([f[["league", "date"]] for f in frames])
            seen = pd.to_datetime(seen["date"], errors="coerce", utc=True).groupby(seen["league"]).max()
            br = br[pd.to_datetime(br["date"], utc=True) > league_cuts(br["league"], seen, seen.max())]
            br = br[~br["gameid"].isin(set(pd.concat([f["gameid"].astype(str) for f in frames])))]
            if len(br):
                t0 = pd.to_datetime(br["date"], utc=True).min() - pd.Timedelta(days=1)
                near = [f[pd.to_datetime(f["date"], errors="coerce", utc=True) >= t0] for f in frames[-2:]]  # the newest two years
                br = br[~br["gameid"].isin(in_both(br, pd.concat([f[["gameid", "date", "position", "champion", "kills", "deaths", "assists"]] for f in near])))]
            frames.append(br[[c for c in br.columns if c in META + STATS + ["source_file"]]])
            print(f"  + Leaguepedia bridge: {br['gameid'].nunique():,} games after the last OE game")
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df["gameid"] = df["gameid"].astype(str)
    return df


def _key(ids: pd.Series, names: pd.Series, fallback: pd.Series) -> pd.Series:
    """OE id if present, else "name:<name>", else a unique "unknown:<fallback>" key."""
    by_name = ("name:" + names.astype("string")).fillna("unknown:" + fallback.astype("string"))
    ok = ids.notna() & (ids.astype("string").str.len() > 0)
    return ids.astype("string").where(ok, by_name).astype(str)


def build_team_games(raw: pd.DataFrame) -> pd.DataFrame:
    t = raw[raw["position"] == "team"].copy()
    t["team_key"] = _key(t["teamid"], t["teamname"], t["gameid"] + ":" + t["side"].astype(str))
    # Keep only games with exactly one Blue and one Red row and exactly one winner.
    g = t.assign(blue=t["side"] == "Blue", red=t["side"] == "Red").groupby("gameid")
    ok = ((g["blue"].transform("sum") == 1) & (g["red"].transform("sum") == 1)
          & (g["side"].transform("size") == 2) & (g["result"].transform("sum") == 1))
    dropped = t.loc[~ok, "gameid"].nunique()
    t = t[ok].drop_duplicates(["gameid", "side"])
    # Opponent's own stats as opp_* (stats already named opp_* are mirrors; skip them).
    own = [c for c in STATS if c in t and not c.startswith("opp_")
           and f"opp_{c}" not in t]
    opp = t[["gameid", "side", "team_key", "teamname"] + own].copy()
    opp["side"] = opp["side"].map({"Blue": "Red", "Red": "Blue"})
    opp = opp.rename(columns={c: f"opp_{c}" for c in opp.columns if c not in ("gameid", "side")})
    t = t.merge(opp, on=["gameid", "side"], how="left")
    print(f"  team_games: {len(t):,} rows ({dropped} malformed games dropped)")
    return t.drop(columns=["position", "playername", "playerid", "champion"], errors="ignore")


def build_player_games(raw: pd.DataFrame, valid_games: set[str]) -> pd.DataFrame:
    p = raw[(raw["position"] != "team") & raw["gameid"].isin(valid_games)].copy()
    p["player_key"] = _key(p["playerid"], p["playername"],
                           p["gameid"] + ":" + p["side"].astype(str) + ":" + p["position"].astype(str))
    p["team_key"] = _key(p["teamid"], p["teamname"], p["gameid"] + ":" + p["side"].astype(str))
    p = p.drop_duplicates(["gameid", "side", "position"])
    drop = [c for c in ("ban1", "ban2", "ban3", "ban4", "ban5", "pick1", "pick2",
                        "pick3", "pick4", "pick5") if c in p]
    print(f"  player_games: {len(p):,} rows")
    return p.drop(columns=drop)


def assign_series(games: pd.DataFrame) -> pd.Series:
    """Series id from the gameid prefix when OE provides one, else by team pair + time gap."""
    m = games["gameid"].str.extract(SERIES_RE)["series"]
    sid = ("oe:" + m).where(m.notna())
    missing = sid.isna()
    if missing.any():
        sub = games[missing].sort_values("date")
        pair = sub.apply(lambda r: "|".join(sorted([r.blue_key, r.red_key])), axis=1)
        out = {}
        last: dict[str, tuple] = {}
        for idx, pk, dt, gnum, lg in zip(sub.index, pair, sub["date"], sub["game"], sub["league"]):
            prev = last.get(pk)
            new = (prev is None or gnum == 1 or pd.isna(dt) or pd.isna(prev[0])
                   or (dt - prev[0]) > pd.Timedelta(hours=8))
            n = (prev[1] + 1) if (prev and new) else (prev[1] if prev else 0)
            last[pk] = (dt, n)
            out[idx] = f"auto:{lg}:{pk}:{n}"
        sid.loc[missing] = pd.Series(out)
    return sid


def build_games(team_games: pd.DataFrame, player_games: pd.DataFrame) -> pd.DataFrame:
    b = team_games[team_games["side"] == "Blue"]
    r = team_games[team_games["side"] == "Red"].set_index("gameid")
    games = pd.DataFrame({
        "gameid": b["gameid"].values,
        "date": b["date"].values,
        "league": b["league"].values,
        "year": b["year"].values,
        "split": b["split"].values,
        "playoffs": b["playoffs"].values,
        "patch": b["patch"].values,
        "game": b["game"].values,
        "datacompleteness": b["datacompleteness"].values,
        "gamelength": b["gamelength"].values,
        "blue_key": b["team_key"].values,
        "blue_name": b["teamname"].values,
        "blue_win": b["result"].astype(int).values,
    })
    # .values drops the timezone; restore UTC.
    games["date"] = pd.to_datetime(games["date"]).dt.tz_localize("UTC")
    games["red_key"] = r.loc[games["gameid"], "team_key"].values
    games["red_name"] = r.loc[games["gameid"], "teamname"].values

    # Lineups: player keys ordered top..sup for each side.
    pg = player_games[player_games["position"].isin(POSITIONS)]
    lineup = pg.pivot_table(index=["gameid", "side"], columns="position",
                            values="player_key", aggfunc="first")
    lineup = lineup.reindex(columns=POSITIONS)
    for side, pre in (("Blue", "blue"), ("Red", "red")):
        lu = lineup.xs(side, level="side")
        for pos in POSITIONS:
            games[f"{pre}_{pos}"] = lu[pos].reindex(games["gameid"]).values

    games = games.sort_values(["date", "gameid"], kind="stable").reset_index(drop=True)
    games["series_id"] = assign_series(games)
    print(f"  games: {len(games):,} "
          f"({games['series_id'].str.startswith('auto:').mean():.1%} series ids inferred)")
    return games


def build_series(games: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid, g in games.groupby("series_id", sort=False):
        g = g.sort_values(["game", "date"])
        first = g.iloc[0]
        a, b = first["blue_key"], first["red_key"]
        wins = {a: 0, b: 0}
        names = {a: first["blue_name"], b: first["red_name"]}
        for row in g.itertuples(index=False):
            w = row.blue_key if row.blue_win == 1 else row.red_key
            if w in wins:
                wins[w] += 1
        wa, wb = wins[a], wins[b]
        top = max(wa, wb)
        if wa == wb:
            best_of, winner = len(g), None   # e.g. Bo2 draw or incomplete data
        else:
            best_of = {1: 1, 2: 3, 3: 5, 4: 7}.get(top, 2 * top - 1)
            winner = a if wa > wb else b
        rows.append({
            "series_id": sid, "start": g["date"].min(), "end": g["date"].max(),
            "league": first["league"], "year": first["year"], "split": first["split"],
            "playoffs": first["playoffs"], "patch": first["patch"],
            "team_a": a, "team_a_name": names[a], "team_b": b, "team_b_name": names[b],
            "wins_a": wa, "wins_b": wb, "n_games": len(g), "best_of": best_of,
            "winner": winner, "a_win": (np.nan if winner is None else float(winner == a)),
        })
    s = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
    print(f"  series: {len(s):,} (best_of counts {s['best_of'].value_counts().to_dict()})")
    return s


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    tg = build_team_games(raw)
    pg = build_player_games(raw, set(tg["gameid"]))
    if JOIN_NAMES:
        from lolbot.team_ids import apply
        f = ROOT / "data" / "leaguepedia" / "roster_changes.parquet"
        tg, pg, _ = apply(tg, pg, pd.read_parquet(f) if f.exists() else None)
    games = build_games(tg, pg)
    series = build_series(games)
    tg = tg.merge(games[["gameid", "series_id"]], on="gameid", how="left")
    # games last: the live freshness guard reads it, so it must never be ahead of the other tables.
    for name, df in (("team_games", tg), ("player_games", pg), ("series", series), ("games", games)):
        path = OUT_DIR / f"{name}.parquet"
        write_parquet(df, path)
        print(f"  wrote {path} ({len(df):,} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
