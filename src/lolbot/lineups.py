"""Features for an ASSUMED lineup, as of any time: last-known-lineup backtests and live use.

The backtest so far gave the model each game's actual lineup, which a bettor hours before
the match may not know (substitutes, roster swaps). Here each series' first game is
re-featurised with each team's lineup from its previous game -- what a live system
knows -- so the edge can be re-checked honestly, and the same code builds features for
upcoming matches.

    python -m lolbot.lineups      # writes game_features_lastlineup.parquet (game 1 of each series)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lolbot.features import P_HALFLIFE

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
POS = ["top", "jng", "mid", "bot", "sup"]
STATS = {"result": "winrate", "kda": "kda", "kp": "kp", "golddiffat15": "gd15", "xpdiffat15": "xpd15",
         "csdiffat15": "csd15", "damageshare": "dmgshare", "earnedgoldshare": "goldshare", "vspm": "vspm",
         "dpm": "dpm", "cspm": "cspm"}


def player_states(pg: pd.DataFrame, halflife: float | None = None) -> pd.DataFrame:
    """Per player-game: the player's form INCLUDING that game (state after it), career games
    including it, and games for that team including it."""
    p = pg[["gameid", "date", "player_key", "team_key", "result", "kills", "deaths", "assists", "teamkills",
            "golddiffat15", "xpdiffat15", "csdiffat15", "damageshare", "earnedgoldshare", "vspm", "dpm",
            "cspm"]].copy()
    p = p[p["player_key"].notna()]
    p["kda"] = (p["kills"] + p["assists"]) / (p["deaths"] + 1)
    p["kp"] = (p["kills"] + p["assists"]) / p["teamkills"].replace(0, np.nan)
    p = p.rename(columns=STATS)
    cols = list(STATS.values())
    p["winrate"] = p["winrate"].astype(float)
    p = p.sort_values(["player_key", "date", "gameid"], kind="stable").reset_index(drop=True)
    ewm = (p.groupby("player_key", sort=False)[cols].ewm(halflife=halflife or P_HALFLIFE, ignore_na=True).mean()
             .reset_index(level=0, drop=True))
    st = p[["player_key", "team_key", "date"]].copy()
    for c in cols:
        st[f"pf_{c}"] = ewm[c].values
    st["games_incl"] = p.groupby("player_key").cumcount().values + 1
    st["team_games_incl"] = p.groupby(["player_key", "team_key"]).cumcount().values + 1
    return st


def lineup_features(states: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """targets: one row per (gameid, side, date, team_key, player_key) of the ASSUMED lineup.
    Returns p_* lineup aggregates per (gameid, side), using only games before `date`."""
    t = targets.sort_values("date").reset_index(drop=True)
    s = states.sort_values("date")
    m = pd.merge_asof(t, s.drop(columns=["team_key", "team_games_incl"]), on="date", by="player_key",
                      direction="backward", allow_exact_matches=False)
    st2 = s[["player_key", "team_key", "date", "team_games_incl"]]
    m = pd.merge_asof(m.sort_values("date"), st2, on="date", by=["player_key", "team_key"],
                      direction="backward", allow_exact_matches=False)
    m["p_games"] = m["games_incl"].fillna(0)
    m["p_games_team"] = m["team_games_incl"].fillna(0)
    cols = [f"pf_{c}" for c in STATS.values()]
    agg = m.groupby(["gameid", "side"]).agg(
        **{f"p_{c[3:]}": (c, "mean") for c in cols},
        p_games_mean=("p_games", "mean"), p_games_min=("p_games", "min"),
        p_games_team_mean=("p_games_team", "mean"))
    agg["p_newcomers"] = m.assign(n=(m["p_games_team"] < 5).astype(int)).groupby(["gameid", "side"])["n"].sum()
    return agg.reset_index()


def last_lineups(games: pd.DataFrame, which: pd.Series) -> pd.DataFrame:
    """For the games flagged in `which`, each side's team lineup from that team's
    previous game (any side). Returns long rows (gameid, side, date, team_key, player_key)."""
    g = games.sort_values(["date", "gameid"])
    long = []
    for side, s in (("Blue", "blue"), ("Red", "red")):
        x = g[["gameid", "date", f"{s}_key"] + [f"{s}_{p}" for p in POS]].copy()
        x.columns = ["gameid", "date", "team_key"] + POS
        x["side"] = side
        long.append(x)
    tl = pd.concat(long).sort_values(["date", "gameid"])  # every team appearance with its lineup
    tgt = tl[tl["gameid"].isin(set(g.loc[which.reindex(g.index, fill_value=False), "gameid"]))]
    prev = tl.rename(columns={"gameid": "prev_gameid", **{p: f"prev_{p}" for p in POS}}).drop(columns="side")
    prev["prev_date"] = prev["date"]
    m = pd.merge_asof(tgt.sort_values("date"), prev.sort_values("date"), on="date", by="team_key",
                      direction="backward", allow_exact_matches=False)
    out = m.melt(id_vars=["gameid", "side", "date", "team_key", "prev_date"], value_vars=[f"prev_{p}" for p in POS],
                 var_name="position", value_name="player_key")
    out["position"] = out["position"].str.replace("prev_", "", regex=False)
    return out


LP_ROLE = {"top": "top", "jungle": "jng", "mid": "mid", "bot": "bot", "support": "sup", "adc": "bot"}


def _base(name: str) -> str:
    return str(name).split(" (")[0].strip().lower()


def roster_adjusted(last: pd.DataFrame, rc: pd.DataFrame, pg: pd.DataFrame, lead_h: float) -> pd.DataFrame:
    """Apply Leaguepedia roster moves announced between each team's previous game and the
    bet time (game date - lead_h) to that last lineup.

    last: rows (gameid, side, date, team_key, position, player_key) from last_lineups.
    rc:   roster_changes.parquet. pg: player_games (for name/team mapping).
    """
    from lolbot.matching import norm, sim

    # OE team key -> names used in OE; OE player names -> keys (with their latest team).
    tp = pg[["team_key", "teamname"]].dropna().drop_duplicates()
    oe_team_names = tp.groupby("team_key")["teamname"].agg(lambda s: set(norm(x) for x in s)).to_dict()
    pl = (pg[["player_key", "playername", "team_key", "date"]].dropna(subset=["playername"])
            .sort_values("date", kind="stable"))
    # Every game stays in (fixed 2026-12-23, part N): keeping only the last one per player and team made a player who
    # still plays there years later look unknown in a backtest. Live never saw later games, so it doesn't change.
    pl["base"] = pl["playername"].map({x: _base(x) for x in pl["playername"].unique()})
    pl = pl[pl["base"].isin({_base(x) for x in rc["player"].dropna().unique()})]
    by_name = {k: d for k, d in pl.groupby("base")}

    rc = rc[rc["role"].fillna("").str.lower().isin(LP_ROLE)].copy()
    rc["pos"] = rc["role"].str.lower().map(LP_ROLE)
    rc["base"] = rc["player"].map(_base)
    rc["team_norm"] = rc["team"].map(norm)
    starter = ~rc["role_modifier"].fillna("").str.lower().str.contains("sub|trainee|stand", regex=True)
    rc = rc[starter | (rc["direction"].str.lower() == "leave")]
    lp_teams = rc["team_norm"].unique()
    rc_by_team = {t: d.sort_values("date", kind="stable") for t, d in rc.groupby("team_norm")}

    team_cache: dict[str, set] = {}

    def lp_names_for(team_key):
        if team_key not in team_cache:
            names = oe_team_names.get(team_key, set())
            hit = {t for t in lp_teams if t in names}
            if not hit:
                for n in names:
                    best = max(lp_teams, key=lambda t: sim(n, t), default=None)
                    if best is not None and sim(n, best) >= 0.85:
                        hit.add(best)
            team_cache[team_key] = hit
        return team_cache[team_key]

    def oe_player(base, team_key, when):
        d = by_name.get(base)
        if d is None:
            return None
        d = d[d["date"] < when]
        if d.empty:
            return None
        same = d[d["team_key"] == team_key]
        return (same if len(same) else d).iloc[-1]["player_key"]

    out, n_changed = [], 0
    for (gid, side), grp in last.groupby(["gameid", "side"], sort=False):
        team_key, when = grp["team_key"].iloc[0], grp["date"].iloc[0]
        bet_time = when - pd.Timedelta(hours=lead_h)
        lineup = dict(zip(grp["position"], grp["player_key"]))
        prev_date = grp["prev_date"].iloc[0] if "prev_date" in grp else None
        names = lp_names_for(team_key)
        if names:
            # Leaguepedia dates have day precision and in-season substitutions are often
            # dated the match day (sometimes retro-dated), so only use moves dated at least
            # a full day before the bet.
            ch = pd.concat([rc_by_team[n] for n in sorted(names)]) if len(names) > 1 else rc_by_team[next(iter(names))]
            ch = ch[ch["date"] <= bet_time - pd.Timedelta(hours=24)]
            if prev_date is not None and pd.notna(prev_date):
                ch = ch[ch["date"] >= prev_date.normalize()]
            changed = False
            for r in ch.sort_values("date", kind="stable").itertuples(index=False):
                pk = oe_player(r.base, team_key, bet_time)
                if r.direction.lower() == "leave":
                    for pos, cur in list(lineup.items()):
                        if cur is not None and pk is not None and cur == pk:
                            lineup[pos] = None
                            changed = True
                else:
                    lineup[r.pos] = pk if pk is not None else f"new:{r.base}"
                    changed = True
            n_changed += changed
        for pos, pk in lineup.items():
            out.append((gid, side, when, team_key, pos, pk))
    res = pd.DataFrame(out, columns=["gameid", "side", "date", "team_key", "position", "player_key"])
    print(f"roster_adjusted: {n_changed:,} of {last.groupby(['gameid', 'side']).ngroups:,} team lineups changed by roster moves")
    return res


def _best_hybrid():
    from lolbot.ratings import HybridParams
    from dataclasses import asdict
    t = pd.read_csv(PROC / "hybrid_tuning.csv").sort_values("logloss").iloc[0]
    return HybridParams(**{k: type(getattr(HybridParams(), k))(t[k]) for k in asdict(HybridParams())})


def build_lastlineup(mode: str = "last", lead_h: float = 6.0) -> pd.DataFrame:
    """mode 'last': each team's previous lineup. mode 'roster': that lineup with Leaguepedia
    roster moves announced before the bet time applied (lolbot.leaguepedia rosterchanges)."""
    from lolbot.ratings import run_hybrid
    games = pd.read_parquet(PROC / "games.parquet")
    pg = pd.read_parquet(PROC / "player_games.parquet")
    gf = pd.read_parquet(PROC / "game_features.parquet")
    first = games.sort_values(["date", "game"]).drop_duplicates("series_id")
    is_first = games["gameid"].isin(set(first["gameid"]))
    states = player_states(pg)

    # Sanity check: actual lineups through lineup_features must reproduce player_form.
    sample = games[is_first & (games["date"] >= pd.Timestamp("2025-06-01", tz="UTC"))].head(300)
    act = []
    for side, s in (("Blue", "blue"), ("Red", "red")):
        x = sample[["gameid", "date", f"{s}_key"] + [f"{s}_{p}" for p in POS]].melt(
            id_vars=["gameid", "date", f"{s}_key"], value_name="player_key").drop(columns="variable")
        act.append(x.rename(columns={f"{s}_key": "team_key"}).assign(side=side))
    chk = lineup_features(states, pd.concat(act).dropna(subset=["player_key"]))
    ref = gf[gf["gameid"].isin(sample["gameid"])][["gameid", "blue_p_winrate", "blue_p_games_mean", "blue_p_gd15"]]
    cmp_ = chk[chk["side"] == "Blue"].merge(ref, on="gameid")
    print("sanity (actual lineups vs player_form): max abs diff winrate "
          f"{(cmp_['p_winrate'] - cmp_['blue_p_winrate']).abs().max():.2e}, games "
          f"{(cmp_['p_games_mean'] - cmp_['blue_p_games_mean']).abs().max():.2e}, gd15 "
          f"{(cmp_['p_gd15'] - cmp_['blue_p_gd15']).abs().max():.2e}")

    tg = last_lineups(games, is_first)
    overlap = None
    if mode == "roster":
        rc = pd.read_parquet(ROOT / "data" / "leaguepedia" / "roster_changes.parquet")
        prev = tg[tg["player_key"].notna()].groupby(["gameid", "side"])["player_key"].agg(set)
        tg = roster_adjusted(tg, rc, pg, lead_h)
        cur = tg[tg["player_key"].notna()].groupby(["gameid", "side"])["player_key"].agg(set)
        # How many of the expected starters (after announced moves) played the team's last
        # game: the honest counterpart of p_overlap_prev.
        overlap = pd.Series({k: float(len(v & prev.get(k, set()))) for k, v in cur.items()})
    tg = tg[tg["player_key"].notna()]
    lf = lineup_features(states, tg)
    # Hybrid ratings with the assumed lineups (same pre-game ratings, different players).
    alt = {}
    for (gid, side), d in tg.groupby(["gameid", "side"]):
        alt.setdefault(gid, [[], []])[0 if side == "Blue" else 1] = d["player_key"].tolist()
    hp = run_hybrid(games, _best_hybrid(), alt_lineups={k: tuple(v) for k, v in alt.items()})

    out = gf[gf["gameid"].isin(set(first["gameid"]))].copy()
    pcols = [c for c in lf.columns if c.startswith("p_")]
    for side, pre in (("Blue", "blue"), ("Red", "red")):
        x = lf[lf["side"] == side].set_index("gameid")[pcols]
        x.columns = [f"{pre}_{c}" for c in pcols]
        out = out.drop(columns=[c for c in x.columns if c in out.columns]).merge(
            x, left_on="gameid", right_index=True, how="left")
    for c in pcols:
        out[f"diff_{c}"] = out[f"blue_{c}"] - out[f"red_{c}"]
    out["blue_p_overlap_prev"] = 5.0
    out["red_p_overlap_prev"] = 5.0
    if overlap is not None:
        out["blue_p_overlap_prev"] = [overlap.get((g, "Blue"), 5.0) for g in out["gameid"]]
        out["red_p_overlap_prev"] = [overlap.get((g, "Red"), 5.0) for g in out["gameid"]]
        print(f"roster mode: {(out['blue_p_overlap_prev'] < 5).mean():.1%} of blue sides expected to change "
              f"(announced moves)")
    out["diff_p_overlap_prev"] = out["blue_p_overlap_prev"] - out["red_p_overlap_prev"]
    h = hp.set_index("gameid")[["s_blue_alt", "s_red_alt", "s_blue", "s_red"]]
    out = out.merge(h, left_on="gameid", right_index=True, how="left", suffixes=("", "_h"))
    out["diff_rating"] = out["s_blue_alt"] - out["s_red_alt"]
    chk_r = (out["s_blue_h"] - out["s_red_h"] - (gf.set_index("gameid").loc[out["gameid"], "diff_rating"].to_numpy())).abs()
    print(f"rating re-run matches stored diff_rating: max abs diff {chk_r.max():.2e}")
    out = out.drop(columns=["s_blue_alt", "s_red_alt", "s_blue_h", "s_red_h"])
    changed = (gf.set_index("gameid").loc[out["gameid"], ["blue_p_overlap_prev", "red_p_overlap_prev"]].min(axis=1) < 5).to_numpy()
    print(f"{len(out):,} series first games; {changed.mean():.1%} had a different lineup than the last game")
    path = PROC / ("game_features_lastlineup.parquet" if mode == "last" else "game_features_rosterlineup.parquet")
    out.to_parquet(path, index=False)
    print(f"wrote {path}")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["last", "roster"], default="last")
    ap.add_argument("--lead", type=float, default=6.0)
    a = ap.parse_args()
    build_lastlineup(a.mode, a.lead)
    sys.exit(0)
