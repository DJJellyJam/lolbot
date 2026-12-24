"""Pre-game team form features, computed only from each team's earlier games.

For every team-game, stats from that team's PREVIOUS games are averaged with an
exponential weighting (recent games count more). The current game's own stats
are never used (shift before averaging), so there is no leakage.

Output: data/processed/game_features.parquet, one row per game with
blue_*, red_* and diff_* (blue - red) features plus the hybrid rating gap.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lolbot.fsio import write_parquet

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"

HALFLIFE = 8  # games


def _team_stats(tg: pd.DataFrame) -> pd.DataFrame:
    t = tg.copy()
    minutes = (t["gamelength"] / 60).replace(0, np.nan)
    s = pd.DataFrame({
        "team_key": t["team_key"], "gameid": t["gameid"], "side": t["side"], "date": t["date"],
        # named winrate (not win) so blue_/red_ prefixes can't collide with the blue_win target
        "winrate": t["result"].astype(float),
        "gd10": t.get("golddiffat10"), "gd15": t.get("golddiffat15"),
        "xpd15": t.get("xpdiffat15"), "csd15": t.get("csdiffat15"),
        "gd20": t.get("golddiffat20"),
        "fb": t.get("firstblood"), "fd": t.get("firstdragon"), "fh": t.get("firstherald"),
        "ft": t.get("firsttower"), "fbaron": t.get("firstbaron"),
        "drag_share": t["dragons"] / (t["dragons"] + t["opp_dragons"]).replace(0, np.nan),
        "baron_share": t["barons"] / (t["barons"] + t["opp_barons"]).replace(0, np.nan),
        "tower_diff": t["towers"] - t["opp_towers"],
        "kpm": t["teamkills"] / minutes, "dpm_deaths": t["teamdeaths"] / minutes,
        "minutes": minutes,
        "vspm": t.get("vspm"), "wcpm": t.get("wcpm"), "dmg_pm": t.get("dpm"),
        "gpm": t.get("earned gpm"), "cspm": t.get("cspm"),
    })
    return s


def team_form(tg: pd.DataFrame, halflife: float | None = None) -> pd.DataFrame:
    s = _team_stats(tg).sort_values(["team_key", "date", "gameid"], kind="stable")
    stat_cols = [c for c in s.columns if c not in ("team_key", "gameid", "side", "date")]
    g = s.groupby("team_key", sort=False)
    prev = g[stat_cols].shift(1)                       # exclude the current game
    prev["team_key"] = s["team_key"].values
    ewm = (prev.groupby("team_key", sort=False)[stat_cols]
               .ewm(halflife=halflife or HALFLIFE, ignore_na=True).mean()
               .reset_index(level=0, drop=True))
    out = s[["team_key", "gameid", "side", "date"]].copy()
    for c in stat_cols:
        out[f"f_{c}"] = ewm[c].values
    out["f_games"] = g.cumcount().values               # games played before this one
    last = g["date"].shift(1)
    out["f_rest_days"] = (s["date"] - last).dt.total_seconds().values / 86400
    # games in the previous 30 days
    cnt = []
    for _, d in s.groupby("team_key", sort=False)["date"]:
        v = d.dt.tz_localize(None).to_numpy()  # tz-aware -> object otherwise
        lo = np.searchsorted(v, v - np.timedelta64(30, "D"), side="left")
        cnt.append(np.arange(len(v)) - lo)
    out["f_games_30d"] = np.concatenate(cnt)
    return out


P_HALFLIFE = 10  # games, per player


def player_form(pg: pd.DataFrame, halflife: float | None = None, basic: bool = False) -> pd.DataFrame:
    """Per (gameid, side): lineup averages of each player's PRIOR-game form (career,
    across teams), experience, newcomers, and overlap with the team's last lineup. basic: without the per-position and champion-pool columns."""
    p = pg[["gameid", "side", "date", "player_key", "team_key", "result", "kills", "deaths",
            "assists", "teamkills", "golddiffat15", "xpdiffat15", "csdiffat15", "damageshare",
            "earnedgoldshare", "vspm", "dpm", "cspm"]].copy()
    p["kda"] = (p["kills"] + p["assists"]) / (p["deaths"] + 1)
    p["kp"] = (p["kills"] + p["assists"]) / p["teamkills"].replace(0, np.nan)
    stats = {"result": "winrate", "kda": "kda", "kp": "kp", "golddiffat15": "gd15",
             "xpdiffat15": "xpd15", "csdiffat15": "csd15", "damageshare": "dmgshare",
             "earnedgoldshare": "goldshare", "vspm": "vspm", "dpm": "dpm", "cspm": "cspm"}
    p = p.rename(columns=stats)
    cols = list(stats.values())
    p["winrate"] = p["winrate"].astype(float)
    p = p.sort_values(["player_key", "date", "gameid"], kind="stable").reset_index(drop=True)

    g = p.groupby("player_key", sort=False)
    prev = g[cols].shift(1)
    prev["player_key"] = p["player_key"].values
    ewm = (prev.groupby("player_key", sort=False)[cols]
               .ewm(halflife=halflife or P_HALFLIFE, ignore_na=True).mean()
               .reset_index(level=0, drop=True))
    for c in cols:
        p[f"pf_{c}"] = ewm[c].values
    p["p_games"] = g.cumcount().values                                   # career games before
    p["p_games_team"] = p.groupby(["player_key", "team_key"], sort=False).cumcount().values

    agg = {f"pf_{c}": "mean" for c in cols}
    agg.update({"p_games": ["mean", "min"], "p_games_team": "mean"})
    side = p.groupby(["gameid", "side"]).agg(agg)
    side.columns = ["p_" + "_".join(c).replace("pf_", "").replace("_mean", "") if c[0] != "p_games" or c[1] == "mean"
                    else "p_games_min" for c in side.columns]
    side = side.rename(columns={"p_p_games": "p_games_mean", "p_p_games_team": "p_games_team_mean"})
    side["p_newcomers"] = p.assign(n=(p["p_games_team"] < 5).astype(int)).groupby(["gameid", "side"])["n"].sum()

    # Position-by-position form (mid vs mid, ...), for the stats that differ most by role.
    pos = None if basic else pg[["gameid", "side", "player_key", "position"]].drop_duplicates(["gameid", "side", "player_key"])
    if not basic:
        pr = p.merge(pos, on=["gameid", "side", "player_key"], how="left")
        pr = pr[pr["position"].isin(["top", "jng", "mid", "bot", "sup"])]
        role_cols = ["pf_gd15", "pf_csd15", "pf_kda", "pf_dmgshare", "pf_winrate"]
        wide = pr.pivot_table(index=["gameid", "side"], columns="position", values=role_cols + ["p_games"],
                              aggfunc="first")
        wide.columns = [f"p_{pos_}_{c.replace('pf_', '')}" for c, pos_ in wide.columns]
        side = side.join(wide)

    # Roster overlap with the same team's previous game.
    lu = (p.groupby(["gameid", "side"]).agg(team_key=("team_key", "first"), date=("date", "first"),
                                            players=("player_key", frozenset))
           .reset_index().sort_values(["team_key", "date", "gameid"], kind="stable"))
    prev_lu = lu.groupby("team_key", sort=False)["players"].shift(1)
    lu["p_overlap_prev"] = [len(a & b) if isinstance(b, frozenset) else np.nan
                            for a, b in zip(lu["players"], prev_lu)]
    side = side.join(lu.set_index(["gameid", "side"])["p_overlap_prev"])

    if basic:
        return side.reset_index()
    # Champion pool vs current patch meta (lolbot.champions).
    from lolbot.champions import pool_features
    side = side.join(pool_features(pg).set_index(["gameid", "side"]))
    return side.reset_index()


def build(hybrid_preds: pd.DataFrame | None = None) -> pd.DataFrame:
    tg = pd.read_parquet(PROC / "team_games.parquet")
    games = pd.read_parquet(PROC / "games.parquet")
    form = team_form(tg)
    fcols = [c for c in form.columns if c.startswith("f_")]
    # (gameid, side) is unique; (gameid, team_key) is not when both sides share a key.
    blue = form[form["side"] == "Blue"].drop(columns=["side", "team_key", "date"])
    red = form[form["side"] == "Red"].drop(columns=["side", "team_key", "date"])
    blue = blue.rename(columns={c: f"blue_{c[2:]}" for c in fcols})
    red = red.rename(columns={c: f"red_{c[2:]}" for c in fcols})
    df = games[["gameid", "date", "league", "playoffs", "game", "series_id", "blue_key",
                "red_key", "blue_win", "patch"]].merge(blue, on="gameid").merge(red, on="gameid")
    df = pd.concat([df, pd.DataFrame({f"diff_{c[2:]}": df[f"blue_{c[2:]}"] - df[f"red_{c[2:]}"]
                                      for c in fcols})], axis=1)

    # Player-level lineup features.
    pf = player_form(pd.read_parquet(PROC / "player_games.parquet"))
    pcols = [c for c in pf.columns if c.startswith("p_")]
    pb = pf[pf["side"] == "Blue"].drop(columns="side").rename(columns={c: f"blue_{c}" for c in pcols})
    pr = pf[pf["side"] == "Red"].drop(columns="side").rename(columns={c: f"red_{c}" for c in pcols})
    df = df.merge(pb, on="gameid", how="left").merge(pr, on="gameid", how="left")
    df = pd.concat([df, pd.DataFrame({f"diff_{c}": df[f"blue_{c}"] - df[f"red_{c}"]
                                      for c in pcols})], axis=1)
    if hybrid_preds is None:
        hybrid_preds = pd.read_parquet(PROC / "hybrid_game_preds.parquet")
    hp = hybrid_preds[["gameid", "s_blue", "s_red"]]
    df = df.merge(hp, on="gameid", how="left").copy()
    df["diff_rating"] = df["s_blue"] - df["s_red"]
    df = df.sort_values(["date", "gameid"]).reset_index(drop=True)
    write_parquet(df, PROC / "game_features.parquet")
    print(f"game_features: {len(df):,} games, {df.shape[1]} columns")
    return df


if __name__ == "__main__":
    build()
    sys.exit(0)
