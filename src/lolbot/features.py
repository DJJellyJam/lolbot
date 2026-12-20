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


def team_form(tg: pd.DataFrame) -> pd.DataFrame:
    s = _team_stats(tg).sort_values(["team_key", "date", "gameid"], kind="stable")
    stat_cols = [c for c in s.columns if c not in ("team_key", "gameid", "side", "date")]
    g = s.groupby("team_key", sort=False)
    prev = g[stat_cols].shift(1)                       # exclude the current game
    prev["team_key"] = s["team_key"].values
    ewm = (prev.groupby("team_key", sort=False)[stat_cols]
               .ewm(halflife=HALFLIFE, ignore_na=True).mean()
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
    for c in fcols:
        n = c[2:]
        df[f"diff_{n}"] = df[f"blue_{n}"] - df[f"red_{n}"]
    if hybrid_preds is None:
        hybrid_preds = pd.read_parquet(PROC / "hybrid_game_preds.parquet")
    hp = hybrid_preds[["gameid", "s_blue", "s_red"]]
    df = df.merge(hp, on="gameid", how="left")
    df["diff_rating"] = df["s_blue"] - df["s_red"]
    df = df.sort_values(["date", "gameid"]).reset_index(drop=True)
    df.to_parquet(PROC / "game_features.parquet", index=False)
    print(f"game_features: {len(df):,} games, {df.shape[1]} columns")
    return df


if __name__ == "__main__":
    build()
    sys.exit(0)
