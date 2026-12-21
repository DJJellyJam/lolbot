"""Experimental, lineup-independent feature sets for `gbm --extra <name>` (part B).

Every value for a game uses only games strictly before it (pre-game). Output:
data/processed/extra_features_<name>.parquet with gameid + diff_* (blue minus red,
negated by the side swap) and x_* (symmetric) columns.

  patch     H4 patch adaptation: games on the current patch, the team's results vs
            expectation so far on this patch, and its historical "early-patch" residual
  schedule  H5 back-to-back days, games in the last 3 days, days into an international event
  side      H6 blue-side win rate of the current patch (all leagues, shrunk), pre-game

    python -m lolbot.extra_features patch|schedule|side|all
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from lolbot.gbm import INTERNATIONAL
from lolbot.ratings import PROC

EARLY = 5  # a team's first EARLY games on a patch count as "early patch"


def _long(games: pd.DataFrame) -> pd.DataFrame:
    hp = pd.read_parquet(PROC / "hybrid_game_preds.parquet", columns=["gameid", "p_blue"])
    g = games.merge(hp, on="gameid", how="left")
    rows = []
    for side, s, o, sign in (("Blue", "blue", "red", 1), ("Red", "red", "blue", -1)):
        x = g[["gameid", "date", "league", "patch", "series_id", "game", f"{s}_key", "blue_win", "p_blue"]].copy()
        x = x.rename(columns={f"{s}_key": "team"})
        x["side"] = side
        x["win"] = x["blue_win"] if sign == 1 else 1 - x["blue_win"]
        x["p_exp"] = x["p_blue"] if sign == 1 else 1 - x["p_blue"]
        rows.append(x.drop(columns=["blue_win", "p_blue"]))
    t = pd.concat(rows, ignore_index=True).sort_values(["team", "date", "gameid"]).reset_index(drop=True)
    t["resid"] = t["win"] - t["p_exp"]
    return t


def _pivot(t: pd.DataFrame, cols: list[str], sym: list[str] | None = None) -> pd.DataFrame:
    b = t[t["side"] == "Blue"].set_index("gameid")[cols]
    r = t[t["side"] == "Red"].set_index("gameid")[cols]
    out = pd.DataFrame(index=b.index)
    for c in cols:
        out[f"diff_{c}"] = b[c] - r.reindex(b.index)[c]
    return out.reset_index()


def patch_features(games: pd.DataFrame) -> pd.DataFrame:
    t = _long(games)
    t["patch"] = t["patch"].astype(str)
    grp = t.groupby(["team", "patch"], sort=False)
    t["patch_games"] = grp.cumcount()                      # games on this patch before this one
    # mean residual on this patch so far (pre-game), shrunk toward 0 with 3 pseudo-games
    cs = grp["resid"].cumsum() - t["resid"].fillna(0)
    t["patch_resid"] = cs / (t["patch_games"] + 3)
    # adaptation skill: EWM of residuals over the team's EARLY games on previous patches
    t["is_early"] = t["patch_games"] < EARLY
    early_r = t["resid"].where(t["is_early"])
    adapt = []
    for _, d in t.groupby("team", sort=False):
        e = early_r.loc[d.index]
        # pre-game: shift by one game, then carry the last value through non-early games
        m = e.ewm(halflife=15, ignore_na=True).mean().shift(1).ffill()
        n = e.notna().cumsum().shift(1).fillna(0)
        adapt.append((m * n / (n + 10)).fillna(0))          # shrink when few early games
    t["adapt_skill"] = pd.concat(adapt).reindex(t.index)
    t["adapt_now"] = t["adapt_skill"] * t["is_early"]
    t["patch_games"] = np.minimum(t["patch_games"], 20)
    return _pivot(t, ["patch_games", "patch_resid", "adapt_skill", "adapt_now"])


def schedule_features(games: pd.DataFrame) -> pd.DataFrame:
    t = _long(games)
    t["day"] = t["date"].dt.normalize()
    out = []
    for _, d in t.groupby("team", sort=False):
        days = d["day"]
        # previous distinct series' day
        first_of_series = ~d["series_id"].duplicated()
        sday = days.where(first_of_series).ffill()
        prev_series_day = days.where(first_of_series).shift(1).ffill()
        b2b = ((sday - prev_series_day).dt.days == 1).astype(float)
        # games in the previous 3 days (excluding this series' earlier games is not needed:
        # those are the same day and part of the load)
        s = pd.Series(1.0, index=d["date"].values)
        cnt = s.rolling("3D", closed="left").sum().to_numpy()
        intl = d["league"].isin(INTERNATIONAL)
        # an event = a run of international games with no gap over 20 days
        gap = d["date"].diff().dt.days.fillna(999) > 20
        ev_id = ((~intl) | gap).cumsum()
        ev_start = d["date"].where(intl).groupby(ev_id).transform("min")
        intl_day = ((d["date"] - ev_start).dt.total_seconds() / 86400).where(intl, 0.0)
        out.append(pd.DataFrame({"b2b": b2b.to_numpy(), "games_3d": np.nan_to_num(cnt), "intl_day": intl_day.to_numpy()},
                                index=d.index))
    t = t.join(pd.concat(out))
    return _pivot(t, ["b2b", "games_3d", "intl_day"])


def side_features(games: pd.DataFrame) -> pd.DataFrame:
    g = games.sort_values(["date", "gameid"]).copy()
    g["patch"] = g["patch"].astype(str)
    prior_n, prior = 200.0, None
    grp = g.groupby("patch", sort=False)["blue_win"]
    n = grp.cumcount()
    w = grp.cumsum() - g["blue_win"].fillna(0)
    glob = g["blue_win"].expanding().mean().shift(1).fillna(0.52)
    g["x_patch_blue_rate"] = (w + prior_n * glob) / (n + prior_n)
    lg = g.groupby(["league", "patch"], sort=False)["blue_win"]
    ln = lg.cumcount()
    lw = lg.cumsum() - g["blue_win"].fillna(0)
    g["x_league_patch_blue_rate"] = (lw + 50 * g["x_patch_blue_rate"]) / (ln + 50)
    return g[["gameid", "x_patch_blue_rate", "x_league_patch_blue_rate"]]


def side_gn_features(games: pd.DataFrame) -> pd.DataFrame:
    """H6b: blue win rate over the previous 1500 games with the same game number (all
    leagues) and over the previous 300 in the same league tier, pre-game. Tracks rule-driven
    shifts in side value (side selection, First Selection) faster than monthly retraining."""
    g = games.sort_values(["date", "gameid"]).copy()
    g["gn"] = np.minimum(g["game"].fillna(1), 4)
    g["x_blue_rate_gn"] = g.groupby("gn")["blue_win"].transform(
        lambda s: s.shift(1).rolling(1500, min_periods=200).mean()).fillna(0.53)
    g["tier"] = g["league"].map(TIER).fillna(4)
    g["x_blue_rate_gn_tier"] = g.groupby(["gn", "tier"])["blue_win"].transform(
        lambda s: s.shift(1).rolling(300, min_periods=100).mean())
    g["x_blue_rate_gn_tier"] = g["x_blue_rate_gn_tier"].fillna(g["x_blue_rate_gn"])
    return g[["gameid", "x_blue_rate_gn", "x_blue_rate_gn_tier"]]


# Rough league tiers for H3 (1 strongest). Leagues not listed are tier 4 (ERLs, academies...).
TIER = {"LCK": 1, "LPL": 1, "LEC": 2, "LCS": 2, "LTA N": 2, "LTA": 2, "LCP": 2, "PCS": 3, "VCS": 3, "LTA S": 3,
        "CBLOL": 3, "LJL": 3, "LCKC": 3, "LDL": 3, "TCL": 3, "LLA": 3}
MOVER_GAMES = 20


def mover_counts(targets: pd.DataFrame, pg: pd.DataFrame) -> pd.DataFrame:
    """targets: gameid, side, date, league (the team's league for this game), player_key.
    For each assumed starter: is he new to this league (last domestic game elsewhere, or
    fewer than MOVER_GAMES games here since arriving), and did he come from a stronger
    tier ("down") or a weaker one ("up")? Uses only games before `date`."""
    from lolbot.gbm import INTERNATIONAL as INTL
    dom = pg[~pg["league"].isin(INTL)][["player_key", "date", "league"]].sort_values("date").copy()
    dom["prev_league"] = dom.groupby("player_key")["league"].shift(1)
    dom["moved"] = dom["prev_league"].notna() & (dom["prev_league"] != dom["league"])
    dom["move_id"] = dom.groupby("player_key")["moved"].cumsum()
    dom["n_here"] = dom.groupby(["player_key", "move_id"]).cumcount() + 1     # games in this league incl. this one
    dom["from_league"] = dom.groupby(["player_key", "move_id"])["prev_league"].transform("first")
    t = targets.dropna(subset=["player_key"]).sort_values("date")
    m = pd.merge_asof(t, dom.rename(columns={"league": "last_league"})[
        ["player_key", "date", "last_league", "n_here", "from_league"]].sort_values("date"),
        on="date", by="player_key", direction="backward", allow_exact_matches=False)
    moving_now = m["last_league"].notna() & (m["last_league"] != m["league"])
    recent = (m["last_league"] == m["league"]) & m["from_league"].notna() & (m["n_here"] < MOVER_GAMES)
    origin = np.where(moving_now, m["last_league"], np.where(recent, m["from_league"], None))
    t_from = pd.Series(origin).map(TIER).fillna(4).to_numpy()
    t_to = m["league"].map(TIER).fillna(4).to_numpy()
    is_mover = (moving_now | recent) & ~m["league"].isin(INTL)  # international events are not a move
    m["n_down"] = (is_mover & (t_to > t_from)).astype(float)
    m["n_up"] = (is_mover & (t_to < t_from)).astype(float)
    c = m.groupby(["gameid", "side"])[["n_down", "n_up"]].sum()
    b = c.xs("Blue", level="side")
    r = c.xs("Red", level="side").reindex(b.index).fillna(0)
    return pd.DataFrame({"gameid": b.index, "diff_movers_down": (b["n_down"] - r["n_down"]).to_numpy(),
                         "diff_movers_up": (b["n_up"] - r["n_up"]).to_numpy()})


def mover_features(games: pd.DataFrame) -> pd.DataFrame:
    """Actual lineups for every game, plus last-lineup and roster-adjusted versions for series
    first games (written as extra_features_movers_<kind>.parquet for gbm's alt frames)."""
    from lolbot.lineups import POS, last_lineups, roster_adjusted
    pg = pd.read_parquet(PROC / "player_games.parquet", columns=["player_key", "date", "league", "team_key"])
    long = []
    for side, s in (("Blue", "blue"), ("Red", "red")):
        x = games[["gameid", "date", "league"] + [f"{s}_{p}" for p in POS]].melt(
            id_vars=["gameid", "date", "league"], value_name="player_key").drop(columns="variable")
        long.append(x.assign(side=side))
    actual = mover_counts(pd.concat(long), pg)
    first = games.sort_values(["date", "game"]).drop_duplicates("series_id")
    is_first = games["gameid"].isin(set(first["gameid"]))
    lg = games.set_index("gameid")["league"]
    last = last_lineups(games, is_first)
    for kind in ("last", "roster"):
        tl = last
        if kind == "roster":
            rcf = PROC.parent / "leaguepedia" / "roster_changes.parquet"
            if not rcf.exists():
                continue
            pgfull = pd.read_parquet(PROC / "player_games.parquet")
            tl = roster_adjusted(last, pd.read_parquet(rcf), pgfull, 6.0)
        tl = tl.assign(league=tl["gameid"].map(lg))
        alt = mover_counts(tl[["gameid", "side", "date", "league", "player_key"]], pg)
        # alt rows replace the actual values for series first games only
        full = actual.set_index("gameid")
        full.loc[alt["gameid"].to_numpy(), ["diff_movers_down", "diff_movers_up"]] = alt[
            ["diff_movers_down", "diff_movers_up"]].to_numpy()
        full.reset_index().to_parquet(PROC / f"extra_features_movers_{kind}.parquet", index=False)
        print(f"movers ({kind} lineups for series first games): written")
    return actual


def coach_features(games: pd.DataFrame) -> pd.DataFrame:
    """H9: did the team get a new (head) coach recently? From Leaguepedia coach moves dated
    at least 24h before the game (data/leaguepedia/coach_changes.parquet)."""
    from lolbot.matching import norm, sim
    rc = pd.read_parquet(PROC.parent / "leaguepedia" / "coach_changes.parquet")
    rc = rc[rc["direction"].str.lower() == "join"].copy()
    rc["head"] = rc["role"].str.lower().eq("head coach") | rc["role_modifier"].fillna("").str.lower().str.contains("head")
    rc["team_norm"] = rc["team"].map(norm)
    lp_teams = rc["team_norm"].unique()
    tg = pd.read_parquet(PROC / "team_games.parquet", columns=["team_key", "teamname"]).dropna().drop_duplicates()
    names = tg.groupby("team_key")["teamname"].agg(lambda s: {norm(x) for x in s}).to_dict()
    t = _long(games)
    out = []
    for team, d in t.groupby("team", sort=False):
        nm = names.get(team, set())
        hit = {x for x in lp_teams if x in nm}
        if not hit:
            for n in nm:
                best = max(lp_teams, key=lambda x: sim(n, x), default=None)
                if best is not None and sim(n, best) >= 0.85:
                    hit.add(best)
        joins = rc[rc["team_norm"].isin(hit)].sort_values("date")
        dates = d["date"] - pd.Timedelta(hours=24)
        for col, j in (("coach_new60", joins), ("head_coach_new60", joins[joins["head"]])):
            if j.empty:
                d[col] = 0.0
                continue
            m = pd.merge_asof(pd.DataFrame({"k": dates.to_numpy()}).reset_index(),
                              pd.DataFrame({"k": j["date"].to_numpy()}).assign(jd=j["date"].to_numpy()),
                              on="k", direction="backward")
            age = (dates.to_numpy() - m["jd"].to_numpy()) / np.timedelta64(1, "D")
            d[col] = np.where(np.isfinite(age.astype(float)) & (age < 60), 1.0, 0.0)
        out.append(d[["coach_new60", "head_coach_new60"]])
    t = t.join(pd.concat(out))
    return _pivot(t, ["coach_new60", "head_coach_new60"])


BUILDERS = {"patch": patch_features, "schedule": schedule_features, "side": side_features, "movers": mover_features,
            "sidegn": side_gn_features, "coach": coach_features}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=list(BUILDERS) + ["all"])
    a = ap.parse_args(argv)
    games = pd.read_parquet(PROC / "games.parquet")
    for name in (BUILDERS if a.what == "all" else [a.what]):
        df = BUILDERS[name](games)
        df.to_parquet(PROC / f"extra_features_{name}.parquet", index=False)
        print(f"{name}: {len(df):,} games, columns {[c for c in df.columns if c != 'gameid']}")
        print(df.drop(columns="gameid").describe().round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
