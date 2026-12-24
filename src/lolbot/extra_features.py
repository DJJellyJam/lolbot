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

from lolbot.fsio import write_parquet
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
    # (missing residuals count as 0: a plain cumsum is empty on an upcoming match's row, so until 2026-12-23
    # the live value was always missing while the backtest had it)
    r0 = t["resid"].fillna(0)
    cs = r0.groupby([t["team"], t["patch"]], sort=False).cumsum() - r0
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


def league_offsets(games: pd.DataFrame, lam: float = 5.0, halflife_days: float = 730.0) -> dict:
    """H17: month -> {league: offset (logit units)} fitted on international games BEFORE that
    month: blue_win ~ b*diff_rating + side + tier[home league] + league[home league] (league
    terms ridge-penalised, tier terms nearly free). A team's home league = its most frequent
    domestic league over the previous 365 days."""
    from lolbot.gbm import INTERNATIONAL as INTL
    gf = pd.read_parquet(PROC / "game_features.parquet", columns=["gameid", "diff_rating"])
    g = games.merge(gf, on="gameid").sort_values("date")
    long = pd.concat([g[["date", "league", "blue_key"]].rename(columns={"blue_key": "team"}),
                      g[["date", "league", "red_key"]].rename(columns={"red_key": "team"})])
    dom = long[~long["league"].isin(INTL)].sort_values("date")
    intl = g[g["league"].isin(INTL)].copy()

    def home(team, t):
        d = dom[(dom["team"] == team) & (dom["date"] < t) & (dom["date"] >= t - pd.Timedelta(days=365))]
        return d["league"].mode().iloc[0] if len(d) else None
    cache = {}
    hb, hr = [], []
    for r in intl.itertuples(index=False):
        k1, k2 = (r.blue_key, r.date.to_period("M")), (r.red_key, r.date.to_period("M"))
        for k, lst in ((k1, hb), (k2, hr)):
            if k not in cache:
                cache[k] = home(k[0], r.date)
            lst.append(cache[k])
    intl["hb"], intl["hr"] = hb, hr
    intl = intl.dropna(subset=["hb", "hr", "blue_win", "diff_rating"])
    intl = intl[intl["hb"] != intl["hr"]]
    leagues = sorted(set(intl["hb"]) | set(intl["hr"]) | set(dom["league"].unique()))
    tiers = sorted(set(TIER.get(l, 4) for l in leagues))
    li, ti = {l: i for i, l in enumerate(leagues)}, {t: i for i, t in enumerate(tiers)}
    nL, nT = len(leagues), len(tiers)
    out = {}
    months = pd.period_range(games["date"].min().to_period("M"), games["date"].max().to_period("M"), freq="M")
    for mo in months:
        d = intl[intl["date"] < mo.start_time.tz_localize("UTC")]
        if len(d) < 200:
            continue
        n = len(d)
        X = np.zeros((n, 2 + nT + nL))
        X[:, 0] = d["diff_rating"].to_numpy() / 100.0
        X[:, 1] = 1.0
        for j, (a, b) in enumerate(zip(d["hb"], d["hr"])):
            X[j, 2 + ti[TIER.get(a, 4)]] += 1; X[j, 2 + ti[TIER.get(b, 4)]] -= 1
            X[j, 2 + nT + li[a]] += 1; X[j, 2 + nT + li[b]] -= 1
        age = (mo.start_time.tz_localize("UTC") - d["date"]).dt.days.to_numpy()
        sw = 0.5 ** (age / halflife_days)
        y = d["blue_win"].to_numpy(float)
        pen = np.r_[0.0, 0.0, np.full(nT, 0.1), np.full(nL, lam)]
        w = np.zeros(X.shape[1])
        for _ in range(25):
            p = 1 / (1 + np.exp(-X @ w))
            H = X.T @ (X * (sw * p * (1 - p))[:, None]) + np.diag(pen) + 1e-6 * np.eye(len(w))
            w += np.linalg.solve(H, X.T @ (sw * (y - p)) - pen * w)
        off = {l: w[2 + ti[TIER.get(l, 4)]] + w[2 + nT + li[l]] for l in leagues}
        base = np.mean(list(off.values()))
        out[mo] = {l: v - base for l, v in off.items()}
    last = out[max(out)]
    top = sorted(last.items(), key=lambda kv: -kv[1])
    print("league offsets (latest month, logit units, top/bottom 6):", [(l, round(v, 2)) for l, v in top[:6]],
          [(l, round(v, 2)) for l, v in top[-6:]])
    return out


def xfer_sums(targets: pd.DataFrame, pg: pd.DataFrame, offs: dict) -> pd.DataFrame:
    """Per game: sum over each side's movers of (origin offset - new league offset) x
    (1 - games here / MOVER_GAMES); diff blue - red. Same mover logic as mover_counts."""
    from lolbot.gbm import INTERNATIONAL as INTL
    dom = pg[~pg["league"].isin(INTL)][["player_key", "date", "league"]].sort_values("date").copy()
    dom["prev_league"] = dom.groupby("player_key")["league"].shift(1)
    dom["moved"] = dom["prev_league"].notna() & (dom["prev_league"] != dom["league"])
    dom["move_id"] = dom.groupby("player_key")["moved"].cumsum()
    dom["n_here"] = dom.groupby(["player_key", "move_id"]).cumcount() + 1
    dom["from_league"] = dom.groupby(["player_key", "move_id"])["prev_league"].transform("first")
    t = targets.dropna(subset=["player_key"]).sort_values("date")
    m = pd.merge_asof(t, dom.rename(columns={"league": "last_league"})[
        ["player_key", "date", "last_league", "n_here", "from_league"]].sort_values("date"),
        on="date", by="player_key", direction="backward", allow_exact_matches=False)
    moving_now = m["last_league"].notna() & (m["last_league"] != m["league"])
    recent = (m["last_league"] == m["league"]) & m["from_league"].notna() & (m["n_here"] < MOVER_GAMES)
    origin = np.where(moving_now, m["last_league"], np.where(recent, m["from_league"], None))
    n_here = np.where(moving_now, 0, m["n_here"].fillna(0))
    fade = np.clip(1 - n_here / MOVER_GAMES, 0, 1)
    mo = m["date"].dt.tz_convert(None).dt.to_period("M")
    months = sorted(offs)
    val = np.zeros(len(m))
    for i, (o, lg, p, mv) in enumerate(zip(origin, m["league"], mo, (moving_now | recent) & ~m["league"].isin(INTL))):
        if not mv or o is None:
            continue
        k = p if p in offs else max([x for x in months if x <= p], default=None)
        if k is None:
            continue
        val[i] = (offs[k].get(o, 0.0) - offs[k].get(lg, 0.0)) * fade[i]
    m["xfer"] = val
    c = m.groupby(["gameid", "side"])["xfer"].sum()
    b = c.xs("Blue", level="side")
    r = c.xs("Red", level="side").reindex(b.index).fillna(0)
    return pd.DataFrame({"gameid": b.index, "diff_xfer": (b - r).to_numpy()})


def xfer_features(games: pd.DataFrame) -> pd.DataFrame:
    """H17: league-strength scale for transfers. Actual lineups for every game; previous /
    roster-adjusted lineups for series first games (extra_features_xfer_<kind>)."""
    from lolbot.lineups import POS, last_lineups, roster_adjusted
    offs = league_offsets(games)
    pg = pd.read_parquet(PROC / "player_games.parquet", columns=["player_key", "date", "league", "team_key"])
    long = []
    for side, s in (("Blue", "blue"), ("Red", "red")):
        x = games[["gameid", "date", "league"] + [f"{s}_{p}" for p in POS]].melt(
            id_vars=["gameid", "date", "league"], value_name="player_key").drop(columns="variable")
        long.append(x.assign(side=side))
    actual = xfer_sums(pd.concat(long), pg, offs)
    first = games.sort_values(["date", "game"]).drop_duplicates("series_id")
    is_first = games["gameid"].isin(set(first["gameid"]))
    lg = games.set_index("gameid")["league"]
    last = last_lineups(games, is_first)
    for kind in ("last", "roster"):
        tl = last
        if kind == "roster":
            tl = roster_adjusted(last, pd.read_parquet(PROC.parent / "leaguepedia" / "roster_changes.parquet"),
                                 pd.read_parquet(PROC / "player_games.parquet"), 6.0)
        tl = tl.assign(league=tl["gameid"].map(lg))
        alt = xfer_sums(tl[["gameid", "side", "date", "league", "player_key"]], pg, offs)
        full = actual.set_index("gameid")
        full.loc[alt["gameid"].to_numpy(), "diff_xfer"] = alt["diff_xfer"].to_numpy()
        full.reset_index().to_parquet(PROC / f"extra_features_xfer_{kind}.parquet", index=False)
        print(f"xfer ({kind} lineups for series first games): written")
    return actual


FORM_COLS = ["winrate", "gd10", "gd15", "xpd15", "csd15", "gd20", "fb", "fd", "fh", "ft", "fbaron",
             "drag_share", "baron_share", "tower_diff", "kpm", "dpm_deaths", "minutes", "vspm", "wcpm",
             "dmg_pm", "gpm", "cspm"]


def _form_share(pg: pd.DataFrame) -> dict:
    """team -> DataFrame (index gameid, columns player_key): each player's recency-weighted
    share of the team's PREVIOUS games (same halflife as team form), 0 if never played."""
    from lolbot.features import HALFLIFE
    out = {}
    for team, d in pg[["team_key", "gameid", "date", "player_key"]].dropna().groupby("team_key", sort=False):
        order = d.drop_duplicates("gameid").sort_values(["date", "gameid"])["gameid"]
        ind = (d.assign(v=1.0).pivot_table(index="gameid", columns="player_key", values="v", aggfunc="max")
               .reindex(order).fillna(0.0))
        out[team] = ind.shift(1).ewm(halflife=HALFLIFE, ignore_na=True).mean().fillna(0.0)
    return out


def _overlap(lineups: pd.DataFrame, share: dict) -> pd.Series:
    """lineups: gameid, side, team_key, player_key (long). Sum of the players' form shares."""
    vals = []
    for r in lineups.itertuples(index=False):
        s = share.get(r.team_key)
        v = 0.0
        if s is not None and r.gameid in s.index and r.player_key in s.columns:
            v = float(s.at[r.gameid, r.player_key])
        vals.append(v)
    return lineups.assign(v=vals).groupby(["gameid", "side"])["v"].sum()


def formdecay_features(games: pd.DataFrame) -> pd.DataFrame:
    """H15: team-form differences with each team's form shrunk toward a running league mean
    by (form overlap / 5), form overlap = sum over the lineup of each player's recency-
    weighted share of the team's previous games. Actual lineups for every game; previous /
    roster-adjusted lineups for series first games (extra_features_formdecay_<kind>)."""
    from lolbot.lineups import POS, last_lineups, roster_adjusted
    gf = pd.read_parquet(PROC / "game_features.parquet",
                         columns=["gameid", "date", "league"] + [f"{s}_{c}" for s in ("blue", "red") for c in FORM_COLS])
    gf = gf.sort_values(["date", "gameid"]).reset_index(drop=True)
    # running league mean of team-form values, from earlier games only (ewm over team-games)
    long = pd.concat([gf[["gameid", "date", "league"]].assign(**{c: gf[f"{s}_{c}"] for c in FORM_COLS})
                      for s in ("blue", "red")]).sort_values(["date", "gameid"], kind="stable")
    mu = (long.groupby("league", sort=False)[FORM_COLS].transform(lambda x: x.shift(1).ewm(halflife=500, ignore_na=True).mean()))
    mu["gameid"] = long["gameid"].to_numpy()
    mu = mu.groupby("gameid")[FORM_COLS].first().reindex(gf["gameid"])
    pg = pd.read_parquet(PROC / "player_games.parquet", columns=["team_key", "gameid", "date", "player_key", "side"])
    share = _form_share(pg)
    team_of = {(g, s): t for g, s, t in zip(games["gameid"], ["Blue"] * len(games), games["blue_key"])}
    team_of.update({(g, "Red"): t for g, t in zip(games["gameid"], games["red_key"])})

    def build(ov: pd.Series, ids=None) -> pd.DataFrame:
        x = gf if ids is None else gf[gf["gameid"].isin(ids)]
        m = mu.loc[x["gameid"]].to_numpy()
        ob = np.array([ov.get((g, "Blue"), np.nan) for g in x["gameid"]]) / 5.0
        orr = np.array([ov.get((g, "Red"), np.nan) for g in x["gameid"]]) / 5.0
        ob, orr = np.clip(np.nan_to_num(ob, nan=1.0), 0, 1), np.clip(np.nan_to_num(orr, nan=1.0), 0, 1)
        out = pd.DataFrame({"gameid": x["gameid"].to_numpy()})
        for j, c in enumerate(FORM_COLS):
            b = x[f"blue_{c}"].to_numpy() - m[:, j]
            r = x[f"red_{c}"].to_numpy() - m[:, j]
            out[f"diff_{c}"] = np.nan_to_num(b, nan=0.0) * ob - np.nan_to_num(r, nan=0.0) * orr
            out.loc[np.isnan(b) & np.isnan(r), f"diff_{c}"] = np.nan
        out["diff_form_overlap"] = (ob - orr) * 5
        return out

    act = pg.assign(team_key=pg["team_key"])[["gameid", "side", "team_key", "player_key"]]
    actual = build(_overlap(act, share))
    print(f"formdecay: actual-lineup form overlap: mean {actual['diff_form_overlap'].abs().mean():.3f} (abs diff)")
    first = games.sort_values(["date", "game"]).drop_duplicates("series_id")
    is_first = games["gameid"].isin(set(first["gameid"]))
    last = last_lineups(games, is_first)
    for kind in ("last", "roster"):
        tl = last
        if kind == "roster":
            tl = roster_adjusted(last, pd.read_parquet(PROC.parent / "leaguepedia" / "roster_changes.parquet"),
                                 pd.read_parquet(PROC / "player_games.parquet"), 6.0)
        tl = tl[tl["player_key"].notna()].copy()
        tl["team_key"] = [team_of.get((g, s)) for g, s in zip(tl["gameid"], tl["side"])]
        alt = build(_overlap(tl[["gameid", "side", "team_key", "player_key"]], share), set(tl["gameid"]))
        full = actual.set_index("gameid")
        full.loc[alt["gameid"].to_numpy(), alt.columns[1:]] = alt.set_index("gameid").to_numpy()
        full.reset_index().to_parquet(PROC / f"extra_features_formdecay_{kind}.parquet", index=False)
        print(f"formdecay ({kind} lineups, {len(alt):,} series first games): written")
    return actual


BUILDERS = {"xfer": xfer_features, "formdecay": formdecay_features, "patch": patch_features, "schedule": schedule_features, "side": side_features, "movers": mover_features,
            "sidegn": side_gn_features, "coach": coach_features}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=list(BUILDERS) + ["all"])
    a = ap.parse_args(argv)
    games = pd.read_parquet(PROC / "games.parquet")
    for name in (BUILDERS if a.what == "all" else [a.what]):
        df = BUILDERS[name](games)
        write_parquet(df, PROC / f"extra_features_{name}.parquet")
        print(f"{name}: {len(df):,} games, columns {[c for c in df.columns if c != 'gameid']}")
        print(df.drop(columns="gameid").describe().round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
