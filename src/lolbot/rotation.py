"""H16 rotation risk: probability-weighted lineups for series first games.

For each team and role at a series' first game, every player who started that role for the
team has a recency-weighted share of the team's previous starts there (halflife 8 games, as
team form). The assumed starter `a` is the roster-adjusted lineup's player. The most likely
alternative `b` is the other player with the largest share who started for the team within
the last 30 days. q = share_b / (share_a + share_b); q = 0 when `a` comes from an announced
roster move (share_a = 0), trusting the announcement.

  diag      calibration of q against who actually started (2024-25 and 2026)
  frames    one lineup frame per (side, role) swap: game_features_rot_<side>_<role>lineup
  mix       probability-weighted mixture of <name>roster and <name>rot_* game predictions,
            series-calibrated as <name>mix (paired with `lolbot.trials --kind mix`)

    python -m lolbot.rotation diag|frames|mix [--name trrot]
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from lolbot.lineups import POS, last_lineups, roster_adjusted
from lolbot.ratings import PROC, ROOT

HALFLIFE = 8
RECENT_DAYS = 30
SIDES = ("Blue", "Red")


def role_shares(pg: pd.DataFrame) -> dict:
    """(team, role) -> (DataFrame index gameid [team's games in order], columns player:
    recency-weighted share of PREVIOUS starts at that role; Series gameid -> date;
    DataFrame of each player's last start date before each game)."""
    out = {}
    d0 = pg[["team_key", "gameid", "date", "position", "player_key"]].dropna()
    for (team, role), d in d0.groupby(["team_key", "position"], sort=False):
        order = d.drop_duplicates("gameid").sort_values(["date", "gameid"])
        ind = (d.assign(v=1.0).pivot_table(index="gameid", columns="player_key", values="v", aggfunc="max")
               .reindex(order["gameid"]).fillna(0.0))
        share = ind.shift(1).ewm(halflife=HALFLIFE, ignore_na=True).mean().fillna(0.0)
        dates = order.set_index("gameid")["date"]
        last = ind.mul(dates.loc[ind.index].dt.as_unit("ns").astype("int64").to_numpy().astype(float), axis=0).replace(0, np.nan)
        last = last.shift(1).ffill()  # each player's last start (ns) strictly before the game
        out[(team, role)] = (share, dates, last)
    return out


def candidates(tl: pd.DataFrame, shares: dict, new_players: set) -> pd.DataFrame:
    """tl: assumed lineups (gameid, side, date, team_key, position, player_key). Adds alt
    player b and q per row. `new_players`: (gameid, side, player) added by roster moves."""
    alts, qs = [], []
    for r in tl.itertuples(index=False):
        b, q = None, 0.0
        s = shares.get((r.team_key, r.position))
        if s is not None:
            share, dates, last = s
            gid = r.gameid if r.gameid in share.index else None  # backtest: the team's own game row
            if gid is not None:
                row = share.loc[gid]
                lr = last.loc[gid]
                sa = float(row.get(r.player_key, 0.0)) if isinstance(r.player_key, str) else 0.0
                recent = lr[(r.date.value - lr) <= RECENT_DAYS * 86400e9].index
                cand = row.drop(labels=[r.player_key], errors="ignore")
                cand = cand[cand.index.isin(recent) & (cand > 0)]
                if len(cand) and (r.gameid, r.side, r.player_key) not in new_players:
                    b = cand.idxmax()
                    sb = float(cand.max())
                    q = sb / (sa + sb) if sa + sb > 0 else 0.0
        alts.append(b)
        qs.append(q)
    return tl.assign(alt=alts, q=qs)


def _inputs(lead_h: float = 6.0):
    games = pd.read_parquet(PROC / "games.parquet")
    pg = pd.read_parquet(PROC / "player_games.parquet")
    first = games.sort_values(["date", "game"]).drop_duplicates("series_id")
    is_first = games["gameid"].isin(set(first["gameid"]))
    last = last_lineups(games, is_first)
    rc = pd.read_parquet(ROOT / "data" / "leaguepedia" / "roster_changes.parquet")
    tl = roster_adjusted(last, rc, pg, lead_h)
    prev = set(zip(last["gameid"], last["side"], last["player_key"]))
    new = {(g, s, p) for g, s, p in zip(tl["gameid"], tl["side"], tl["player_key"]) if (g, s, p) not in prev}
    tl = tl[tl["player_key"].notna()].copy()
    return games, pg, tl, new


def diag() -> pd.DataFrame:
    games, pg, tl, new = _inputs()
    c = candidates(tl, role_shares(pg), new)
    act = pg[["gameid", "side", "position", "player_key"]].rename(columns={"player_key": "actual"})
    c = c.merge(act, on=["gameid", "side", "position"], how="left")
    c["a_starts"] = c["actual"] == c["player_key"]
    c["b_starts"] = c["actual"] == c["alt"]
    c["year"] = c["date"].dt.year
    print("rows (team-role at series first games):", len(c), "| assumed starter right:", f"{c['a_starts'].mean():.1%}",
          "| an alternative exists:", f"{c['alt'].notna().mean():.1%}")
    c["qbin"] = pd.cut(c["q"], [-0.01, 0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0])
    for per, m in (("2024-25", c["year"].isin([2024, 2025])), ("2026", c["year"] == 2026)):
        t = c[m].groupby("qbin", observed=True).agg(n=("q", "size"), mean_q=("q", "mean"),
                                                    b_starts=("b_starts", "mean"), a_starts=("a_starts", "mean"))
        print(f"\n{per}: q vs who started\n" + t.round(3).to_string())
    return c


def calibrate_q(c: pd.DataFrame, until_year: int = 2023) -> pd.Series:
    """P(alternative starts) from q, logistic fit on rows up to `until_year` only (before the
    2024-25 gate). Returns calibrated probabilities (0 where there is no alternative)."""
    from sklearn.linear_model import LogisticRegression
    fit = c[(c["date"].dt.year <= until_year) & c["alt"].notna()]
    lr = LogisticRegression().fit(fit[["q"]].to_numpy(), fit["b_starts"].to_numpy())
    print(f"q calibration fitted on {len(fit):,} rows <= {until_year}: P(b) = sigmoid({lr.intercept_[0]:.2f} + "
          f"{lr.coef_[0][0]:.2f} q)")
    p = lr.predict_proba(c[["q"]].to_numpy())[:, 1]
    return pd.Series(np.where(c["alt"].notna(), p, 0.0), index=c.index)


def _frame(tl: pd.DataFrame, prev_sets: dict, games, gf, states, first_ids) -> pd.DataFrame:
    """Lineup frame for series first games from assumed lineups (same steps as
    lineups.build_lastlineup: player features, hybrid ratings with the lineup, overlap)."""
    from lolbot.lineups import _best_hybrid, lineup_features
    from lolbot.ratings import run_hybrid
    lf = lineup_features(states, tl)
    alt = {}
    for (gid, side), d in tl.groupby(["gameid", "side"]):
        alt.setdefault(gid, [[], []])[0 if side == "Blue" else 1] = d["player_key"].tolist()
    hp = run_hybrid(games, _best_hybrid(), alt_lineups={k: tuple(v) for k, v in alt.items()})
    out = gf[gf["gameid"].isin(first_ids)].copy()
    pcols = [c for c in lf.columns if c.startswith("p_")]
    for side, pre in (("Blue", "blue"), ("Red", "red")):
        x = lf[lf["side"] == side].set_index("gameid")[pcols]
        x.columns = [f"{pre}_{c}" for c in pcols]
        out = out.drop(columns=[c for c in x.columns if c in out.columns]).merge(
            x, left_on="gameid", right_index=True, how="left")
    for c in pcols:
        out[f"diff_{c}"] = out[f"blue_{c}"] - out[f"red_{c}"]
    cur = tl.groupby(["gameid", "side"])["player_key"].agg(set)
    ov = {k: float(len(v & prev_sets.get(k, set()))) for k, v in cur.items()}
    out["blue_p_overlap_prev"] = [ov.get((g, "Blue"), 5.0) for g in out["gameid"]]
    out["red_p_overlap_prev"] = [ov.get((g, "Red"), 5.0) for g in out["gameid"]]
    out["diff_p_overlap_prev"] = out["blue_p_overlap_prev"] - out["red_p_overlap_prev"]
    h = hp.set_index("gameid")[["s_blue_alt", "s_red_alt"]]
    out = out.merge(h, left_on="gameid", right_index=True, how="left")
    out["diff_rating"] = out["s_blue_alt"] - out["s_red_alt"]
    return out.drop(columns=["s_blue_alt", "s_red_alt"])


def frames() -> None:
    from lolbot.lineups import player_states
    games, pg, tl, new = _inputs()
    gf = pd.read_parquet(PROC / "game_features.parquet")
    c = candidates(tl, role_shares(pg), new)
    act = pg[["gameid", "side", "position", "player_key"]].rename(columns={"player_key": "actual"})
    c = c.merge(act, on=["gameid", "side", "position"], how="left")
    c["b_starts"] = (c["actual"] == c["alt"]).astype(float)
    c["p_alt"] = calibrate_q(c)
    c.drop(columns=["actual"]).to_parquet(PROC / "rotation_candidates.parquet", index=False)
    first = games.sort_values(["date", "game"]).drop_duplicates("series_id")
    first_ids = set(first["gameid"])
    last = last_lineups(games, games["gameid"].isin(first_ids))
    prev_sets = last[last["player_key"].notna()].groupby(["gameid", "side"])["player_key"].agg(set).to_dict()
    states = player_states(pg)
    for side in SIDES:
        for role in POS:
            swap = (c["side"] == side) & (c["position"] == role) & c["alt"].notna()
            tk = c[["gameid", "side", "date", "team_key", "position", "player_key"]].copy()
            tk.loc[swap, "player_key"] = c.loc[swap, "alt"]
            out = _frame(tk, prev_sets, games, gf, states, first_ids)
            path = PROC / f"game_features_rot_{side.lower()}_{role}lineup.parquet"
            out.to_parquet(path, index=False)
            print(f"{side} {role}: {swap.sum():,} first games swapped -> {path.name}", flush=True)


def mix(name: str) -> pd.DataFrame:
    """Probability-weighted mixture over the roster lineup and the 10 single-role swaps
    (independent swaps; multi-swap lineups dropped, weights renormalised)."""
    from lolbot.ratings import calibrate_series, series_raw
    c = pd.read_parquet(PROC / "rotation_candidates.parquet")
    base = pd.read_parquet(PROC / f"{name}roster_game_preds.parquet").set_index("gameid")
    kinds = [(s, r) for s in SIDES for r in POS]
    P = c.pivot_table(index="gameid", columns=["side", "position"], values="p_alt", aggfunc="max").reindex(
        columns=pd.MultiIndex.from_tuples(kinds)).fillna(0.0)
    P = P.reindex(base.index).fillna(0.0)
    q = P.to_numpy()
    none = np.prod(1 - q, axis=1)
    w = q * (none[:, None] / np.clip(1 - q, 1e-9, None))   # exactly one swap
    tot = none + w.sum(axis=1)
    w0, w = none / tot, w / tot[:, None]
    out = base.copy()
    for col in ("p_blue", "p_blue_neutral"):
        acc = w0 * base[col].to_numpy()
        for j, (s, r) in enumerate(kinds):
            pk = pd.read_parquet(PROC / f"{name}rot_{s.lower()}_{r}_game_preds.parquet").set_index("gameid")[col]
            acc = acc + w[:, j] * pk.reindex(base.index).to_numpy()
        out[col] = acc
    print(f"mixture: {(w0 < 0.999).sum():,} games with a rotation weight; mean weight off the roster lineup "
          f"{1 - w0[w0 < 0.999].mean():.3f}")
    out = out.reset_index()
    out.to_parquet(PROC / f"{name}mix_game_preds.parquet", index=False)
    series = pd.read_parquet(PROC / "series.parquet")
    sp = calibrate_series(series_raw(out, series), side_neutral=True)
    sp.to_parquet(PROC / f"{name}mix_series_preds.parquet", index=False)
    print(f"wrote {name}mix_series_preds.parquet")
    return sp


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["diag", "frames", "mix"])
    ap.add_argument("--name", default="trrot")
    a = ap.parse_args(argv)
    if a.what == "diag":
        diag()
    elif a.what == "frames":
        frames()
    else:
        mix(a.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
