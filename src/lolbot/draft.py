"""Draft and ban variables from Oracle's Elixir picks and bans (H10-H13).

Team rows carry ban1-5 = bans made BY that team; player rows carry the champion played.
Games are processed in time order (games at the same instant are featurised before any of
them is counted). For every player-game we store the player's state AFTER that game; any
lineup at any time (actual, previous, roster-adjusted) reads each player's state from his
last game strictly before - the same convention as lineups.player_states.

Pre-draft player state (series and game-1 bets):
  absorb      recency-weighted mean number of ENEMY bans per game spent on the player's
              top-3 champions (top-3 by recency-weighted picks before that game)
  res_win     ban resilience: shrunk mean of (win - expected) in games where one of his
              top-2 champions was banned, minus the same in games where both were available
  res_gd      the same for gold difference at 15 (thousands)
  mdepth      meta-weighted pool depth: champions played well recently (decayed games >= 1,
              shrunk win rate >= 50%), each weighted by its strength on the current patch / 0.5
  depth_good  the unweighted count of those champions (overlap check)

Post-draft per player-game (per-map markets), pre-game values for the champion picked:
  on_games, on_wr, on_strength, on_top3, banned_off_best

    python -m lolbot.draft build        -> extra_features_{absorb,resil,mdepth}[_last|_roster].parquet,
                                           draft_post.parquet
    python -m lolbot.draft overlap      -> correlation with existing features
    python -m lolbot.draft postmodel    -> H13 post-draft model, walk-forward
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

from lolbot.ratings import PROC, ROOT

PICK_DECAY = 0.93   # per player game, for "top champions"
CH_DECAY = 0.95     # per player game, for games/wins on each champion
EWM_A = 0.1         # ban absorption EWM weight
RES_DECAY = 0.97    # per player game, for resilience sums
RES_PRIOR = 5.0
SHRINK = 30.0       # champion patch win rate shrink toward the previous patch


def _pk(p):
    try:
        return float(p)
    except (TypeError, ValueError):
        return np.nan


def build_states() -> tuple[pd.DataFrame, pd.DataFrame]:
    pg = pd.read_parquet(PROC / "player_games.parquet",
                         columns=["gameid", "date", "side", "position", "player_key", "team_key", "champion",
                                  "result", "golddiffat15", "patch"])
    pg = pg[pg["position"] != "team"].dropna(subset=["player_key", "champion"])
    tg = pd.read_parquet(PROC / "team_games.parquet", columns=["gameid", "side"] + [f"ban{i}" for i in range(1, 6)])
    bans = {(g, s): {b for b in bs if isinstance(b, str) and b} for g, s, *bs in tg.itertuples(index=False)}
    hp = pd.read_parquet(PROC / "hybrid_game_preds.parquet", columns=["gameid", "p_blue"]).set_index("gameid")["p_blue"]
    pg["p_exp"] = np.where(pg["side"] == "Blue", pg["gameid"].map(hp), 1 - pg["gameid"].map(hp))
    pg["pk"] = pg["patch"].map(_pk)
    pg = pg.sort_values(["date", "gameid"], kind="stable")

    champ = defaultdict(lambda: [0.0, 0.0])          # (champ, patch) -> wins, picks
    patches: list[float] = []
    pick_w = defaultdict(dict)                        # player -> champ -> weight
    ch_g = defaultdict(dict)                          # player -> champ -> decayed games
    ch_w = defaultdict(dict)                          # player -> champ -> decayed wins
    absorb = {}
    absorb_n = defaultdict(int)
    res = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])   # nb, rb, gb, na, ra, ga

    def strength(c, pk):
        import bisect
        i = bisect.bisect_left(patches, pk)
        prev = patches[i - 1] if i > 0 else None
        w0, g0 = champ[(c, prev)] if prev is not None else (0.0, 0.0)
        prior = (w0 + SHRINK * 0.5) / (g0 + SHRINK)
        w, g = champ[(c, pk)]
        return (w + SHRINK * prior) / (g + SHRINK)

    def top(p, k):
        d = pick_w[p]
        return [c for c, _ in sorted(d.items(), key=lambda x: -x[1])[:k]]

    post_rows, state_rows = [], []
    for date, batch in pg.groupby("date", sort=True):
        recs = list(batch.itertuples(index=False))
        pre = []
        for r in recs:  # 1) pre-game values for everyone in this instant
            p = r.player_key
            t3 = top(p, 3)
            opp = "Red" if r.side == "Blue" else "Blue"
            enemy = bans.get((r.gameid, opp), set())
            allb = enemy | bans.get((r.gameid, r.side), set())
            g_on = ch_g[p].get(r.champion, 0.0)
            w_on = ch_w[p].get(r.champion, 0.0)
            pre.append((r, t3, enemy, allb))
            post_rows.append((r.gameid, r.side, r.position, p, g_on, (w_on + 1) / (g_on + 2),
                              strength(r.champion, r.pk), float(r.champion in t3),
                              float(bool(t3) and t3[0] in allb)))
        for r, t3, enemy, allb in pre:  # 2) update with this instant's results
            p = r.player_key
            hits = float(sum(c in enemy for c in t3))
            if t3:
                absorb[p] = hits if p not in absorb else (1 - EWM_A) * absorb[p] + EWM_A * hits
                absorb_n[p] += 1
            win = float(r.result)
            resid = win - r.p_exp if pd.notna(r.p_exp) else 0.0
            gd = (r.golddiffat15 / 1000.0) if pd.notna(r.golddiffat15) else 0.0
            s = res[p]
            for i in range(6):
                s[i] *= RES_DECAY
            if len(t3) >= 2:
                if t3[0] in allb or t3[1] in allb:
                    s[0] += 1; s[1] += resid; s[2] += gd
                else:
                    s[3] += 1; s[4] += resid; s[5] += gd
            d = pick_w[p]
            for c in list(d):
                d[c] *= PICK_DECAY
                if d[c] < 0.02:
                    del d[c]
            d[r.champion] = d.get(r.champion, 0.0) + 1.0
            cg, cw = ch_g[p], ch_w[p]
            for c in list(cg):
                cg[c] *= CH_DECAY
                cw[c] *= CH_DECAY
                if cg[c] < 0.05:
                    del cg[c], cw[c]
            cg[r.champion] = cg.get(r.champion, 0.0) + 1.0
            cw[r.champion] = cw.get(r.champion, 0.0) + win
        for r, *_ in pre:  # champion patch stats after the instant
            if pd.notna(r.pk):
                if not patches or r.pk not in patches:
                    import bisect
                    bisect.insort(patches, r.pk)
                cs = champ[(r.champion, r.pk)]
                cs[0] += float(r.result)
                cs[1] += 1.0
        for r, *_ in pre:  # 3) state after the game
            p = r.player_key
            s = res[p]
            good = [c for c, g_ in ch_g[p].items() if g_ >= 1.0 and (ch_w[p][c] + 1) / (g_ + 2) >= 0.5]
            md = sum(strength(c, r.pk) / 0.5 for c in good) if pd.notna(r.pk) else float(len(good))
            n = absorb_n[p]
            state_rows.append((p, date, absorb.get(p, np.nan) * n / (n + 5) if n else np.nan,
                               s[1] / (s[0] + RES_PRIOR) - s[4] / (s[3] + RES_PRIOR),
                               s[2] / (s[0] + RES_PRIOR) - s[5] / (s[3] + RES_PRIOR),
                               md, float(len(good))))
    post = pd.DataFrame(post_rows, columns=["gameid", "side", "position", "player_key", "on_games", "on_wr",
                                            "on_strength", "on_top3", "banned_off_best"])
    states = pd.DataFrame(state_rows, columns=["player_key", "date", "absorb", "res_win", "res_gd", "mdepth",
                                               "depth_good"])
    return states, post


STATE_COLS = ["absorb", "res_win", "res_gd", "mdepth", "depth_good"]


def lineup_states(states: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """targets: gameid, side, date, player_key -> team aggregates per (gameid, side)."""
    t = targets.dropna(subset=["player_key"]).sort_values("date")
    m = pd.merge_asof(t, states.sort_values("date"), on="date", by="player_key", direction="backward",
                      allow_exact_matches=False)
    agg = m.groupby(["gameid", "side"]).agg(absorb=("absorb", "sum"), res_win=("res_win", "mean"),
                                             res_gd=("res_gd", "mean"), mdepth=("mdepth", "mean"),
                                             depth_good=("depth_good", "mean"))
    b = agg.xs("Blue", level="side")
    r = agg.xs("Red", level="side").reindex(b.index)
    out = pd.DataFrame({"gameid": b.index})
    for c in STATE_COLS:
        out[f"diff_d_{c}"] = (b[c] - r[c]).to_numpy()
    return out


GROUPS = {"absorb": ["diff_d_absorb"], "resil": ["diff_d_res_win", "diff_d_res_gd"], "mdepth": ["diff_d_mdepth"]}


def build() -> None:
    from lolbot.lineups import POS, last_lineups, roster_adjusted
    states, post = build_states()
    states.to_parquet(PROC / "draft_states.parquet", index=False)
    post.to_parquet(PROC / "draft_post.parquet", index=False)
    print(f"draft states {len(states):,}, post-draft rows {len(post):,}")
    games = pd.read_parquet(PROC / "games.parquet")
    long = []
    for side, s in (("Blue", "blue"), ("Red", "red")):
        x = games[["gameid", "date"] + [f"{s}_{p}" for p in POS]].melt(id_vars=["gameid", "date"],
                                                                     value_name="player_key").drop(columns="variable")
        long.append(x.assign(side=side))
    actual = lineup_states(states, pd.concat(long))
    actual.to_parquet(PROC / "draft_actual.parquet", index=False)
    first = games.sort_values(["date", "game"]).drop_duplicates("series_id")
    is_first = games["gameid"].isin(set(first["gameid"]))
    last = last_lineups(games, is_first)
    kinds = {"last": last}
    rcf = ROOT / "data" / "leaguepedia" / "roster_changes.parquet"
    if rcf.exists():
        kinds["roster"] = roster_adjusted(last, pd.read_parquet(rcf), pd.read_parquet(PROC / "player_games.parquet"), 6.0)
    alts = {k: lineup_states(states, v[["gameid", "side", "date", "player_key"]]) for k, v in kinds.items()}
    for name, cols in GROUPS.items():
        actual[["gameid"] + cols].to_parquet(PROC / f"extra_features_{name}.parquet", index=False)
        for k, a in alts.items():
            full = actual[["gameid"] + cols].set_index("gameid")
            ai = a.set_index("gameid")[cols]
            full.loc[ai.index.intersection(full.index)] = ai.loc[ai.index.intersection(full.index)]
            full.reset_index().to_parquet(PROC / f"extra_features_{name}_{k}.parquet", index=False)
        print(f"wrote extra_features_{name} (+ {list(alts)})")
    print(actual.drop(columns="gameid").describe().round(3).to_string())


def overlap() -> None:
    gf = pd.read_parquet(PROC / "game_features.parquet")
    d = gf.merge(pd.read_parquet(PROC / "draft_actual.parquet"), on="gameid")
    d = d[d["date"] >= "2024-01-01"]
    new = [c for c in d.columns if c.startswith("diff_d_")]
    old = ["diff_p_pool_depth", "diff_p_pool_fit", "diff_p_pool_meta", "diff_p_champ_fit_top", "diff_p_winrate",
           "diff_p_gd15", "diff_p_kda", "diff_rating", "diff_winrate", "diff_p_games_mean"]
    old = [c for c in old if c in d.columns]
    print("correlation of new draft variables with existing ones (2024+ games):")
    print(d[new + old].corr().loc[new, old + new].round(2).to_string())
    # incremental R^2 of each new variable on the old set (linear)
    from sklearn.linear_model import LinearRegression
    X = d[old].fillna(0).to_numpy()
    for c in new:
        y = d[c].fillna(0).to_numpy()
        r2 = LinearRegression().fit(X, y).score(X, y)
        print(f"  {c}: share explained by existing variables R^2 = {r2:.2f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["build", "overlap", "postmodel"])
    a = ap.parse_args(argv)
    if a.what == "build":
        build()
    elif a.what == "overlap":
        overlap()
    else:
        from lolbot.draft_post import run
        run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
