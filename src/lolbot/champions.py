"""Champion-pool x patch-meta features (the empirical version of "read the patch notes").

A patch changes which champions win. Rather than parse patch notes, measure it: across
every pro league, each champion's win rate and pick share on the current patch so far,
shrunk toward its previous-patch strength (so the first days of a patch still have a
sensible value). Then score each player's pool -- the champions they have actually been
playing (decayed weights) -- against that meta:

  p_pool_fit    weighted mean of (champion win rate on this patch - 0.5) over the pool
  p_pool_meta   weighted mean pick share of the pool's champions on this patch
                (does the player play what the meta plays?)
  p_pool_depth  effective pool size, (sum w)^2 / sum w^2
  p_champ_fit_top  same as pool_fit but only the player's top-3 champions

Games are processed in time order and games starting at the same instant are featurised
together before any of their results are counted, so nothing leaks.
"""
from __future__ import annotations

import bisect
from collections import defaultdict

import numpy as np
import pandas as pd

SHRINK = 30.0      # pseudo-games pulling a patch win rate toward the previous patch
DECAY = 0.93       # per game played by the player: older picks count less
MIN_W = 0.05       # drop pool entries below this weight


def _patch_key(p) -> float:
    try:
        return float(p)
    except (TypeError, ValueError):
        return np.nan


def pool_features(pg: pd.DataFrame) -> pd.DataFrame:
    p = pg[["gameid", "date", "side", "player_key", "champion", "result", "patch"]].copy()
    p = p[p["champion"].notna() & p["player_key"].notna()]
    p["pk"] = p["patch"].map(_patch_key)
    p = p.sort_values(["date", "gameid"], kind="stable")

    champ_pw = defaultdict(lambda: [0.0, 0.0])     # (champ, patch) -> [wins, picks]
    patch_games = defaultdict(float)               # patch -> games
    patches: list[float] = []                      # sorted distinct patches seen
    pools: dict[str, dict[str, float]] = defaultdict(dict)

    def strength(c, pk):
        i = bisect.bisect_left(patches, pk)
        prev = patches[i - 1] if i > 0 else None
        w0, g0 = champ_pw[(c, prev)] if prev is not None else (0.0, 0.0)
        prior = (w0 + SHRINK * 0.5) / (g0 + SHRINK)
        w, g = champ_pw[(c, pk)]
        return (w + SHRINK * prior) / (g + SHRINK)

    def pick_share(c, pk):
        n = patch_games[pk]
        if n < 20:  # early in a patch fall back to the previous patch's share
            i = bisect.bisect_left(patches, pk)
            prev = patches[i - 1] if i > 0 else None
            if prev is not None and patch_games[prev] > 0:
                return champ_pw[(c, prev)][1] / patch_games[prev]
            return 0.0
        return champ_pw[(c, pk)][1] / n

    rows = []
    gid = p["gameid"].to_numpy()
    dates = p["date"].to_numpy()
    sides = p["side"].to_numpy()
    players = p["player_key"].to_numpy()
    champs = p["champion"].to_numpy()
    results = p["result"].astype(float).to_numpy()
    pks = p["pk"].to_numpy()
    n = len(p)
    i = 0
    while i < n:
        j = i
        while j < n and dates[j] == dates[i]:
            j += 1
        # 1) features for every player in this time slice, from state before it
        for k in range(i, j):
            pool = pools.get(players[k])
            pk = pks[k]
            if not pool or np.isnan(pk):
                rows.append((gid[k], sides[k], np.nan, np.nan, np.nan, np.nan))
                continue
            ws = np.fromiter(pool.values(), float)
            cs = list(pool.keys())
            st = np.array([strength(c, pk) for c in cs]) - 0.5
            sh = np.array([pick_share(c, pk) for c in cs])
            tot = ws.sum()
            top = np.argsort(-ws)[:3]
            rows.append((gid[k], sides[k], float((ws * st).sum() / tot), float((ws * sh).sum() / tot),
                         float(tot ** 2 / (ws ** 2).sum()), float((ws[top] * st[top]).sum() / ws[top].sum())))
        # 2) then count this slice's results
        seen_games = set()
        for k in range(i, j):
            pk = pks[k]
            if not np.isnan(pk):
                if pk not in champ_pw.get("_patches", ()):  # keep sorted patch list
                    idx = bisect.bisect_left(patches, pk)
                    if idx == len(patches) or patches[idx] != pk:
                        patches.insert(idx, pk)
                cw = champ_pw[(champs[k], pk)]
                cw[0] += results[k]
                cw[1] += 1
                if gid[k] not in seen_games:
                    seen_games.add(gid[k])
                    patch_games[pk] += 1
            pool = pools[players[k]]
            for c in list(pool):
                pool[c] *= DECAY
                if pool[c] < MIN_W:
                    del pool[c]
            pool[champs[k]] = pool.get(champs[k], 0.0) + 1.0
        i = j

    f = pd.DataFrame(rows, columns=["gameid", "side", "pool_fit", "pool_meta", "pool_depth", "champ_fit_top"])
    side = f.groupby(["gameid", "side"]).agg(p_pool_fit=("pool_fit", "mean"), p_pool_meta=("pool_meta", "mean"),
                                             p_pool_depth=("pool_depth", "mean"),
                                             p_champ_fit_top=("champ_fit_top", "mean"))
    return side.reset_index()
