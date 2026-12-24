"""JOB 2 prep: feature blocks for the model search. Everything is cut at 2026-01-01 when it is read: no 2026 results.

  python scripts/search/prep.py base | team <halflife> | player <halflife>
Blocks go to data/search/prep/. Row order = games sorted by date, gameid. Alt lineups (each series' first game):
'last' = the team's previous lineup, 'roster' = that plus Leaguepedia moves known 6 h before (moves exist from mid-2023).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
# Part N (adoption gates) sets these three to a frozen copy that includes 2026; the search itself never does.
PROC, OUT = Path(os.environ.get("LOLBOT_SEARCH_PROC", ROOT / "data" / "processed")), Path(os.environ.get("LOLBOT_SEARCH_PREP", ROOT / "data" / "search" / "prep"))
END = pd.Timestamp(os.environ.get("LOLBOT_SEARCH_END", "2026-01-01"), tz="UTC")
POS = ["top", "jng", "mid", "bot", "sup"]
T_HL, P_HL = (4, 6, 8, 12, 18, 28, 45), (5, 10, 16, 25, 40, 70)


def rd(name, columns=None):
    d = pd.read_parquet(PROC / f"{name}.parquet", columns=columns, filters=[("date", "<", END)])
    return d


def games():
    g = rd("games").sort_values(["date", "gameid"], kind="stable").reset_index(drop=True)
    first = g.sort_values(["date", "game"]).drop_duplicates("series_id")["gameid"]
    g["first"] = g["gameid"].isin(set(first))
    return g


def base():
    from lolbot import lineups as LU
    from lolbot.extra_features import patch_features
    from lolbot.gbm import INTERNATIONAL
    g = games()
    tg = rd("team_games", ["gameid", "side", "date", "towers", "opp_towers"])
    td = tg[tg["side"] == "Blue"].set_index("gameid")
    g["margin"] = (td["towers"] - td["opp_towers"]).abs().reindex(g["gameid"]).to_numpy(float)
    pg = rd("player_games", ["gameid", "date", "team_key", "teamname", "player_key", "playername"])
    is_first = g.set_index("gameid")["first"]
    lu = LU.last_lineups(g, g["first"])
    rc = pd.read_parquet(ROOT / "data" / "leaguepedia" / "roster_changes.parquet")
    ro = LU.roster_adjusted(lu, rc[rc["date"] < END], pg, 6.0)
    prev = lu[lu["player_key"].notna()].groupby(["gameid", "side"])["player_key"].agg(set)
    cur = ro[ro["player_key"].notna()].groupby(["gameid", "side"])["player_key"].agg(set)
    ov = pd.Series({k: float(len(v & prev.get(k, set()))) for k, v in cur.items()})
    f = g.loc[g["first"], "gameid"]
    g["ov_roster"] = np.nan
    g.loc[g["first"], "ov_roster"] = [ov.get((x, "Blue"), 5.0) - ov.get((x, "Red"), 5.0) for x in f]
    for n, d in (("last", lu), ("roster", ro)):
        d.to_parquet(OUT / f"lineup_{n}.parquet", index=False)
    pf = patch_features(g).set_index("gameid")
    for c in pf.columns:
        g[c] = pf[c].reindex(g["gameid"]).to_numpy(float)
    g["international"] = g["league"].isin(INTERNATIONAL).astype(float)
    g.to_parquet(OUT / "games.parquet", index=False)
    s = pd.read_parquet(PROC / "series.parquet", filters=[("start", "<", END)])
    s[s["best_of"].isin([1, 3, 5]) & s["a_win"].notna()].to_parquet(OUT / "series.parquet", index=False)
    print("base", len(g), "games", len(s), "series; last game", g["date"].max())


def team(hl):
    from lolbot import features as F
    F.HALFLIFE = hl
    g = games()
    f = F.team_form(rd("team_games"))
    c = [x for x in f.columns if x.startswith("f_")]
    b, r = (f[f["side"] == s].drop_duplicates("gameid").set_index("gameid")[c].reindex(g["gameid"]).to_numpy(float) for s in ("Blue", "Red"))
    pd.DataFrame(b - r, columns=[f"diff_{x[2:]}" for x in c]).to_parquet(OUT / f"team_{hl}.parquet", index=False)


def player(hl):
    from lolbot import champions, features as F, lineups as LU
    F.P_HALFLIFE = LU.P_HALFLIFE = hl
    champions.pool_features = lambda pg: pg[["gameid", "side"]].drop_duplicates()
    g = games()
    pg = rd("player_games")
    f = F.player_form(pg)
    c = [x for x in f.columns if x.startswith("p_") and not any(f"_{p}_" in x for p in POS)]

    def diff(d, cols):
        b, r = (d[d["side"] == s].set_index("gameid")[cols].reindex(g["gameid"]).to_numpy(float) for s in ("Blue", "Red"))
        return pd.DataFrame(b - r, columns=[f"diff_{x}" for x in cols])
    diff(f, c).to_parquet(OUT / f"player_{hl}_actual.parquet", index=False)
    st = LU.player_states(pg)
    for n in ("last", "roster"):
        t = pd.read_parquet(OUT / f"lineup_{n}.parquet")
        lf = LU.lineup_features(st, t[t["player_key"].notna()].drop(columns=[x for x in ("prev_date", "position") if x in t]))
        d = diff(lf, [x for x in lf.columns if x.startswith("p_")])
        d["diff_p_overlap_prev"] = np.where(g["first"], 0.0 if n == "last" else np.nan, np.nan)
        if n == "roster":
            d["diff_p_overlap_prev"] = pd.read_parquet(OUT / "games.parquet", columns=["ov_roster"])["ov_roster"].to_numpy()
        d.to_parquet(OUT / f"player_{hl}_{n}.parquet", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    w = sys.argv[1]
    base() if w == "base" else {"team": team, "player": player}[w](int(sys.argv[2]))
    print("ok", *sys.argv[1:], flush=True)
