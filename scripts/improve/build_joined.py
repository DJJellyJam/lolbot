"""The 2026 tables with the joined team names, to see how far predictions move (no results are scored).  -> data/search/b26j"""
import os, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "data" / "search"
PROC, PREP = S / "b26j" / "proc", S / "b26j" / "prep"
os.environ.update(LOLBOT_SEARCH_PROC=str(PROC), LOLBOT_SEARCH_PREP=str(PREP), LOLBOT_SEARCH_END="2027-01-01")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "search")]
import pandas as pd
from lolbot import data, extra_features, ratings, team_ids
import run as R
R.low_priority()
for d in (PROC, PREP):
    d.mkdir(parents=True, exist_ok=True)
rd = lambda n: pd.read_parquet(S / "proc26" / f"{n}.parquet")
rc = rd("roster_changes")
tg, pg, e = team_ids.apply(rd("team_games").drop(columns="series_id", errors="ignore"), rd("player_games"), rc, log=False)
print("joined", sum(x["join"] for x in e))
g = data.build_games(tg, pg)
s = data.build_series(g)
for n, d in (("team_games", tg.merge(g[["gameid", "series_id"]], on="gameid", how="left")), ("player_games", pg), ("series", s), ("games", g), ("roster_changes", rc)):
    d.to_parquet(PROC / f"{n}.parquet", index=False)
shutil.copy2(ROOT / "data/processed/hybrid_tuning.csv", PROC)
ratings.PROC = extra_features.PROC = PROC
r0 = pd.read_csv(PROC / "hybrid_tuning.csv").sort_values("logloss").iloc[0]
HP = ratings.HybridParams
ratings.run_hybrid(g, HP(**{k: type(getattr(HP(), k))(r0[k]) for k in ratings.asdict(HP())})).to_parquet(PROC / "hybrid_game_preds.parquet", index=False)
import prep
prep.base(); prep.team(4); prep.player(70)
print("built", flush=True)
