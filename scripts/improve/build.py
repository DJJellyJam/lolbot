"""Part R: processed tables and feature blocks for the 2020-25 tests, cut at 2026-01-01 when they are read. -> data/search/<name>/{proc,prep}

  python scripts/improve/build.py base          (OE's own games)
  python scripts/improve/build.py moves         (base with the older roster moves; for B1 and B2)
  python scripts/improve/build.py fill          (plus the games of 2022-25 that OE lacks in covered competitions, as stand-in rows)
"""
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
name = sys.argv[1]
BOX = ROOT / "data" / "search" / name
PROC, PREP = BOX / "proc", BOX / "prep"
os.environ.update(LOLBOT_SEARCH_PROC=str(PROC), LOLBOT_SEARCH_PREP=str(PREP), LOLBOT_SEARCH_END="2026-01-01")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "search")]
import pandas as pd  # noqa: E402

from lolbot import data, extra_features, lp_bridge as B, ratings  # noqa: E402
import run as R  # noqa: E402

CUT = pd.Timestamp("2026-01-01", tz="UTC")
H = ROOT / "data" / "leaguepedia" / "history"


def stand_ins():
    """Stand-in rows as the live code makes them. Names are mapped from the games both sources have."""
    src = ROOT / "data" / "processed"
    lg = pd.concat([pd.read_parquet(f) for f in sorted(H.glob("games_202[2-5]-*.parquet"))], ignore_index=True)
    lg = lg[lg["GameId"].notna()].drop_duplicates("GameId")
    lp = pd.concat([pd.read_parquet(f) for f in sorted(H.glob("players_202[2-5]-*.parquet"))], ignore_index=True).drop_duplicates(["GameId", "Side", "Role", "Link"])
    lg["champ_key"] = [B._champ_key((str(a) + "," + str(b)).split(",")) for a, b in zip(lg["Team1Picks"], lg["Team2Picks"])]
    gm = pd.read_parquet(src / "games.parquet", filters=[("date", "<", CUT), ("date", ">=", pd.Timestamp("2021-12-25", tz="UTC"))])
    pg = pd.read_parquet(src / "player_games.parquet", columns=["gameid", "side", "position", "champion", "player_key"], filters=[("date", "<", CUT)])
    og = gm.merge(pg.groupby("gameid")["champion"].agg(B._champ_key).rename("champ_key"), on="gameid")
    m = lg.loc[lg["champ_key"].str.count(r"\|") == 9, ["GameId", "DateTime_UTC", "champ_key"]].merge(og[["gameid", "date", "champ_key"]], on="champ_key")
    m["gap"] = (m["DateTime_UTC"] - m["date"]).abs()
    m = m[m["gap"] <= pd.Timedelta(hours=36)].sort_values("gap").drop_duplicates("GameId").drop_duplicates("gameid")[["GameId", "gameid"]]
    x = m.merge(lg, on="GameId").merge(og[["gameid", "league", "blue_key", "red_key"]], on="gameid")
    top = lambda a, b: pd.DataFrame({"a": a.to_numpy(), "b": b.to_numpy()}).dropna().groupby("a")["b"].agg(lambda s: s.value_counts().index[0]).to_dict()
    team = top(pd.concat([x["Team1"], x["Team2"]]), pd.concat([x["blue_key"], x["red_key"]]))
    league = {**B.KNOWN_LEAGUES, **top(x["OverviewPage"].map(B._league_token), x["league"])}
    p = lp[lp["GameId"].isin(m["GameId"])].merge(m, on="GameId")
    p["side"], p["position"] = p["Side"].astype(str).map({"1": "Blue", "2": "Red"}), p["Role"].map(B.ROLE)
    player = top(*(p.merge(pg, on=["gameid", "side", "position"])[c] for c in ("Link", "player_key")))
    miss = lg[~lg["GameId"].isin(m["GameId"]) & lg["OverviewPage"].map(B._league_token).isin(set(league)) & lg["Winner"].isin(["1", "2"])].reset_index(drop=True)
    n0 = len(miss)
    miss = miss[~B.same_match(miss, og, team).to_numpy()]
    maps = dict(team=team, player=player, league=league, earned_gpm=json.loads((B.LP / "bridge_maps.json").read_text(encoding="utf-8"))["earned_gpm"])
    out = pd.concat([B.to_oe_rows(d, lp[lp["GameId"].isin(d["GameId"])], {**maps, "patch_gap": 0.0 if y <= 2024 else 10.0}, og) for y, d in miss.groupby(miss["DateTime_UTC"].dt.year)], ignore_index=True)
    t = out[out["position"] == "team"].drop_duplicates("gameid")
    print(f"not in OE {n0}, OE has the pair's game at that time {n0 - len(miss)}, no full scoreboard {len(miss) - len(t)}, stand-in games {len(t)}:", t["year"].value_counts().sort_index().to_dict(),
          f"; players known {out.loc[out['position'] != 'team', 'playerid'].notna().mean():.1%}")
    return out


R.low_priority()
for d in (PROC, PREP):
    d.mkdir(parents=True, exist_ok=True)
if name == "moves":  # the same games as "base"
    for f in ("team_games", "player_games", "series", "games"):
        shutil.copy2(BOX.parent / "base" / "proc" / f"{f}.parquet", PROC)
if not (PROC / "games.parquet").exists():
    raw = data.load_raw([f for f in data.raw_files() if f.name[:4] <= "2025"], include_bridge=False)
    if name == "fill":
        f = stand_ins()
        raw = pd.concat([raw, f[[c for c in f.columns if c in data.META + data.STATS + ["source_file"]]]], ignore_index=True)
        raw["date"], raw["gameid"] = pd.to_datetime(raw["date"], errors="coerce", utc=True), raw["gameid"].astype(str)
    raw = raw[raw["date"] < CUT]
    tg = data.build_team_games(raw)
    pg = data.build_player_games(raw, set(tg["gameid"]))
    g = data.build_games(tg, pg)
    s = data.build_series(g)
    for n, d in (("team_games", tg.merge(g[["gameid", "series_id"]], on="gameid", how="left")), ("player_games", pg), ("series", s), ("games", g)):
        d.to_parquet(PROC / f"{n}.parquet", index=False)
shutil.copy2(ROOT / "data/processed/hybrid_tuning.csv", PROC)
rc = pd.read_parquet(B.LP / "roster_changes.parquet")
if name == "moves":  # with the moves of 2019-07 to 2023-09 (old_moves.py)
    old = pd.concat([pd.read_parquet(f) for f in sorted((B.LP / "moves").glob("moves_*.parquet"))], ignore_index=True)
    rc = pd.concat([old[old["date"] < rc["date"].min()], rc], ignore_index=True).drop_duplicates()
rc[rc["date"] < CUT].to_parquet(PROC / "roster_changes.parquet", index=False)
ratings.PROC = extra_features.PROC = PROC
r0 = pd.read_csv(PROC / "hybrid_tuning.csv").sort_values("logloss").iloc[0]
HP = ratings.HybridParams
best = HP(**{k: type(getattr(HP(), k))(r0[k]) for k in ratings.asdict(HP())})
ratings.run_hybrid(pd.read_parquet(PROC / "games.parquet"), best).to_parquet(PROC / "hybrid_game_preds.parquet", index=False)
import prep  # noqa: E402
prep.base()
prep.team(4)
prep.player(70)
print("built", name, flush=True)
