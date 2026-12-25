"""Week replay, step 1: the data tables as they would have stood at every update of August 1-9, 2026. No results are scored.

Assumed delays (nobody recorded the real ones in 2026): a result is on Leaguepedia's schedule 15 minutes after the match ends, its scoreboard after
45 minutes; OE is 2 days behind; full updates at 12:30 and 00:30 UTC, quick updates every 20 minutes while a finished match is missing; an update
takes 6 minutes. Tables are made by the real code (lp_bridge.rows, data, ratings, bmodel); only 2026 is rebuilt, older years are taken as they are.

    python scripts/replay/states.py plan            # list the updates -> data/replay/plan.parquet
    python scripts/replay/states.py full 0/3        # every third full update (tables + training inputs)
    python scripts/replay/states.py quick 0/4
"""
import contextlib, io, json, os, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from lolbot import bmodel, data, extra_features, lp_bridge as B, ratings, team_ids
R = ROOT / "data" / "replay"
T0, T1 = pd.Timestamp("2026-08-01", tz="UTC"), pd.Timestamp("2026-08-10", tz="UTC")
RESULT, BOARD, TAKES, OE_BEHIND = (pd.Timedelta(minutes=m) for m in (15, 45, 6, 2 * 1440))
LP = ROOT / "data" / "leaguepedia"


def boards():
    g = pd.read_parquet(LP / "sb_games.parquet")
    g["end"] = g["DateTime_UTC"] + pd.to_timedelta(pd.to_numeric(g["Gamelength_Number"], errors="coerce").fillna(40), unit="m")
    return g


def match_end(g):
    return g.groupby("MatchId")["end"].max()


def plan() -> pd.DataFrame:
    from lolbot.freshguard import covered_fn
    g = boards(); cov = covered_fn()
    e = g[g["OverviewPage"].map(cov)].groupby("MatchId")["end"].max()
    e = np.sort(pd.DatetimeIndex(e[(e > T0 - pd.Timedelta(days=2)) & (e < T1)].dropna()).tz_convert(None).to_numpy())
    full = [t for d in pd.date_range(T0 - pd.Timedelta(days=1), T1, freq="D") for t in (d + pd.Timedelta(minutes=30), d + pd.Timedelta(hours=12, minutes=30)) if T0 - pd.Timedelta(hours=13) < t < T1]
    out, have = [(t, "full") for t in full], None
    for t in pd.date_range(full[0], T1, freq="20min"):
        n = int(np.searchsorted(e, (t - BOARD).tz_convert(None).to_datetime64(), side="right"))
        if t in full:
            have = n
        elif have is not None and n > have:
            out.append((t, "quick")); have = n
    p = pd.DataFrame(out, columns=["start", "kind"]).sort_values("start").reset_index(drop=True)
    p["ready"], p["name"] = p["start"] + TAKES, p["start"].dt.strftime("%m%d_%H%M")
    R.mkdir(exist_ok=True); p.to_parquet(R / "plan.parquet", index=False)
    return p


def static():
    """Rows before 2026 of today's tables, once."""
    f = R / "static"; f.mkdir(parents=True, exist_ok=True)
    for n in ("team_games", "player_games", "games"):
        if not (f / f"{n}.parquet").exists():
            d = pd.read_parquet(ROOT / f"data/processed/{n}.parquet"); d[d["date"] < pd.Timestamp("2026-01-01", tz="UTC")].to_parquet(f / f"{n}.parquet", index=False)
    if not (f / "oe26.parquet").exists():
        p = next((ROOT / "data/oracles_elixir").glob("2026_*.csv"))
        cols = pd.read_csv(p, nrows=0).columns
        d = pd.read_csv(p, usecols=[c for c in data.META + data.STATS if c in cols], low_memory=False)
        d.to_pickle(f / "oe26.pkl"); d.head(1).astype(str).to_parquet(f / "oe26.parquet")
    return f


def build(row, box: Path) -> float:
    t0, now = time.time(), row.start
    d = R / "states" / row.name_; d.mkdir(parents=True, exist_ok=True)
    f, lp = R / "static", box / "lp"; lp.mkdir(parents=True, exist_ok=True)
    G = boards(); G = G[G["end"] <= now - BOARD]
    P = pd.read_parquet(LP / "sb_players.parquet"); P = P[P["GameId"].isin(G["GameId"])]
    G.drop(columns="end").to_parquet(lp / "sb_games.parquet", index=False); P.to_parquet(lp / "sb_players.parquet", index=False)
    oe = pd.read_pickle(f / "oe26.pkl"); dt = pd.to_datetime(oe["date"], utc=True, errors="coerce")
    oe_now = oe[dt < now.floor("12h") - OE_BEHIND]
    # The previous tables (OE part) are what lp_bridge.rows compares with.
    tg0, pg0, g0 = (pd.read_parquet(f / f"{n}.parquet") for n in ("team_games", "player_games", "games"))
    raw = oe_now.assign(source_file="oe", date=pd.to_datetime(oe_now["date"], utc=True), gameid=oe_now["gameid"].astype(str))
    tg = data.build_team_games(raw); pg = data.build_player_games(raw, set(tg["gameid"])); g = data.build_games(tg, pg)
    cat = lambda a, b: pd.concat([a, b], ignore_index=True)
    pc = ["gameid", "date", "champion", "team_key", "playername", "player_key", "side", "position", "earned gpm", "gamelength", "vspm", "cspm", "dpm"]
    p = box / "proc"; p.mkdir(exist_ok=True)
    cat(g0, g).to_parquet(p / "games.parquet", index=False); cat(pg0[pc], pg[pc]).to_parquet(p / "player_games.parquet", index=False)
    B.PROC, B.LP, data.BRIDGE = p, lp, lp / "bridge_raw.parquet"
    (lp / "bridge_maps.json").unlink(missing_ok=True)
    B.rows()                                                    # real: maps, name fallbacks, stand-in rows
    # data.load_raw's rules for the stand-in rows, on the 2026 rows only
    csv = box / "2026.csv"; oe_now.to_csv(csv, index=False)
    raw = data.load_raw([csv])
    tg = data.build_team_games(raw); pg = data.build_player_games(raw, set(tg["gameid"]))
    if data.JOIN_NAMES:
        tg, pg, _ = team_ids.apply(tg, pg, pd.read_parquet(LP / "roster_changes.parquet"), log=False)
    g = data.build_games(tg, pg); tg = tg.merge(g[["gameid", "series_id"]], on="gameid", how="left")
    G2, TG, PG = cat(g0, g).sort_values(["date", "gameid"], kind="stable"), cat(tg0, tg), cat(pg0, pg)
    for n, x in (("games", G2), ("team_games", TG), ("player_games", PG)):
        x.to_parquet(d / f"{n}.parquet", index=False)
    shutil.copy2(lp / "bridge_maps.json", d)
    r0 = pd.read_csv(ROOT / "data/processed/hybrid_tuning.csv").sort_values("logloss").iloc[0]; HP = ratings.HybridParams
    hp = ratings.run_hybrid(G2.reset_index(drop=True), HP(**{k: type(getattr(HP(), k))(r0[k]) for k in ratings.asdict(HP())}))
    hp.to_parquet(d / "hybrid_game_preds.parquet", index=False)
    if row.kind == "full":
        extra_features.PROC = d
        pt = extra_features.patch_features(G2.reset_index(drop=True))
        bmodel.build(G2.reset_index(drop=True), TG, PG, None, pt).to_parquet(d / "bavg_features.parquet", index=False)
    (d / "done").write_text(f"{time.time() - t0:.0f}")
    return time.time() - t0


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        static(); p = plan(); print(p["kind"].value_counts().to_dict(), p["start"].min(), p["start"].max()); sys.exit()
    import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    i, n = map(int, sys.argv[2].split("/"))
    p = pd.read_parquet(R / "plan.parquet").rename(columns={"name": "name_"}); p = p[p["kind"] == sys.argv[1]].iloc[i::n]
    if sys.argv[3:] == ["back"]:  # helper workers, from the end of the week
        p = p.iloc[::-1]
    elif len(sys.argv) > 3:
        p = p.head(int(sys.argv[3]))
    for row in p.itertuples(index=False):
        if (R / "states" / row.name_ / "done").exists():
            continue
        o = io.StringIO()
        with contextlib.redirect_stdout(o):
            s = build(row, R / f"box_{sys.argv[1]}_{i}{"".join(sys.argv[3:4])}")
        print(f"{row.name_} {row.kind} {s:.0f}s | " + " | ".join(x.strip() for x in o.getvalue().splitlines() if x.startswith(("bridge", "  + Lea")))[:330], flush=True)
