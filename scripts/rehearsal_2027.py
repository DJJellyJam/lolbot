"""New-year rehearsal: the daily update and the picks run as if it were December 31 to January 10, 2027.

Works in a sandbox (copy of src/ and of the data it needs); the project's data is only read. No network. The update steps are the
real ones (lolbot.daily.steps); only the downloads are replaced: made-up games of the real 2027 teams with their 2027 rosters appear
on "Leaguepedia" a few hours after they are played, and OE's 2027 file is missing, then empty, then holds one league, then catches up.

    python scripts/rehearsal_2027.py --box DIR --states 0,1,2      # update + picks for these states, in order
    python scripts/rehearsal_2027.py --box DIR --states 1 --picks-only
"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = lambda s: pd.Timestamp(s, tz="UTC")
# state: moment, what OE's 2027 file holds
STATES = [("2026-12-31T12:00", None, "no 2027 file, no 2027 game"), ("2027-01-03T12:00", None, "no 2027 file, stand-in rows only"),
          ("2027-01-04T12:00", "empty", "2027 file with a header and no games"), ("2027-01-06T12:00", "LPL", "2027 file with LPL games only"),
          ("2027-01-08T12:00", "2027-01-06T23:00", "OE caught up to January 6"), ("2027-01-10T12:00", "2027-01-06T23:00", "OE four days behind")]
PAGES = {"LCK": "LCK/2027 Season/Cup", "LPL": "LPL/2027 Season/League Cup", "LCS": "LCS/2027 Season/Lock-In", "LEC": "LEC/2027 Season/Winter Season",
         "CBLOL": "CBLOL/2027 Season/Cup"}
MINOR = {"LIT": "LIT/2027 Season/Winter Split", "ROL": "Road Of Legends/2027 Season/Winter Split", "AL": "Arabian League/2027 Season/Winter Split",
         "LCKC": "LCK CL/2027 Season/Kickoff", "NLC": "NLC/2027 Season/Winter Split", "TCL": "TCL/2027 Season/Winter Split"}
NEW = {"OpTic Gaming", "Trace Esports", "Xi Lai Gaming"}
ROLES = ["Top", "Jungle", "Mid", "Bot", "Support"]


def world(lp: Path):
    """Matches of January 2-13 (made up) with line-ups. Deterministic."""
    from lolbot.lineups import LP_ROLE, POS, _base
    ro, rc = pd.read_parquet(lp / "tournament_rosters_2027.parquet"), pd.read_parquet(lp / "roster_changes.parquet")
    sp = pd.read_parquet(lp / "sb_players.parquet").sort_values("DateTime_UTC")
    ident = pd.read_csv(lp / "team_identity_2027.csv")
    last = {t: dict(zip(d["Role"], zip(d["Link"], d["Name"]))) for t, d in sp[sp["GameId"].isin(sp.groupby("Team")["GameId"].last())].groupby("Team")}
    link = {_base(x): x for x in rc["player"].dropna()} | {_base(x): x for x in sp["Link"].dropna()}
    pos2role = dict(zip(POS, ROLES))

    def lineup(team, page):
        lu = dict(last.get(team, {}))
        r = ro[(ro["Team"] == team) & (ro["OverviewPage"] == page)]
        listed = len(r) and str(r.iloc[0]["RosterLinks"] or "").strip(";")
        if listed:
            for n, role in zip(str(r.iloc[0]["RosterLinks"] or "").split(";;"), str(r.iloc[0]["Roles"] or "").split(";;")):
                if role.lower() in LP_ROLE and n:
                    lu[pos2role[LP_ROLE[role.lower()]]] = (n, n.split(" (")[0])
        else:
            i = ident[ident["team"] == team]
            for part in (str(i.iloc[0]["roster"]).split(";") if len(i) else []):
                p, b = part.split(":", 1)
                if b != "?" and p in pos2role:
                    lu[pos2role[p]] = (link.get(b, b), link.get(b, b).split(" (")[0])
        return {x: lu.get(x) or (f"Rehearsal Rookie {team} {x}", f"Rookie{x}") for x in ROLES}

    out, rng = [], np.random.default_rng(7)
    teams = {lg: [t for t in ro.loc[ro["OverviewPage"] == p, "Team"].dropna().unique() if t != "TBD"] for lg, p in PAGES.items()}
    teams["LPL"] = list(dict.fromkeys(["Trace Esports", "Xi Lai Gaming", *teams["LPL"]]))[:14]
    teams["LCS"] = list(dict.fromkeys(["OpTic Gaming", *teams["LCS"]]))
    from lolbot.lp_bridge import _league_token
    sg = pd.read_parquet(lp / "sb_games.parquet")
    for lg, page in MINOR.items():  # the teams of the competition's last 2026 games
        x = sg[(sg["OverviewPage"].map(_league_token) == _league_token(page))].sort_values("DateTime_UTC").tail(60)
        teams[lg] = [t for t in pd.unique(x[["Team1", "Team2"]].to_numpy().ravel()) if t in last][:8]
    for lg, tm in teams.items():
        page, n = {**PAGES, **MINOR}[lg], len(tm) // 2 * 2
        for day in range(12):
            r = tm[:1] + list(np.roll(tm[1:n], day))  # round robin
            for i in range(min(3, n // 2)):
                a, b = r[i], r[n - 1 - i]
                out.append(dict(league=lg, page=page, a=a, b=b, start=T("2027-01-02T09:00") + pd.Timedelta(days=day, hours=2 * i + (6 if lg in ("LCS", "CBLOL") else 0)),
                                la=lineup(a, page), lb=lineup(b, page), score=[(2, 0), (2, 1), (1, 2), (0, 2)][rng.integers(4)], mid=float(rng.uniform(.3, .7))))
    m = pd.DataFrame(out).sort_values(["start", "league"]).reset_index(drop=True)
    m["id"] = [f"{p}_Rehearsal_{i}" for i, p in enumerate(m["page"])]
    return m


def scoreboards(m: pd.DataFrame, lp: Path):
    """Leaguepedia rows for matches: numbers copied from real games of February-March 2026."""
    g, p = pd.read_parquet(lp / "sb_games.parquet"), pd.read_parquet(lp / "sb_players.parquet")
    g = g[(g["DateTime_UTC"] >= T("2026-02-01")) & (g["DateTime_UTC"] < T("2026-04-01")) & g["Gamelength_Number"].notna()]
    ok = p[p["GameId"].isin(g["GameId"])].groupby("GameId").agg(n=("Role", "size"), u=("Role", "nunique"))
    g = g[g["GameId"].isin(ok[(ok["n"] == 10) & (ok["u"] == 5)].index)]
    by, rng, G, P = {w: g[g["Winner"] == w] for w in ("1", "2")}, np.random.default_rng(11), [], []
    byg = dict(tuple(p[p["GameId"].isin(g["GameId"])].groupby("GameId")))
    for r in m.itertuples(index=False):
        wins = ["1"] * r.score[0] + ["2"] * r.score[1]
        if len(wins) == 3:
            wins = [wins[0], wins[-1], wins[0] if r.score[0] > r.score[1] else wins[-1]]
        for k, w in enumerate(wins, 1):
            t = by[w].iloc[rng.integers(len(by[w]))]
            when = r.start + pd.Timedelta(minutes=50 * (k - 1))
            gid = f"{r.id}_{k}"
            G.append({**t.to_dict(), "GameId": gid, "MatchId": r.id, "Tournament": r.page, "OverviewPage": r.page, "Team1": r.a, "Team2": r.b,
                      "WinTeam": r.a if w == "1" else r.b, "DateTime_UTC": when, "Patch": "26.24" if when < T("2027-01-07") else "27.01", "N_GameInMatch": str(k)})
            for x in byg[t["GameId"]].to_dict("records"):
                lu = r.la if str(x["Side"]) == "1" else r.lb
                P.append({**x, "GameId": gid, "Link": lu[x["Role"]][0], "Name": lu[x["Role"]][1], "Team": r.a if str(x["Side"]) == "1" else r.b, "DateTime_UTC": when})
    return pd.DataFrame(G), pd.DataFrame(P)


def oe_file(box: Path, what, m: pd.DataFrame, now) -> None:
    """OE's 2027 file as it stands: other game ids, times a few seconds off, OE ids for the new teams, OE's patch numbers."""
    d = box / "data/oracles_elixir"
    f = d / "2027_LoL_esports_match_data_from_OraclesElixir.csv"
    cols = pd.read_csv(next(d.glob("2026_*.csv")), nrows=0).columns
    if what is None:
        return
    if what == "empty":
        pd.DataFrame(columns=cols).to_csv(f, index=False)
        return
    from lolbot import lp_bridge as B
    x = m[(m["league"] == "LPL") & (m["start"] < now - pd.Timedelta(days=1))] if what == "LPL" else m[m["start"] < T(what)]
    g, p = scoreboards(m, ROOT / "data/leaguepedia")
    g, p = g[g["MatchId"].isin(x["id"])], p[p["GameId"].isin(g.loc[g["MatchId"].isin(x["id"]), "GameId"])]
    maps = json.loads((ROOT / "data/leaguepedia/bridge_maps.json").read_text(encoding="utf-8"))
    og = pd.read_parquet(ROOT / "data/processed/games.parquet")
    maps = B.name_fallbacks({**maps, "league": B.league_map(maps)}, g, p, og, T("2026-12-24"))
    maps["team"].update({t: f"oe:team:rehearsal{i}" for i, t in enumerate(sorted(NEW))})
    r = B.to_oe_rows(g, p, maps, og)
    r["gameid"] = "LOLTMNT-R" + pd.factorize(r["gameid"])[0].astype(str)
    r["date"] = (r["date"] + pd.Timedelta(seconds=21)).dt.strftime("%Y-%m-%d %H:%M:%S")
    r["datacompleteness"] = "complete"
    # What Leaguepedia doesn't have (gold differences, first objectives, wards) is copied from real OE rows of the same position.
    real = pd.read_csv(next(d.glob("2026_*.csv")), low_memory=False)
    real = real[(real["datacompleteness"] == "complete") & real["golddiffat15"].notna()].tail(12000)
    rng = np.random.default_rng(3)
    r = r.reindex(columns=cols).reset_index(drop=True)
    for pos, ix in r.groupby("position").groups.items():
        s = real[real["position"] == pos]
        s = s.iloc[rng.integers(len(s), size=len(ix))]
        for c in [c for c in cols if r.loc[ix, c].isna().all() and c not in ("split", "url")]:
            r[c] = r[c].astype(object)
            r.loc[ix, c] = s[c].to_numpy()
    r.reindex(columns=cols).to_csv(f, index=False)


def schedule(m: pd.DataFrame, now) -> pd.DataFrame:
    s = m[(m["start"] > now - pd.Timedelta(days=10)) & (m["start"] < now + pd.Timedelta(days=4))]
    done = s["start"] < now - pd.Timedelta(hours=4)
    sc = lambda i: [str(x[i]) if d else None for x, d in zip(s["score"], done)]
    return pd.DataFrame({"Team1": s["a"], "Team2": s["b"], "start": s["start"], "BestOf": "3", "tournament": s["page"],
                         "Winner": [("1" if x[0] > x[1] else "2") if d else None for x, d in zip(s["score"], done)], "Team1Score": sc(0), "Team2Score": sc(1),
                         "MatchId": s["id"], "FF": None, "IsNullified": None})


def prepare(box: Path) -> None:
    if (box / "src").exists():
        shutil.rmtree(box / "src")
    shutil.copytree(ROOT / "src", box / "src", ignore=shutil.ignore_patterns("__pycache__"))
    if (box / "data").exists():
        return
    for d in ("oracles_elixir", "processed", "leaguepedia", "paper", "status", "prices"):
        (box / "data" / d).mkdir(parents=True)
    for f in (ROOT / "data/oracles_elixir").glob("*.csv"):
        os.link(f, box / "data/oracles_elixir" / f.name)  # only read
    for f in (ROOT / "data/leaguepedia").iterdir():
        if f.is_file():
            shutil.copy2(f, box / "data/leaguepedia")
    for n in ("games.parquet", "team_games.parquet", "player_games.parquet", "series.parquet", "game_features.parquet", "extra_features_patch.parquet", "bavg_features.parquet",
              "trpr_model.txt", "trprroster_series_preds.parquet", "hybrid_tuning.csv", "input_baseline.json", "hybrid_game_preds.parquet", "hybrid_series_preds.parquet", "elo_tuning.csv", "gbm_tuning.csv"):
        if (ROOT / "data/processed" / n).exists():
            shutil.copy2(ROOT / "data/processed" / n, box / "data/processed")
    shutil.copy2(ROOT / "data/paper/strategy.json", box / "data/paper")
    shutil.copy2(ROOT / "data/paper/lineup_model.txt", box / "data/paper")
    f = box / "data/paper/strategy.json"; f.write_text(json.dumps({**json.loads(f.read_text(encoding="utf-8")), "lineup_shadow": True}), encoding="utf-8")
    (box / "data/leaguepedia/history").mkdir()
    for f in (ROOT / "data/leaguepedia/history").glob("*_202*.parquet"):
        os.link(f, box / "data/leaguepedia/history" / f.name)  # only read


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--box", required=True)
    ap.add_argument("--states", default="0,1,2,3,4,5")
    ap.add_argument("--picks-only", action="store_true")
    ap.add_argument("--league-cut", type=float, default=None, help="test: another data.LEAGUE_CUT_DAYS in the sandbox (0 = off)")
    a = ap.parse_args()
    box = Path(a.box)
    prepare(box)
    if a.league_cut is not None:
        f = box / "src/lolbot/data.py"; t = f.read_text(encoding="utf-8"); assert t.count("LEAGUE_CUT_DAYS: float | None = 14") == 1
        f.write_text(t.replace("LEAGUE_CUT_DAYS: float | None = 14", f"LEAGUE_CUT_DAYS: float | None = {a.league_cut or None}"), encoding="utf-8")
    m = world(ROOT / "data/leaguepedia")
    G, P = scoreboards(m, ROOT / "data/leaguepedia")
    m.assign(score=m["score"].map(list), la=m["la"].map(json.dumps), lb=m["lb"].map(json.dumps)).to_parquet(box / "matches.parquet", index=False)
    env = dict(os.environ, PYTHONPATH=str(box / "src"), PYTHONIOENCODING="utf-8")
    from lolbot import daily
    bad = 0
    for i in map(int, a.states.split(",")):
        when, oe, text = STATES[i]
        now = T(when)
        print(f"\n########## state {i}: {when}, {text}", flush=True)
        if not a.picks_only:
            fin = G["DateTime_UTC"] < now - pd.Timedelta(hours=4)
            for n, new, key in (("sb_games", G[fin], "GameId"), ("sb_players", P[P["GameId"].isin(G.loc[fin, "GameId"])], "GameId")):
                pd.concat([pd.read_parquet(ROOT / f"data/leaguepedia/{n}.parquet"), new], ignore_index=True).to_parquet(box / f"data/leaguepedia/{n}.parquet", index=False)
            schedule(m, now).to_parquet(box / "data/leaguepedia/schedule_recent.parquet", index=False)
            (box / "data/leaguepedia/schedule_recent.json").write_text(json.dumps({"refreshed": now.isoformat()}))
            oe_file(box, oe, m, now)
            todo = daily.steps(now.to_pydatetime())
            print("steps:", [(s[0], "critical" if s[2] else "side") for s in todo if s[0].startswith(("OE", "Leaguepedia season", "weekly"))])
            for name, args, _ in todo:
                if name.startswith(daily.NETWORK_STEPS) or name.startswith(("next schedules", "settle", "price log", "weekly", "backup", "player lines")):
                    continue
                if name == "Leaguepedia bridge rows" and (box / "data/leaguepedia/bridge_maps.json").exists():
                    os.utime(box / "data/leaguepedia/bridge_maps.json", (time.time() - 2 * 86400,) * 2)  # a day has passed: maps are rebuilt
                t0 = time.time()
                r = subprocess.run([sys.executable, "-W", "ignore", "-m", *args], cwd=box, env=env, capture_output=True, text=True, encoding="utf-8")
                bad += r.returncode != 0
                print(f"  {name}: exit {r.returncode}, {time.time() - t0:.0f}s" + "".join(f"\n      {x}" for x in r.stdout.splitlines() if x.startswith(("bridge", "  + Lea"))) + ("\n" + r.stderr[-1500:] if r.returncode else ""), flush=True)
            for n in ("games", "team_games", "player_games", "bavg_features", "game_features", "extra_features_patch", "hybrid_game_preds"):
                (box / f"state{i}").mkdir(exist_ok=True)
                shutil.copy2(box / f"data/processed/{n}.parquet", box / f"state{i}")
            shutil.copy2(box / "data/leaguepedia/team_aliases.json", box / f"state{i}")
            shutil.copy2(box / "data/processed/appear.pkl", box / f"state{i}")
            for n in ("schedule_recent.parquet", "schedule_recent.json", "bridge_maps.json"):
                shutil.copy2(box / "data/leaguepedia" / n, box / f"state{i}")
        r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "scripts/rehearsal_picks.py"), str(box), str(i), when], cwd=box, env=env)
        bad += r.returncode != 0
    print("\nREHEARSAL", "PASSED" if not bad else f"FAILED ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
