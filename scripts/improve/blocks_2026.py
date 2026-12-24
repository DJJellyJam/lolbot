"""R3: how many minor-league matches of 2026 does the freshness guard block although OE is complete, with the old and the new stand-in rule?
Schedules and game lists only: no prices, no predictions, no results beyond "was it played".   python scripts/improve/blocks_2026.py"""
import glob
import json
import numpy as np
import pandas as pd
from lolbot import lp_bridge as B
from lolbot.evaluate import MAJOR_LEAGUES
from lolbot.freshguard import bridge_names, covered_fn, missing

T = lambda s: pd.Timestamp(s, tz="UTC")
D = pd.Timedelta
g = pd.read_parquet("data/processed/games.parquet")
g = g[~g["gameid"].str.startswith("lp:") & (g["date"] >= T("2025-12-20"))]
s = pd.read_parquet("data/leaguepedia/schedule.parquet")
s["start"] = pd.to_datetime(s["start"], utc=True)
s = s[(s["start"] >= T("2026-01-01")) & (s["start"] < T("2026-12-01"))]
key = {**{k: v for f in glob.glob("data/processed/guard_check_names_*.json") for k, v in json.load(open(f, encoding="utf-8")).items()}, **bridge_names()}
m = missing(s, g, lambda n: key.get(n), T("2026-12-01"))
m["cov"] = m["tournament"].map(covered_fn()).astype(bool)
# does Leaguepedia have all games of the match in full?
sg, sp = pd.read_parquet("data/leaguepedia/sb_games.parquet"), pd.read_parquet("data/leaguepedia/sb_players.parquet")
full = set(sp[sp["Role"].isin(B.ROLE) & sp["Champion"].notna()].groupby("GameId").size().loc[lambda x: x == 10].index)
sg = sg[sg["GameId"].isin(full) & sg["Gamelength_Number"].notna()]
nfull = sg.groupby("MatchId").size()
m["full"] = m["MatchId"].map(nfull).fillna(0).to_numpy() >= m["need"].to_numpy()
# a match OE has under another id of the same team is a false alarm of the guard
og, lg = B.oe_games(), B.lp_games()
mt = B.match_games(lg, og).merge(lg[["GameId", "MatchId"]], on="GameId").groupby("MatchId").size()
m["dup"] = m["MatchId"].map(mt).fillna(0).to_numpy() >= m["need"].to_numpy()
u = g.sort_values("date").drop_duplicates("series_id")
u = u[~u["league"].isin(MAJOR_LEAGUES) & (u["date"] >= T("2026-01-10")) & (u["date"] < T("2026-12-01"))]
by = {}
for r in m.itertuples():
    for k in (r.k1, r.k2):
        if isinstance(k, str):
            by.setdefault(k, []).append((r.start, "uncovered" if not r.cov else "two ids" if r.dup else "full" if r.full else "no scoreboard"))
out = []
for r in u.itertuples():
    why = {w if w != "full" or r.date - t > D(days=2) else "" for k in (r.blue_key, r.red_key) for t, w in by.get(k, []) if D(hours=8) < r.date - t <= D(days=4 if w == "uncovered" else 10)} - {""}
    out.append(why)
c = lambda *fixed: sum(bool(w - set(fixed)) for w in out)
print(f"covered matches the guard calls missing: {int(m['cov'].sum())}: OE has it under another team id {int((m['cov'] & m['dup']).sum())}, in full on Leaguepedia {int((m['cov'] & m['full'] & ~m['dup']).sum())}, no full scoreboard {int((m['cov'] & ~m['full'] & ~m['dup']).sum())}")
for n, f in (("now", ()), ("stand-in rows kept", ("full",)), ("and two ids recognised", ("full", "two ids")), ("left: uncovered competition only", ("full", "two ids", "no scoreboard"))):
    print(f"{n:36s} blocked {c(*f):4d} of {len(out)} minor-league matches ({c(*f) / len(out):.1%})")
# the same count when bare names are joined to the team's OE ID (lolbot.team_ids): real recovery, not only the guard's view
from lolbot.team_ids import joined
g2 = g.assign(date=g["date"])
d = pd.concat([g[["date", "blue_key", "blue_name", "red_key"]].set_axis(["date", "team_key", "teamname", "opp_key"], axis=1), g[["date", "red_key", "red_name", "blue_key"]].set_axis(["date", "team_key", "teamname", "opp_key"], axis=1)])
J = joined(d)
for c2 in ("blue_key", "red_key"):
    g2[c2] = g[c2].replace(J)
key2 = {k: J.get(v, v) for k, v in key.items()}
m2 = missing(s, g2, lambda n: key2.get(n), T("2026-12-01"))
gone = set(m[m["cov"]]["MatchId"]) - set(m2["MatchId"])
print(len(J), "names joined;", len(gone), "matches no longer called missing")
by = {}
for r in m2.assign(cov=m2["tournament"].map(covered_fn()).astype(bool), full=m2["MatchId"].map(nfull).fillna(0).to_numpy() >= m2["need"].to_numpy()).itertuples():
    for k in (r.k1, r.k2):
        if isinstance(k, str):
            by.setdefault(k, []).append((r.start, r.cov, r.full))
def blocked(r, keep):
    return any(D(hours=8) < r.date - t <= D(days=10 if cov else 4) and not (cov and fl and (keep or r.date - t <= D(days=2))) for k in (J.get(r.blue_key, r.blue_key), J.get(r.red_key, r.red_key)) for t, cov, fl in by.get(k, []))
for k, nm in ((False, "names joined"), (True, "names joined + stand-in rows kept")):
    q = sum(blocked(r, k) for r in u.itertuples()); print(f"{nm:36s} blocked {q:4d} ({q / len(u):.1%})")
