"""The bare team names that could be joined to an OE ID, with the evidence for each.   python scripts/improve/joined_teams.py [since]"""
import sys
import pandas as pd
from lolbot.team_ids import joined

since = pd.Timestamp((sys.argv[1:] or ["2026-01-01"])[0], tz="UTC")
t = pd.read_parquet("data/processed/team_games.parquet", columns=["gameid", "side", "team_key", "teamname", "date", "league"])
t = t[~t["gameid"].str.startswith("lp:") & (t["date"] >= since - pd.Timedelta(days=200))]
o = t[["gameid", "side", "team_key"]].assign(side=t["side"].map({"Blue": "Red", "Red": "Blue"})).rename(columns={"team_key": "opp_key"})
d = t.merge(o, on=["gameid", "side"])
p = pd.read_parquet("data/processed/player_games.parquet", columns=["gameid", "side", "team_key", "player_key", "playername", "date"])
p = p[p["gameid"].isin(d["gameid"])]
for a, b in sorted(joined(d).items()):
    x, y = d[d["team_key"] == a], d[d["team_key"] == b]
    if x["date"].max() < since:
        continue
    A, B = p[p["team_key"] == a], p[p["team_key"] == b]
    n = lambda s: {str(v).strip().lower() for v in s["playername"].dropna()}
    print(f"\n{a}  <->  {b} ({y['teamname'].iloc[-1]})")
    print(f"  name: {x['gameid'].nunique()} games {x['date'].min():%Y-%m-%d}..{x['date'].max():%Y-%m-%d} {sorted(set(x['league']))} | ID: {y['gameid'].nunique()} games {y['date'].min():%Y-%m-%d}..{y['date'].max():%Y-%m-%d} {sorted(set(y['league']))}")
    print(f"  shared player IDs {len(set(A['player_key']) & set(B['player_key']))}, shared player names {len(n(A) & n(B))}: {sorted(n(A) & n(B))}\n  only name: {sorted(n(A) - n(B))} | only ID: {sorted(n(B) - n(A))}")
