"""How far the two repairs move predictions of matches they shouldn't affect. Nothing is scored.   python scripts/improve/joined_move.py"""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
S = Path(__file__).resolve().parents[2] / "data" / "search"
import json
a, b = (pd.read_parquet(S / x / "pg.parquet") for x in ("b26", "b26j"))
key = [c for c in ("sid", "T", "U") if c in a]
print("columns", list(a.columns), "| rows", len(a), len(b))
g = pd.read_parquet(S / "b26j/proc/games.parquet", columns=["series_id", "blue_key", "red_key", "date", "league", "gameid"])
g0 = pd.read_parquet(S / "proc26/games.parquet", columns=["gameid", "series_id", "blue_key", "red_key"])
m = g.merge(g0, on="gameid", suffixes=("", "0"))
ch = m[(m.blue_key != m.blue_key0) | (m.red_key != m.red_key0)]
ids = set(ch.loc[ch.blue_key != ch.blue_key0, "blue_key"]) | set(ch.loc[ch.red_key != ch.red_key0, "red_key"])
print("joined teams:", len(ids), "| games renamed:", len(ch))
assert (a[["row", "U", "T"]].to_numpy() == b[["row", "U", "T"]].to_numpy()).all()
R0 = pd.read_parquet(S / "b26j/proc/games.parquet", columns=["gameid", "blue_key", "red_key", "league"])  # `row` counts the games of the tables, in the same order in both
x = a.assign(pg_j=b.pg, sid=R0.gameid.to_numpy()[a.row], bk=R0.blue_key.to_numpy()[a.row], rk=R0.red_key.to_numpy()[a.row], league=R0.league.to_numpy()[a.row])
from_ = pd.to_datetime(x["T"], utc=True)
own = x.bk.isin(ids) | x.rk.isin(ids)
met = set(m.loc[m.blue_key.isin(ids), "red_key"]) | set(m.loc[m.red_key.isin(ids), "blue_key"])
opp = ~own & (x.bk.isin(met) | x.rk.isin(met))
d = (x.pg - x.pg_j).abs()
rep = lambda n, s: print(f"{n:52s} n {s.sum():5d}  median {d[s].median():.5f}  mean {d[s].mean():.5f}  99% {d[s].quantile(.99):.4f}  max {d[s].max():.4f}  over 0.01: {(d[s] > .01).sum()}, over 0.02: {(d[s] > .02).sum()}")
print("matched", len(x), "of", len(a))
from lolbot.evaluate import MAJOR_LEAGUES
maj = x.league.isin(MAJOR_LEAGUES)
rep("matches of joined teams", own); rep("never involve one, but a team met one", opp); rep("neither team ever met one", ~own & ~opp); rep("all not involving a joined team", ~own); rep("   of these, major leagues", ~own & maj); rep("   of these, minor leagues", ~own & ~maj)
fst = pd.to_datetime(ch.date.min(), utc=True); print("first renamed game", fst); rep("before the first renamed game + 1 month", ~own & (from_ < fst))
print(x.assign(d=d)[~own].groupby(from_.dt.month).d.agg(["size", "mean", "max"]).round(5).to_string())
print(x.assign(d=d)[~own].sort_values("d").tail(8)[["league", "sid", "pg", "pg_j", "d"]].to_string())
