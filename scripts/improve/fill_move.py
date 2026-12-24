"""How far filling in matches OE lacks moves OTHER matches, 2021-07 to 2025. Nothing is scored.   python scripts/improve/fill_move.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H
b = H.setup("base"); S = b.parent
a, f = (pd.read_parquet(S / x / "pred_now.parquet") for x in ("base", "fill"))
g = pd.read_parquet(S / "fill/proc/games.parquet"); g["lp"] = g.gameid.str.startswith("lp:")
P = [c for c in g.columns if c.split("_")[0] in ("blue", "red") and c.split("_")[1] in ("top", "jng", "mid", "bot", "sup")]
x = g[g.lp]
first = {}
for c in P + ["blue_key", "red_key"]:
    for k, t in x.groupby(c).date.min().items():
        first[k] = min(first.get(k, t), t)
m = a.merge(f[["gameid", "pg"]], on="gameid", suffixes=("", "_f")).merge(g[["gameid", *P]], on="gameid", how="left")
d = (m.pg - m.pg_f).abs().rename("d")
hit = lambda cols: np.logical_or.reduce([(m[c].map(first) < m.t).to_numpy() for c in cols])
team, player = hit(["team_a", "team_b"]), hit(P)
# the assumed lineup is the previous one: players of either team's previous game count as well
long = pd.concat([g.assign(k=g.blue_key, l=list(g[[p for p in P if p[0] == "b"]].to_numpy())), g.assign(k=g.red_key, l=list(g[[p for p in P if p[0] == "r"]].to_numpy()))])[["k", "date", "l"]].sort_values("date")
long["bad"] = [any(first.get(p, pd.Timestamp.max.tz_localize("UTC")) < t for p in l) for l, t in zip(long.l, long.date)]
opp = pd.concat([x[["blue_key", "date"]].set_axis(["k", "date"], axis=1), x[["red_key", "date"]].set_axis(["k", "date"], axis=1)])
# "once removed": a team that has met a filled team or player since its filled game
o2 = pd.concat([g[["date"]].assign(k=g.blue_key, o=g.red_key), g[["date"]].assign(k=g.red_key, o=g.blue_key)])
o2 = o2[o2.o.map(first) < o2.date].groupby("k").date.min().to_dict()
near = np.logical_or.reduce([(m[c].map(o2) < m.t).to_numpy() for c in ("team_a", "team_b")])
bad = long[long.bad].groupby("k").date.min().to_dict()
prev = np.logical_or.reduce([(m[c].map(bad) < m.t).to_numpy() for c in ("team_a", "team_b")])
rep = lambda n, s: print(f"{n:62s} n {s.sum():6d} median {d[s].median():.5f} mean {d[s].mean():.5f} 99% {d[s].quantile(.99):.4f} max {d[s].max():.4f} over .01 {(d[s]>.01).sum()} over .02 {(d[s]>.02).sum()}")
rep("team had a filled match before", team)
rep("not that, but a player did (now or in an earlier lineup)", ~team & (player | prev))
r = ~team & ~player & ~prev
rep("neither, but met such a team", r & near)
rep("no link at all", r & ~near)
rep("  no direct link, major", r & ~m.minor.to_numpy()); rep("  no direct link, minor", r & m.minor.to_numpy())
print(m.assign(d=d)[r].groupby(m.t.dt.year).d.agg(["size", "median", "max"]).round(5).to_string(), "\nfilled games by year", x.groupby(x.date.dt.year).size().to_dict())
print(m.assign(d=d, near=near)[r].sort_values("d").tail(8)[["gameid", "t", "team_a", "team_b", "pg", "pg_f", "d", "near"]].to_string())
