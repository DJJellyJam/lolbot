"""Week replay, step 5: for every backtest bet the live freshness or busy guard blocked: which match was it reacting to? Runs those moments again."""
import contextlib, io, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import week as K
import numpy as np, pandas as pd
from lolbot import freshguard as F
L = K.L
d = pd.read_csv(K.R / "compare.csv", parse_dates=["b_t", "T"]); d = d[d["why"].str.contains("stale_team|busy_team", na=False)]
W, V = K.World(), K.Venues(); L._get = V.get; K.names_once(W)
L.model_probs = lambda m, mk, mu, now, *a, **k: ([.5] * len(mk), [], {})
got = {}
bm, ms = L.busy_matches, F.missing
def busy(s, now, key):
    raw = s.assign(Team1=[f"{a} ({key(a)})" for a in s["Team1"]], Team2=[f"{a} ({key(a)})" for a in s["Team2"]])
    got["raw"] = [(f"{a.rsplit(' (', 1)[0]} v {b.rsplit(' (', 1)[0]}", x) for (_, x), a, b in zip(bm(s, now, key), *(lambda q: (q["Team1"], q["Team2"]))(raw.loc[kept(s, now)]))]
    got["busy"] = bm(s, now, key); return got["busy"]


def kept(s, now):
    x = s[s["start"] > now - pd.Timedelta(hours=72)]; return x.drop(index=F.finished(x, now).index).index


L.busy_matches = busy
F.missing = lambda *a, **k: got.setdefault("miss", ms(*a, **k))
for t, x in d.groupby("b_t"):
    now = K.TICKS[K.TICKS.searchsorted(t)]; W.set(now); got.clear(); r, _ = K.tick()
    nm = pd.read_parquet(L.PROC / "team_games.parquet", columns=["team_key", "teamname"]).drop_duplicates("team_key", keep="last").set_index("team_key")["teamname"]
    for b in x.itertuples():
        q = r[r["market"] == b.b_market]
        if not len(q):
            print(f"{b.venue} {b.league} {b.match[:44]}: not quoted at {now:%d %H:%M}"); continue
        q = q.iloc[0]; me = {q["team_key"], q["opp_key"]}; st = pd.Timestamp(q["start"])
        bu = [(raw, f"{s:%d %H:%M}") for (p, s), (raw, _) in zip(got["busy"], got["raw"]) if p & me and p != frozenset(me) and s < st]
        m = got["miss"]; m = m[m["k1"].isin(me) | m["k2"].isin(me)]
        print(f"{b.venue} {b.league} {b.match[:44]} T {b.T:%d %H:%M} | tick {now:%d %H:%M} | busy with {bu} | finished, not in the data: {[(a, c, f'{s:%d %H:%M}') for a, c, s in zip(m['Team1'], m['Team2'], m['start'])]}", flush=True)
