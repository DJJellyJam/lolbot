"""M2: H44 (longshots) on international Polymarket winner events; H43 (complete sets) on real quotes. Rules: docs/research_log.md, part O."""
import json, glob
import numpy as np, pandas as pd
T = lambda s: pd.Timestamp(s, tz="UTC")
FIRST = {"CBLOL Cup 2026: Winner": "2026-01-17", "Circuito Desafiante 2026 Split 1 Winner": "2026-03-30", "Circuito Desafiante 2026 Split 2 Winner": "2026-07-20", "Demacia Cup Global Invitational 2026: Winner": "2026-10-03",
         "EMEA Masters 2026 Winter Winner": "2026-03-09", "LCK Challengers League 2026 Winner": "2026-03-30", "LCK Cup 2026: Winner": "2026-01-14", "LCS 2026 Split 1 : Lock-in Tournament Winner": "2026-01-24",
         "LCS 2026 Spring Winner": "2026-04-04", "LEC 2026 Spring Winner": "2026-03-28", "LPL 2026 Split 2 Winner": "2026-04-04", "LRN 2026 Split 1 Winner": "2026-03-23", "LRS 2026 Split 1 Winner": "2026-03-24",
         "League of Legends: Worlds Winner 2024": "2024-09-25", "LoL Worlds 2025 Winner": "2025-10-14", "LoL: CBLOL 2026 Split 1 Winner": "2026-03-28", "LoL: Demacia Cup 2025 Winner": "2025-12-15",
         "LoL: LEC Versus 2026 Winner": "2026-01-17", "MSI 2026: Winner": "2026-06-28", "NACL 2026 Spring Winner": "2026-03-26", "WSCI 2026: Winner": "2026-09-13", "Worlds 2026: Winner": "2026-10-15"}
d = pd.read_parquet("data/markets/futures_poly.parquet").sort_values("ts")
rows, use = [], 0
for t, x in d.groupby("title"):
    if t not in FIRST or x.drop_duplicates("market").won.gt(.99).sum() != 1: continue   # LRS listed twice and LPL Split 1 have no settled winner
    k = x.market.nunique(); ok = (x.assign(day=x.ts.dt.date).groupby("day").market.nunique() >= .9 * k).sum() >= 10; use += ok
    if not ok: continue
    c = T(FIRST[t]) - pd.Timedelta(days=7)
    for m, y in x.groupby("market"):
        z = y[y.ts <= c]; q = z.iloc[-1] if len(z) and c - z.ts.iloc[-1] < pd.Timedelta(days=2) else y.iloc[0]
        rows.append((t, y.team.iloc[0], float(q.p), y.won.iloc[0], y.volume.iloc[0], q.ts))
r = pd.DataFrame(rows, columns=["event", "team", "p", "won", "volume", "ts"]); print("usable events", use, "outcomes", len(r))
rng = np.random.default_rng(1); ev = r.event.unique()
def test(q, name):
    g = q.assign(d=q.won - q.p).groupby("event").agg(s=("d", "sum"), n=("d", "size")).reindex(ev).fillna(0); i = rng.integers(0, len(ev), (4000, len(ev))); b = g.s.to_numpy()[i].sum(1) / np.maximum(g.n.to_numpy()[i].sum(1), 1)
    print(f"{name:12s} n {len(q):3d}  mean price {q.p.mean():.3f}  won {q.won.sum():.0f}, expected {q.p.sum():.1f}  won minus price {100 * (q.won - q.p).mean():+.1f}c [{100 * np.quantile(b, .05):+.1f}, {100 * np.quantile(b, .95):+.1f}]")
test(r[r.p < .10], "under 10c"); print("described only:"); test(r[r.p.between(.10, .30)], "10-30c"); test(r[r.p > .30], "over 30c"); print("sum of prices per event:", r.groupby("event").p.sum().round(2).tolist())
# H43 on our own log: every snapshot, both directions
E = {}
for f in sorted(glob.glob("data/prices/2026-12-2*.jsonl")):
    for l in open(f, encoding="utf-8"):
        try: x = json.loads(l)
        except ValueError: continue
        if x["venue"] == "polymarket" and str(x.get("event_title", "")).strip().endswith("Winner"): E.setdefault((x["event_title"].strip(), x["ts"]), []).append((x.get("best_bid"), x.get("best_ask")))
o = pd.DataFrame([(e, t, len(v), sum((a if a else 1) for _, a in v), sum((b or 0) for b, _ in v)) for (e, t), v in E.items()], columns=["event", "ts", "teams", "ask", "bid"])
print("\nInternational Polymarket, open 2027 events, no fees taken off"); print(o.groupby("event").agg(snapshots=("ts", "size"), teams=("teams", "max"), lowest_ask=("ask", "min"), highest_bid=("bid", "max"), bid_over_1=("bid", lambda b: (b > 1).mean())).round(3).to_string())
