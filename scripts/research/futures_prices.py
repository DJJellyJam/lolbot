"""M2, step 1: hourly YES prices of tournament and split winner events (Polymarket's public CLOB history). -> data/markets/futures_poly.parquet"""
import json, re, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
ev = json.load(open("data/markets/cache/futures/poly_closed.json", encoding="utf-8"))
W = [e for e in ev if re.search(r"winner", e["title"], re.I) and not re.search(r"MVP|Region|Tyler|Jynxzi|Promotion|Finals", e["title"], re.I) and len(e["markets"]) >= 3]
def one(a):
    e, m = a
    tok = json.loads(m["clobTokenIds"] or "[]")
    if not tok or not float(m["volume"] or 0): return []
    u8 = lambda s: (lambda t: t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC"))(pd.Timestamp(s))
    t0, end, pts = u8(m.get("startDate") or e["startDate"]), u8(m.get("closedTime") or e["endDate"]), []
    while t0 < end:
        b, cur = min(t0 + pd.Timedelta(days=14), end), None
        for _ in range(50):
            q = {"token_id": tok[0], "start": int(t0.timestamp()), "end": int(b.timestamp()), **({"cursor": cur} if cur else {})}
            d = {}
            for k in range(3):
                try:
                    with urllib.request.urlopen(urllib.request.Request("https://data-api.polymarket.com/v2/prices-history?" + urllib.parse.urlencode(q), headers={"User-Agent": "lolbot-research/0.1"}), timeout=30) as r: d = json.load(r); break
                except Exception: time.sleep(1 + k)
            pts += d.get("data", []); cur = (d.get("pagination") or {}).get("next_cursor")
            if not cur or not d.get("data"): break
        t0 = b; time.sleep(.2)
    return [(e["id"], e["title"].strip(), m["id"], m.get("groupItemTitle"), json.loads(m["outcomePrices"] or "[null]")[0], float(m["volume"] or 0), json.dumps(x)) for x in pts]
jobs = [(e, m) for e in W for m in e["markets"]]
with ThreadPoolExecutor(4) as ex: rows = [x for r in ex.map(one, jobs) for x in r]
d = pd.DataFrame(rows, columns=["event", "title", "market", "team", "won", "volume", "raw"]); d["won"] = d["won"].astype(float); r = pd.DataFrame([json.loads(x) for x in d.raw]); print(r.iloc[0].to_dict())
d["ts"] = pd.to_datetime(r["timestamp"] if "timestamp" in r else r["t"], unit="s", utc=True) if pd.api.types.is_numeric_dtype(r["timestamp"] if "timestamp" in r else r["t"]) else pd.to_datetime(r["timestamp"], utc=True)
d["p"] = (r["price"] if "price" in r else r["p"]).astype(float); d = d.drop(columns="raw")
d.to_parquet("data/markets/futures_poly.parquet", index=False)
print(len(W), "winner events,", len(jobs), "outcomes,", len(d), "prices")
for (i, n), x in d.groupby(["event", "title"]):
    days = x.assign(day=x.ts.dt.date).groupby("day").market.nunique(); k = x.market.nunique(); dec = x.ts.max()
    print(f"{n[:46]:46s} teams {k:3d} days {len(days):3d}  days with 90% priced {(days >= .9 * k).sum():3d}  volume {x.drop_duplicates('market').volume.sum():>12,.0f}  winner listed {int((x.drop_duplicates('market').won > .99).sum())}")
