"""M2, step 1: closed multi-outcome LoL events on international Polymarket (Gamma, public). -> data/markets/cache/futures/poly_closed.json"""
import json, re, time, urllib.request
import pandas as pd
def g(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "lolbot-research/0.1"}), timeout=30) as r: return json.load(r)
out, ds = {}, pd.date_range("2024-01-01", "2027-01-01", freq="7D")
for a, b in zip(ds[:-1], ds[1:]):
    off = 0
    while off < 2000:
        d = g(f"https://gamma-api.polymarket.com/events?tag_id=65&closed=true&limit=50&offset={off}&end_date_min={a:%Y-%m-%d}T00:00:00Z&end_date_max={b:%Y-%m-%d}T00:00:00Z")
        for e in d:
            if not re.search(r"\bvs\.?\b", e.get("title", "")): out[e["id"]] = {**{k: e.get(k) for k in ("id", "title", "slug", "startDate", "endDate", "negRisk", "volume", "closedTime")}, "markets": [{k: m.get(k) for k in ("id", "question", "groupItemTitle", "outcomePrices", "volume", "clobTokenIds", "startDate", "endDate", "closedTime")} for m in e.get("markets", [])]}
        if len(d) < 50: break
        off += 50; time.sleep(.1)
    time.sleep(.1)
json.dump(list(out.values()), open("data/markets/cache/futures/poly_closed.json", "w", encoding="utf-8"))
print("non-match closed events", len(out))
for e in sorted(out.values(), key=lambda e: str(e["endDate"])):
    if len(e["markets"]) >= 3: print(e["title"][:64], "|", len(e["markets"]), str(e["startDate"])[:10], str(e["endDate"])[:10], e["negRisk"], round(float(e["volume"] or 0)))
