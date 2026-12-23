"""Part M (A5): how long before the start each venue lists LoL series winners, and who lists first (2026).
No outcomes are read. Listed = the market's own creation/open time. First usable quote (both sides, 15c or
less) is known only from 48 h before the start, where the 1-minute history begins.

    python scripts/research/listing_lead.py
"""
import json
import pandas as pd
from lolbot.evaluate import MAJOR_LEAGUES
mt = pd.read_parquet("data/markets/matched.parquet"); mt = mt[mt.series_id.notna()]
ev = json.load(open("data/markets/cache/polyus/events.json", encoding="utf-8"))
cr = {m["slug"]: m.get("createdAt") or e.get("createdAt") for e in ev for m in e.get("markets") or []}
u = mt[mt.venue == "polyus"].copy(); u["open"] = pd.to_datetime(u.market.map(cr), utc=True, format="mixed")
up = pd.read_parquet("data/markets/polyus_prices.parquet")
up = up[(up.yes_ask < 1) & (up.no_ask < 1) & (up.yes_ask + up.no_ask - 1 <= .15)]; u["two"] = u.market.map(up.groupby("market").ts.min())
k = mt[mt.venue == "kalshi"].copy(); k["open"] = k.market.map(pd.read_parquet("data/markets/kalshi_markets.parquet").set_index("ticker").open_time)
r = pd.read_parquet("data/markets/kalshi_game_minute.parquet"); r = r[(r.bid > 0) & (r.ask < 1) & (r.ask > 0) & (r.ask - r.bid <= .15)]
k["two"] = k.market.map(r.groupby("ticker").ts.min())
j = {}
for n, d in (("Kalshi", k), ("Polymarket US", u)):
    d = d.groupby("series_id").agg(open=("open", "min"), two=("two", "min"), start=("oe_start", "first"), league=("oe_league", "first")).reset_index()
    j[n] = d.assign(venue=n, major=d.league.isin(MAJOR_LEAGUES), month=d.start.dt.strftime("%Y-%m"), listed_h=(d.start - d.open).dt.total_seconds() / 3600,
                    quote_h=(d.start - d.two).dt.total_seconds() / 3600)
a = pd.concat(j.values()); a = a[(a.month >= "2026-04") & (a.month <= "2026-10")]
print(a.groupby(["major", "month", "venue"]).agg(series=("series_id", "size"), listed_h=("listed_h", "median"), first_quote_h=("quote_h", "median"),
      ever_quoted=("quote_h", lambda x: x.notna().mean())).round(2).unstack().to_string())
b = j["Kalshi"].merge(j["Polymarket US"], on="series_id", suffixes=("_k", "_p"))
b["lists_first"], b["quotes_first"] = b.open_p < b.open_k, (b.two_p < b.two_k) | (b.two_p.notna() & b.two_k.isna())
print("\nseries on both venues: share where Polymarket US is first")
print(b[b.month_k >= "2026-04"].groupby(["major_k", "month_k"]).agg(series=("series_id", "size"), lists_first=("lists_first", "mean"), quotes_first=("quotes_first", "mean")).round(2).to_string())
p = j["Polymarket US"]; p = p.assign(alone=~p.series_id.isin(j["Kalshi"].series_id))
print("\nshare of Polymarket US series never on Kalshi:", p.groupby("major").alone.mean().round(3).to_dict())
