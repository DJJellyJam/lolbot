"""J6: why the live rule skips 6.9% of Kalshi markets, by reason and league, and what is recoverable."""
import json
import numpy as np, pandas as pd
import lolbot.live as L
from lolbot.evaluate import MAJOR_LEAGUES
from lolbot.lp_bridge import _league_token, league_map

d = pd.read_parquet("data/processed/mapping_check.parquet")
sk = d[(d.status == "skip") | ~d.confirmed].sort_values("start").copy()
tg = pd.read_parquet("data/processed/team_games.parquet")
sc = pd.read_parquet("data/leaguepedia/schedule.parquet"); sc["start"] = pd.to_datetime(sc.start, utc=True)
maps = json.load(open("data/leaguepedia/bridge_maps.json", encoding="utf-8")); lm = league_map(maps)
sc["lg"] = sc.tournament.map(_league_token).map(lm)
mt = pd.read_parquet("data/markets/matched.parquet")
ot = mt[mt.venue.isin(["polymarket", "polyus"]) & mt.series_id.notna()]
k = mt[mt.venue == "kalshi"].drop_duplicates("market").set_index("market").series_id
sk["series_id"] = sk.market.map(k)
other = ot.drop_duplicates("series_id").set_index("series_id")
out, cache, day0 = [], {}, None
for r in sk.itertuples():
    day = (r.start - pd.Timedelta(hours=6)).floor("D")
    if day != day0:
        idx, day0, cache = L.team_index(tg, day), day, {}
    def mp(n):
        if n not in cache:
            cache[n] = L.map_team(n, idx)[0] if isinstance(n, str) else None
        return cache[n]
    pair = {r.ka, r.kb} if r.ka else {r.ref_team, r.ref_opp}
    near = sc[(sc.start - r.start).abs() <= pd.Timedelta(hours=48)]
    hit = [(abs((s.start - r.start).total_seconds()) / 3600, s.lg, s.tournament) for s in near.itertuples() if {mp(s.Team1), mp(s.Team2)} == pair]
    if r.status == "skip":
        new = [t for t in (r.ref_team, r.ref_opp) if t not in idx]
        why = "team not in OE in last 180 days" if new else "name ambiguous or unknown"
    elif not hit:
        why = "pair not on schedule within 48 h"
    else:
        h, lg, _ = min(hit, key=lambda x: x[0])
        homes = {idx[r.ka].get("home"), idx[r.kb].get("home")}
        why = ("start differs by 6-48 h" if h > 6 else "schedule league not covered by the table" if not isinstance(lg, str)
               else "league is not a home league of either team" if lg not in homes | L.EVENT_LEAGUES else "other")
    o = other.loc[r.series_id] if r.series_id in other.index else None
    ok2 = False
    if o is not None and r.ka:  # another venue lists the same pair (mapped by the same live rule) within 6 h
        a, b = L.map_pair(o.team, o.opponent, idx)
        ok2 = {a, b} == {r.ka, r.kb} and abs((pd.Timestamp(o.time) - r.start).total_seconds()) <= 6 * 3600
    out.append({"market": r.market, "series_id": r.series_id, "league": r.league, "month": r.start.strftime("%m"),
                "why": why, "right": r.status == "right", "wrong": r.status == "wrong", "venue2": bool(ok2), "team": r.team, "opp": r.opponent, "start": r.start})
x = pd.DataFrame(out); x["minor"] = ~x.league.isin(MAJOR_LEAGUES)
x.to_parquet("data/processed/coverage_j6.parquet", index=False)
print(f"{len(d)} markets, skipped {len(x)} ({len(x) / len(d):.1%})")
b = pd.read_parquet("data/processed/entry_check_h35.parquet"); b = b[(b.rule == "timing") & (b.venue == "kalshi")]
lost = set(b.series_id); x["bet"] = x.series_id.isin(lost)
one = x.sort_values("bet", ascending=False).drop_duplicates("series_id")
print(x.groupby("why").agg(markets=("market", "size"), series=("series_id", "nunique"), minor=("minor", "sum"), right=("right", "sum"),
      wrong=("wrong", "sum"), venue2=("venue2", "sum"), venue2_wrong=("venue2", lambda s: int((s & x.loc[s.index, "wrong"]).sum()))).to_string())
print("bets of the 135 (H35, Kalshi Jul-Oct) on skipped series:", one[one.bet].why.value_counts().to_dict(), "of them other-venue confirmed", int(one[one.bet].venue2.sum()))
print(one[one.bet][["start", "league", "team", "opp", "why", "right", "wrong", "venue2"]].to_string())
n = d.groupby("league").size()
t = pd.crosstab(x.league, x.why); t["total"] = t.sum(1); t["share"] = (t.total / n.reindex(t.index)).round(2)
print(t.sort_values("total", ascending=False).head(22).to_string())
