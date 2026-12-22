"""Part H item 3: live team mapping (map_pair) on past Kalshi markets vs the backtest's
matching, the patterns behind wrong maps, and a stricter confirmation (both teams, the
Leaguepedia schedule's start time, and its league must agree). Research only.

    python scripts/research/mapping_check.py
"""
import json
import numpy as np, pandas as pd
import lolbot.live as L
from lolbot.lp_bridge import _league_token, league_map
from lolbot.matching import norm, sim

mt = pd.read_parquet("data/markets/matched.parquet")
mt = mt[(mt.venue == "kalshi") & mt.series_id.notna() & ~mt.ambiguous.fillna(True).astype(bool)
        & mt.team.notna() & mt.opponent.notna() & (mt.oe_start >= pd.Timestamp("2026-01-01", tz="UTC"))].copy()
ser = pd.read_parquet("data/processed/series.parquet")[["series_id", "team_a", "team_b"]].set_index("series_id")
mt = mt[mt.series_id.isin(ser.index)]
mt["ref_team"] = mt.oe_team_key
mt["ref_opp"] = np.where(ser.loc[mt.series_id, "team_a"].to_numpy() == mt.oe_team_key,
                         ser.loc[mt.series_id, "team_b"].to_numpy(), ser.loc[mt.series_id, "team_a"].to_numpy())
tg = pd.read_parquet("data/processed/team_games.parquet")
print(f"Kalshi markets 2026 with a backtest match: {len(mt)}")

# Leaguepedia schedule (independent source) for the confirmation.
sc = pd.read_parquet("data/leaguepedia/schedule.parquet")
sc["start"] = pd.to_datetime(sc.start, utc=True)
maps = json.loads(open("data/leaguepedia/bridge_maps.json", encoding="utf-8").read())
lm = league_map(maps)
sc["lg"] = sc.tournament.map(_league_token).map(lm)

out, idx_cache = [], {}
for r in mt.sort_values("oe_start").itertuples(index=False):
    day = (r.oe_start - pd.Timedelta(hours=6)).floor("D")
    if day not in idx_cache:
        idx_cache.clear()
        idx_cache[day] = L.team_index(tg, day)
    idx = idx_cache[day]
    ka, kb = L.map_pair(r.team, r.opponent, idx)
    status = "skip" if ka is None else ("right" if (ka, kb) == (r.ref_team, r.ref_opp) else "wrong")
    # Stricter confirmation: a scheduled match within 6 h whose two names map (map_team) to the
    # same pair, in a covered competition whose league is one of the two teams' home leagues or
    # an event (international / cup) league.
    conf = False
    if ka is not None:
        w = sc[(sc.start - r.oe_start).abs() <= pd.Timedelta(hours=6)]
        for s in w.itertuples(index=False):
            pair = {L.map_team(s.Team1, idx)[0], L.map_team(s.Team2, idx)[0]}
            if pair == {ka, kb} and isinstance(s.lg, str):
                homes = {idx[ka].get("home"), idx[kb].get("home")}
                if s.lg in homes or s.lg in L.EVENT_LEAGUES:
                    conf = True
                    break
    out.append({"market": r.market, "team": r.team, "opponent": r.opponent, "league": r.oe_league, "start": r.oe_start,
                "status": status, "confirmed": conf, "ka": ka, "kb": kb, "ref_team": r.ref_team, "ref_opp": r.ref_opp,
                "ref_name": r.oe_team_name, "ref_opp_name": r.oe_opp_name})
d = pd.DataFrame(out)
d.to_parquet("data/processed/mapping_check.parquet", index=False)
n = len(d)
print("\ncurrent rule (map_pair):", (d.status.value_counts() / n).round(4).to_dict(), d.status.value_counts().to_dict())
s = d.assign(status=np.where(d.status.ne("skip") & ~d.confirmed, "skip", d.status))
print("with the stricter confirmation:", (s.status.value_counts() / n).round(4).to_dict(), s.status.value_counts().to_dict())
print("schedule coverage check: share of right maps that confirm", round(d[d.status == "right"].confirmed.mean(), 3))

# Patterns in the wrong maps.
names = tg.groupby("team_key").teamname.agg(lambda x: sorted(set(x.dropna()))).to_dict()
acad = r"academy|challenger|youth|rising|next|\bA\b|academia|junior|prime|\bII\b|\b2\b"
w = d[d.status == "wrong"].copy()
def why(x):
    got = names.get(x.ka if x.ka != x.ref_team else x.kb, [""])
    ref = x.ref_name if x.ka != x.ref_team else x.ref_opp_name
    mk = x.team if x.ka != x.ref_team else x.opponent
    g = " / ".join(got)[:40]
    if pd.Series([mk, ref, g]).str.contains(acad, case=False, regex=True).any():
        return "academy / second team", mk, ref, g
    if (x.ka, x.kb) == (x.ref_opp, x.ref_team):
        return "sides swapped", mk, ref, g
    if max((sim(norm(mk), norm(n_)) for n_ in got), default=0) >= 0.85:
        return "similar name", mk, ref, g
    return "renamed / other", mk, ref, g
if len(w):
    w[["pattern", "market_name", "ref_oe_name", "mapped_to"]] = w.apply(lambda x: pd.Series(why(x)), axis=1)
    print("\nwrong maps by pattern:", w.pattern.value_counts().to_dict())
    print("wrong maps confirmed by the stricter rule:", int(w.confirmed.sum()))
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 40)
    print(w[["start", "league", "pattern", "market_name", "ref_oe_name", "mapped_to", "confirmed"]].to_string(index=False))
