"""Part L (A2/A4): false alarms of the per-team freshness guard. For every H35 bet, the real 2026
Leaguepedia schedule is compared with the COMPLETE game data (every game that had ended by then), so any
block comes from forfeits, uncovered competitions, names or score mismatches, not from late data.

    python scripts/research/guard_check.py PART PARTS names   # every part first, then:
    python scripts/research/guard_check.py 0 PARTS
"""
import json, sys
import pandas as pd
from lolbot.freshguard import bridge_names, covered_fn, missing
from lolbot.live import map_team, team_index
g = pd.read_parquet("data/processed/games.parquet")
g = g[g.date >= pd.Timestamp("2026-06-15", tz="UTC")]
g["end"] = g.date + pd.to_timedelta(g.gamelength.fillna(2400), unit="s")
s = pd.read_parquet("data/leaguepedia/schedule.parquet"); s["start"] = pd.to_datetime(s.start, utc=True)
s = s[(s.start >= g.date.min()) & (s.start < pd.Timestamp("2026-11-02", tz="UTC"))]
tg = pd.read_parquet("data/processed/team_games.parquet", columns=["date", "team_key", "teamname", "league"])
idx, names = team_index(tg, pd.Timestamp("2026-11-01", tz="UTC"), 240), bridge_names()
ALL = pd.unique(pd.concat([s.Team1, s.Team2]).dropna())
KEY = {n: names[n] for n in ALL if names.get(n) in idx}
i, n_ = (int(x) for x in (sys.argv[1:3] or (0, 1)))
MAPS = "data/processed/guard_check_names_%d.json"
if sys.argv[3:] == ["names"]:  # other names: the slower fuzzy match of the live code, part i of n
    json.dump({n: map_team(n, idx)[0] for n in sorted(set(ALL) - set(KEY))[i::n_]}, open(MAPS % i, "w", encoding="utf-8"))
    sys.exit(print(f"names part {i} done: {len(ALL)} names, {len(ALL) - len(KEY)} not in the learned table"))
for f in range(n_):
    KEY.update(json.load(open(MAPS % f, encoding="utf-8")))
s["a"], s["b"] = s.Team1.map(KEY), s.Team2.map(KEY)
ser = pd.read_parquet("data/processed/series.parquet").set_index("series_id")[["team_a", "team_b"]]
b = pd.read_parquet("data/processed/entry_check_h35.parquet"); b = b[b.rule == "timing"]
cov, out = covered_fn(), []
for r in b.itertuples():
    # finished long enough ago (8 h) that the match was surely over at the bet
    w = s[(s.start > r.t - pd.Timedelta(days=10)) & (s.start < r.t - pd.Timedelta(hours=8))]
    k = set(ser.loc[r.series_id]); w = w[w.a.isin(k) | w.b.isin(k)]  # only these teams' matches matter
    m = missing(w, g[(g.end <= r.t) & (g.date > r.t - pd.Timedelta(days=11))], KEY.get, r.t, cov)
    m = m[m.k1.isin(k) | m.k2.isin(k)]
    out += [dict(series_id=r.series_id, venue=r.venue, covered=x.covered, match=f"{x.Team1} - {x.Team2} {x.start:%m-%d} {x.tournament} need {x.need} have {x.have}") for x in m.itertuples()]
o = pd.DataFrame(out, columns=["series_id", "venue", "covered", "match"]); n = len(b)
k = o.series_id + o.venue; c = k[o.covered.astype(bool)]
print(f"H35 bets {n}; falsely blocked: {k.nunique()} ({k.nunique() / n:.1%}); by a covered competition {c.nunique()}, only by an uncovered one {k.nunique() - c.nunique()}")
print(o.groupby(["covered", "match"]).size().sort_values(ascending=False).head(25).to_string())
o.to_parquet("data/processed/guard_check.parquet", index=False)
