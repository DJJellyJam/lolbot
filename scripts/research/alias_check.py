"""J6: what-if for four extra MANUAL_NAMES (applied live 2026-12-22): re-run the live mapping + schedule
confirmation on every 2026 Kalshi market. Usage: alias_check.py k/n (shard) | alias_check.py report"""
import json, sys
import numpy as np, pandas as pd
import lolbot.live as L
from lolbot.lp_bridge import _league_token, league_map
from lolbot.matching import norm

NEW = {"LOS": "LØS", "Vivo Keyd Stars": "Keyd Stars", "Los Heretics": "Team Heretics Academy",
       "Los Heretics (OLD)": "Team Heretics Academy", "DRX": "Kiwoom DRX"}
d = pd.read_parquet("data/processed/mapping_check.parquet").sort_values("start").reset_index(drop=True)
if sys.argv[1] != "report":
    # the names are live since 2026-12-22: test the live table itself
    assert all(L.MANUAL_NAMES.get(norm(a)) == norm(b) for a, b in NEW.items())
    k, n = map(int, sys.argv[1].split("/"))
    names = {norm(x) for x in NEW}
    # only markets that name one of these teams, or any market of a series against them, can change
    hit = d.team.map(norm).isin(names) | d.opponent.map(norm).isin(names) | d.ref_name.map(norm).isin(set(L.MANUAL_NAMES.values())) | d.ref_opp_name.map(norm).isin(set(L.MANUAL_NAMES.values()))
    d = d[hit]
    days = (d.start - pd.Timedelta(hours=6)).dt.floor("D"); u = {x: i for i, x in enumerate(sorted(days.unique()))}
    d = d[days.map(u) % n == k]
    tg = pd.read_parquet("data/processed/team_games.parquet")
    sc = pd.read_parquet("data/leaguepedia/schedule.parquet"); sc["start"] = pd.to_datetime(sc.start, utc=True)
    lm = league_map(json.load(open("data/leaguepedia/bridge_maps.json", encoding="utf-8")))
    sc["lg"] = sc.tournament.map(_league_token).map(lm)
    out, day0 = [], None
    for r in d.itertuples():
        day = (r.start - pd.Timedelta(hours=6)).floor("D")
        if day != day0:
            idx, day0 = L.team_index(tg, day), day
        a, b = L.map_pair(r.team, r.opponent, idx); conf = False
        if a:
            homes = {idx[a].get("home"), idx[b].get("home")}
            for s in sc[(sc.start - r.start).abs() <= pd.Timedelta(hours=6)].itertuples():
                if isinstance(s.lg, str) and (s.lg in homes or s.lg in L.EVENT_LEAGUES) and {L.map_team(s.Team1, idx)[0], L.map_team(s.Team2, idx)[0]} == {a, b}:
                    conf = True; break
        out.append({"market": r.market, "st2": "skip" if not a else "right" if (a, b) == (r.ref_team, r.ref_opp) else "wrong", "conf2": conf,
                    "got": f"{sorted(idx[a]['oe_names'])} v {sorted(idx[b]['oe_names'])}" if a else ""})
    pd.DataFrame(out).to_parquet(f"data/processed/alias_check_{k}.parquet"); print("shard", k, len(out))
else:
    n = pd.concat([pd.read_parquet(f"data/processed/alias_check_{k}.parquet") for k in range(4)])
    x = d.merge(n, on="market", how="left")
    old = np.where(x.confirmed, x.status, "skip"); new = np.where(x.st2.isna(), old, np.where(x.conf2.fillna(False).astype(bool), x.st2, "skip"))
    print("re-checked", len(n), "of", len(d)); print(pd.crosstab(pd.Series(old, name="old"), pd.Series(new, name="new")))
    ch = x[(old == "skip") & (new != "skip")]; print("recovered by league:", ch.groupby(["league", "st2"]).size().to_dict())
    print(x[(new == "wrong") & (old != "wrong")][["start", "league", "team", "opponent", "ref_name", "ref_opp_name", "got"]].to_string())
    print("lost:", ((old == "right") & (new != "right")).sum())
    b = pd.read_parquet("data/processed/entry_check_h35.parquet"); b = b[(b.rule == "timing") & (b.venue == "kalshi")]
    j = pd.read_parquet("data/processed/coverage_j6.parquet").set_index("market").series_id
    print("series recovered", j.reindex(ch.market).nunique(), "| H35 bets recovered", b.series_id.isin(set(j.reindex(ch.market))).sum(), "of", len(b))
