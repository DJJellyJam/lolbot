"""H32 step 2: pre-match coach draft rating, diff blue - red, into
data/processed/extra_features_coachdraft.parquet for `gbm --extra coachdraft`.
Rating = sum of the head coach's earlier draft gains (strictly before the game's date,
any team) / (n + 60). Coach from Leaguepedia tenures (scripts/research/coach_draft.py logic).
Coach unknown -> 0. Research only."""
import json
import numpy as np, pandas as pd
from lolbot.matching import norm

K = 60
cg = pd.read_parquet("data/processed/coach_draft_games.parquet")  # team-games with coach + gain (2024-04+)
ten = cg[["team", "coach", "start", "end", "head"]].drop_duplicates()
# Rebuild full tenures (coach_draft_games only kept tenures that had a gain); reuse its source
cc = pd.read_parquet("data/leaguepedia/coach_changes.parquet")
cc = cc[cc.role.isin(["Head Coach", "Coach"])].copy(); cc["head"] = cc.role.eq("Head Coach")
al = json.loads(open("data/leaguepedia/team_aliases.json", encoding="utf-8").read()); aln = {norm(k): v for k, v in al.items()}
nm = pd.read_parquet("data/processed/team_games.parquet", columns=["team_key", "teamname"]).dropna().drop_duplicates()
byname = nm.assign(n=nm.teamname.map(norm)).groupby("n").team_key.agg(lambda s: s.value_counts().index[0]).to_dict()
cc["team_key"] = cc.team.map(lambda n: al.get(n) or aln.get(norm(n)) or byname.get(norm(n)))
cc = cc.dropna(subset=["team_key"]).sort_values("date")
rows = []
for (tk, coach), x in cc.groupby(["team_key", "coach"]):
    start, head = None, False
    for r in x.itertuples(index=False):
        if r.direction == "Join":
            start, head = r.date, r.head
        elif r.direction == "Leave" and start is not None:
            rows.append((tk, coach, start, r.date, head)); start = None
    if start is not None:
        rows.append((tk, coach, start, pd.Timestamp("2030-01-01", tz="UTC"), head))
ten = pd.DataFrame(rows, columns=["team", "coach", "start", "end", "head"])

g = pd.read_parquet("data/processed/games.parquet", columns=["gameid", "date", "blue_key", "red_key"])
long = pd.concat([g.assign(team=g.blue_key, side="blue"), g.assign(team=g.red_key, side="red")])[["gameid", "date", "team", "side"]]
# Coach known >= 24 h before the game (join date), as the H9 coach features.
long["d24"] = long.date - pd.Timedelta(hours=24)
m = long.merge(ten, on="team", how="left")
m = m[(m.d24 >= m.start) & (m.d24 < m.end)].sort_values(["head", "start"]).drop_duplicates(["gameid", "side"], keep="last")
long = long.merge(m[["gameid", "side", "coach"]], on=["gameid", "side"], how="left")
# Coach rating from earlier games' gains (by date, strictly earlier days).
gains = cg[["coach", "date", "gain"]].sort_values("date")
gains["day"] = gains.date.dt.floor("D")
daily = gains.groupby(["coach", "day"]).gain.agg(["sum", "size"]).groupby(level=0).cumsum().reset_index()
long["day"] = long.date.dt.floor("D") - pd.Timedelta(days=1)
out = []
for c, x in long.dropna(subset=["coach"]).groupby("coach"):
    d = daily[daily.coach == c]
    if d.empty:
        out.append(x.assign(rating=0.0)); continue
    mm = pd.merge_asof(x.sort_values("day"), d[["day", "sum", "size"]].sort_values("day"), on="day", direction="backward")
    mm["rating"] = (mm["sum"].fillna(0) / (mm["size"].fillna(0) + K))
    out.append(mm.drop(columns=["sum", "size"]))
r = pd.concat(out)
long = long.drop(columns=["day"]).merge(r[["gameid", "side", "rating"]], on=["gameid", "side"], how="left")
long["rating"] = long.rating.fillna(0.0)
w = long.pivot_table(index="gameid", columns="side", values="rating", aggfunc="first").fillna(0.0)
f = pd.DataFrame({"gameid": w.index, "diff_coach_draft": (w["blue"] - w["red"]).to_numpy() * 100})  # in percentage points
f = g[["gameid"]].merge(f, on="gameid", how="left").fillna({"diff_coach_draft": 0.0})
f.to_parquet("data/processed/extra_features_coachdraft.parquet", index=False)
known = long.coach.notna().mean()
print(f"games {len(f):,}; team-games with a known coach {known:.0%}; nonzero feature {(f.diff_coach_draft != 0).mean():.0%}; "
      f"sd {f.diff_coach_draft.std():.3f} pp")
