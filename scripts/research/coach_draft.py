"""H32 step 1: does a head coach's draft gain persist? Draft gain per team-game = H13
post-draft p - pre-draft p (team's view). Head coach from Leaguepedia roster changes
(Join/Leave, role Head Coach, else Coach), mapped to OE team keys via team_aliases.json.
Persistence on 2024-25 games: random split-half correlation of shrunk per-coach means
(coaches >= 40 games), and old-team vs new-team for coaches who moved. Research only."""
import json
import numpy as np, pandas as pd
from lolbot.matching import norm

K = 60  # shrinkage toward 0 (games)
pp = pd.read_parquet("data/processed/postdraft_game_preds.parquet").dropna(subset=["p_post", "p_blue"])
g = pd.read_parquet("data/processed/games.parquet", columns=["gameid", "blue_key", "red_key"])
pp = pp.merge(g, on="gameid")
tg = pd.concat([pp.assign(team=pp.blue_key, gain=pp.p_post - pp.p_blue),
                pp.assign(team=pp.red_key, gain=-(pp.p_post - pp.p_blue))])[["gameid", "date", "league", "team", "gain"]]
print(f"team-games with a post-draft prediction: {len(tg):,} ({tg.date.min():%Y-%m} .. {tg.date.max():%Y-%m}); "
      f"draft gain sd {tg.gain.std():.4f}")

cc = pd.read_parquet("data/leaguepedia/coach_changes.parquet")
cc = cc[cc.role.isin(["Head Coach", "Coach"])].copy()
cc["head"] = cc.role.eq("Head Coach")
al = json.loads(open("data/leaguepedia/team_aliases.json", encoding="utf-8").read())
aln = {norm(k): v for k, v in al.items()}
names = pd.read_parquet("data/processed/team_games.parquet", columns=["team_key", "teamname"]).dropna().drop_duplicates()
byname = names.assign(n=names.teamname.map(norm)).groupby("n").team_key.agg(lambda s: s.value_counts().index[0]).to_dict()
cc["team_key"] = cc.team.map(lambda n: al.get(n) or aln.get(norm(n)) or byname.get(norm(n)))
print(f"coach rows {len(cc):,}; mapped to an OE team {cc.team_key.notna().mean():.0%}")
cc = cc.dropna(subset=["team_key"]).sort_values("date")

# Tenures: from Join to the coach's next Leave from that team.
ten = []
for (tk, coach), x in cc.groupby(["team_key", "coach"]):
    start, head = None, False
    for r in x.itertuples(index=False):
        if r.direction == "Join":
            start, head = r.date, r.head
        elif r.direction == "Leave" and start is not None:
            ten.append((tk, coach, start, r.date, head)); start = None
    if start is not None:
        ten.append((tk, coach, start, pd.Timestamp("2030-01-01", tz="UTC"), head))
ten = pd.DataFrame(ten, columns=["team", "coach", "start", "end", "head"])
# For each team-game: the head coach in tenure (prefer Head Coach role, then latest start).
tg = tg.merge(ten, on="team")
tg = tg[(tg.date >= tg.start) & (tg.date < tg.end)]
tg = tg.sort_values(["head", "start"]).drop_duplicates(["gameid", "team"], keep="last")
tg.to_parquet("data/processed/coach_draft_games.parquet", index=False)
print(f"team-games with a known coach: {len(tg):,}; coaches {tg.coach.nunique()}")

h = tg[tg.date < pd.Timestamp("2026-01-01", tz="UTC")]
rng = np.random.default_rng(0)
cnt = h.groupby("coach").size()
big = cnt[cnt >= 40].index
rs = []
for seed in range(20):
    r = np.random.default_rng(seed)
    a_, b_ = [], []
    for c in big:
        x = h[h.coach == c].gain.to_numpy()
        m = r.permutation(len(x)); A, B = x[m[: len(x) // 2]], x[m[len(x) // 2:]]
        a_.append(A.sum() / (len(A) + K)); b_.append(B.sum() / (len(B) + K))
    rs.append(np.corrcoef(a_, b_)[0, 1])
r0 = rs[0]; n = len(big)
from math import atanh, sqrt, erf
z = atanh(r0) * sqrt(n - 3); p = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
print(f"split-half (2024-25, {n} coaches with >= 40 games): r = {r0:.3f} (p {p:.3g}); mean over 20 splits {np.mean(rs):.3f}")
# Raw (unshrunk) sd of coach means vs what noise alone gives
mm = h[h.coach.isin(big)].groupby("coach").gain.agg(["mean", "size", "std"])
print(f"sd of coach mean gains {mm['mean'].std():.4f} vs noise sd {np.sqrt((mm['std']**2 / mm['size']).mean()):.4f}")
# Movers: coaches with >= 20 games at two different teams
mv = h.groupby(["coach", "team"]).gain.agg(["mean", "size"]).reset_index()
mv = mv[mv["size"] >= 20]
pairs = []
for c, x in mv.groupby("coach"):
    if len(x) >= 2:
        x = x.sort_values("size", ascending=False)
        pairs.append((x["mean"].iloc[0], x["mean"].iloc[1]))
if len(pairs) >= 5:
    P = np.array(pairs); print(f"movers (>= 20 games at each of two teams): {len(P)}, r = {np.corrcoef(P[:, 0], P[:, 1])[0, 1]:.3f}")
else:
    print(f"movers: only {len(pairs)}")
