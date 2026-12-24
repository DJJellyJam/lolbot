"""B1: who starts game 1? Candidates and their chances, using only what is known at the update before (24 h before the match).

  python scripts/improve/lineup_model.py log  <box>           every appearance (OE + Leaguepedia games OE lacks) -> <box>/appear.pkl
  python scripts/improve/lineup_model.py cand <box> <k> <n>    candidates of the k-th of n parts of the teams   -> <box>/cand_<k>.parquet
"""
import glob
import pickle
import re
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

ROOT, DAY, HOUR = H.ROOT, 86400 * 10**9, H.HOUR
POS = ["top", "jng", "mid", "bot", "sup"]
ORG = re.compile(r"\b(academy|youth|challengers?|juniors?|rising|esports?|e sports?|gaming|team|club|prime|blue|white|young|next|rookies|talents?)\b")


def appearances(box):
    """rows: t (start), e (end), team, role, player, game; keys are OE's wherever the player or team is known there."""
    from lolbot import lp_bridge as B
    b = H.setup(box)
    pg = pd.read_parquet(b / "proc" / "player_games.parquet", columns=["gameid", "date", "side", "position", "champion", "player_key", "team_key"])
    gm = pd.read_parquet(b / "proc" / "games.parquet", columns=["gameid", "date", "gamelength"])
    L = ROOT / "data" / "leaguepedia" / "history"
    lg = pd.concat([pd.read_parquet(f, columns=["GameId", "DateTime_UTC", "Gamelength_Number", "Team1", "Team2", "Team1Picks", "Team2Picks"]) for f in sorted(glob.glob(str(L / "games_202[0-5]-*.parquet")))]).dropna(subset=["GameId"]).drop_duplicates("GameId")
    lp = pd.concat([pd.read_parquet(f, columns=["GameId", "Link", "Side", "Role"]) for f in sorted(glob.glob(str(L / "players_202[0-5]-*.parquet")))]).drop_duplicates(["GameId", "Side", "Role"])
    lg["ck"] = [B._champ_key((str(x) + "," + str(y)).split(",")) for x, y in zip(lg["Team1Picks"], lg["Team2Picks"])]
    og = gm.merge(pg.groupby("gameid")["champion"].agg(B._champ_key).rename("ck"), on="gameid")
    m = lg.loc[lg["ck"].str.count(r"\|") == 9].merge(og, on="ck")
    m["gap"] = (m["DateTime_UTC"] - m["date"]).abs()
    m = m[m["gap"] <= pd.Timedelta(hours=36)].sort_values("gap").drop_duplicates("GameId").drop_duplicates("gameid")
    lp["side"], lp["position"] = lp["Side"].astype(str).map({"1": "Blue", "2": "Red"}), lp["Role"].map(B.ROLE)
    lp = lp.dropna(subset=["side", "position", "Link"])
    j = lp.merge(m[["GameId", "gameid"]], on="GameId").merge(pg, on=["gameid", "side", "position"])
    top = lambda d, a, c: d.dropna(subset=[a, c]).groupby(a)[c].agg(lambda s: s.value_counts().index[0]).to_dict()
    player = top(j, "Link", "player_key")
    tk = j.merge(lg[["GameId", "Team1", "Team2"]], on="GameId")
    tk["n"] = np.where(tk["side"] == "Blue", tk["Team1"], tk["Team2"])
    team = top(tk.drop_duplicates(["GameId", "side"]), "n", "team_key")
    x = lp[~lp["GameId"].isin(m["GameId"])].merge(lg, on="GameId")
    x["n"] = np.where(x["side"] == "Blue", x["Team1"], x["Team2"])
    ns = lambda s: pd.DatetimeIndex(s).as_unit("ns").asi8
    t = ns(x["DateTime_UTC"])
    a = pd.DataFrame(dict(t=t, e=t + (pd.to_numeric(x["Gamelength_Number"], errors="coerce").fillna(40).to_numpy() * 60e9).astype("int64"), team=x["n"].map(lambda v: team.get(v, f"lp:{v}")).to_numpy(),
                          role=x["position"].map(POS.index).to_numpy(), player=x["Link"].map(lambda v: player.get(v, f"lp:{v}")).to_numpy(), game=x["GameId"].to_numpy(), oe=False))
    o = pg.merge(gm[["gameid", "gamelength"]], on="gameid")
    o = o[o["position"].isin(POS)]
    t = ns(o["date"])
    o = pd.DataFrame(dict(t=t, e=t + (o["gamelength"].fillna(2400).to_numpy() * 1e9).astype("int64"), team=o["team_key"].to_numpy(), role=o["position"].map(POS.index).to_numpy(), player=o["player_key"].to_numpy(), game=o["gameid"].to_numpy(), oe=True))
    # a Leaguepedia game not matched by its champions may still be one OE has: same team within 20 minutes
    q = pd.merge_asof(a.sort_values("t"), o[["t", "team"]].drop_duplicates().sort_values("t").assign(hit=1), on="t", by="team", direction="nearest", tolerance=20 * 60 * 10**9)
    dup = set(q.loc[q["hit"] == 1, "game"])
    a = a[~a["game"].isin(dup)]
    out = pd.concat([o, a]).dropna(subset=["player"]).sort_values(["t", "game"], kind="stable").reset_index(drop=True)
    print(f"appearances {len(out)}: OE {len(o)}, only on Leaguepedia {len(a)} ({a['game'].nunique()} games, {a['team'].str.startswith('lp:').mean():.0%} of rows by teams OE never had); dropped as duplicates {len(dup)} games")
    names = {**{f"lp:{v}": v for v in x["n"].dropna().unique()}, **{k: n for n, k in team.items()}}
    (b / "appear.pkl").write_bytes(pickle.dumps((out, names)))


FEATS = ["is_now", "is_last", "s5", "s10", "s20", "d30", "streak", "since_here", "games_since", "any20", "total_here", "total", "elsewhere", "else_days", "else_sister", "joined", "left", "sub",
         "sister_only", "turnover", "changes5", "gap", "known", "opening", "minor", "n_cand", "best_other", "same_league", "role"]


def candidates(box, k, n):
    b = H.setup(box)
    import asof as A
    import engine as E
    import run as R
    R.low_priority()
    from lolbot import lineups as LU
    from lolbot.matching import norm
    J, rec = pickle.loads((b / "jobs.pkl").read_bytes())
    ap, names = pickle.loads((b / "appear.pkl").read_bytes())
    g = A.tables()["g"]
    # teams: games in order with the five starters; players: appearances in order
    T = {}
    for tm, d in ap.groupby("team", sort=False):
        gi = d.groupby("game", sort=False)
        lu = np.full((gi.ngroups, 5), None, object)
        i = pd.factorize(d["game"])[0]
        lu[i, d["role"].to_numpy()] = d["player"].to_numpy()
        f = ~pd.Series(i).duplicated().to_numpy()
        T[tm] = (d["t"].to_numpy()[f], d["e"].to_numpy()[f], lu)
    P = {p: (d["e"].to_numpy(), d["team"].to_numpy()) for p, d in ap.groupby("player", sort=False)}
    org = lambda tm: " ".join(ORG.sub(" ", norm(names.get(tm, ""))).split())
    by_org = defaultdict(set)
    for tm in T:
        o = org(tm)
        if len(o) >= 3:
            by_org[o].add(tm)
    rc = pd.read_parquet(b / "proc" / "roster_changes.parquet")
    rc = rc[rc["role"].fillna("").str.lower().isin(LU.LP_ROLE)]
    rc = rc.assign(tn=rc["team"].map(norm), base=rc["player"].map(LU._base), r=rc["role"].str.lower().map(LU.LP_ROLE).map(POS.index), t=pd.DatetimeIndex(pd.to_datetime(rc["date"], utc=True)).as_unit("ns").asi8,
                   sub=rc["role_modifier"].fillna("").str.lower().str.contains("sub|trainee|stand", regex=True), way=rc["direction"].str.lower()).sort_values("t", kind="stable")
    rc = {tn: list(zip(d["t"], d["base"], d["r"], d["way"], d["sub"])) for tn, d in rc.groupby("tn")}
    nm, _, by = A.moves()

    def key(base, team, U):
        d = by.get(base)
        m = np.searchsorted(d[0], U) if d is not None else 0
        if not m:
            return f"new:{base}"
        same = np.flatnonzero(d[1][:m] == team)
        return d[2][same[-1]] if len(same) else d[2][m - 1]

    lg, minor, day = g["league"].to_numpy(), E.data()["minor"], A.tables()["start"]
    # a league's opening: first game after a break of 21 days or more
    opening = {}
    for l, d in pd.DataFrame(dict(l=lg, t=day)).groupby("l"):
        t = np.sort(d["t"].to_numpy())
        opening[l] = t[np.r_[True, np.diff(t) > 21 * DAY]]
    tk = {s: g[f"{s}_key"].to_numpy() for s in ("blue", "red")}
    act = {s: g[[f"{s}_{p}" for p in POS]].to_numpy(object) for s in ("blue", "red")}
    teams = sorted({x for s in tk for x in tk[s][J["row"]]})
    mine = set(teams[k::n])
    out = []
    for j, (row, U, st) in enumerate(zip(J["row"], J["U"], J["T"])):
        for si, s in enumerate(("blue", "red")):
            tm = tk[s][row]
            if tm not in mine:
                continue
            t, e, lu = T.get(tm, (np.array([]), np.array([]), np.empty((0, 5), object)))
            m = bisect_right(e, U - HOUR)
            now, truth = rec["lineup"][j][si], act[s][row]
            L20, t20 = lu[max(0, m - 20):m][::-1], t[max(0, m - 20):m][::-1]  # newest first
            changes = [sum(x != y for x, y in zip(a, c)) for a, c in zip(L20[:-1], L20[1:])]
            sis = by_org.get(org(tm), set()) - {tm}
            pool = Counter()
            for p in {x for x in L20[:10].ravel() if x is not None}:
                pe, pt = P[p]
                w = pt[np.searchsorted(pe, U - 180 * DAY):bisect_right(pe, U - HOUR)]
                pool.update(set(w) - {tm})
            sis = sis | {x for x, c in pool.items() if c >= 3}
            mv = [x for tn in nm.get(tm, ()) for x in rc.get(tn, ()) if U - 200 * DAY <= x[0] <= U - DAY]
            joined, left, sub = {}, {}, {}
            for d0, base, r, way, sb in sorted(mv, key=lambda x: x[0]):
                q = key(base, tm, U)
                if way == "leave":
                    left[q] = d0
                    joined.pop(q, None)
                else:
                    joined[q] = d0
                    sub[q] = (sb, r)
                    left.pop(q, None)
            op = opening.get(lg[row])
            o = op[np.searchsorted(op, st, side="right") - 1] if op is not None else st
            for r in range(5):
                col = L20[:, r] if len(L20) else np.array([], object)
                c = {now[r]} | set(col) | {q for q, (sb, rr) in sub.items() if rr == r and q in joined}
                sx = {}
                for x in sis:
                    if x in T:
                        mm = bisect_right(T[x][1], U - HOUR)
                        if mm and U - T[x][1][mm - 1] < 60 * DAY and T[x][2][mm - 1, r] is not None:
                            sx[T[x][2][mm - 1, r]] = 1
                own = c | set()
                c = (c | set(sx)) - {None}
                rows = []
                for p in c:
                    hit = np.flatnonzero(col == p) if len(col) else np.array([], int)
                    pe, pt = P.get(p, (np.array([]), np.array([], object)))
                    pm = bisect_right(pe, U - HOUR)
                    pe, pt = pe[:pm], pt[:pm]
                    here = pt == tm if pm else np.array([], bool)
                    lh = pe[np.flatnonzero(here)[-1]] if here.any() else None
                    oth = np.flatnonzero(~here) if pm else []
                    lo = pe[oth[-1]] if len(oth) else None
                    w = .5 ** ((U - t20) / DAY / 30) if len(t20) else np.array([])
                    streak = 0
                    while streak < len(col) and col[streak] == p:
                        streak += 1
                    rows.append([j, si, p, float(p == truth[r])] + [float(p == now[r]), float(len(col) > 0 and col[0] == p), (hit < 5).sum() / max(min(len(col), 5), 1), (hit < 10).sum() / max(min(len(col), 10), 1), len(hit) / max(len(col), 1),
                                 float(w[hit].sum() / w.sum()) if len(w) else np.nan, streak, (U - lh) / DAY if lh is not None else np.nan, float(hit[0]) if len(hit) else np.nan, float((L20 == p).any(axis=1).sum()) if len(L20) else 0.,
                                 float(here.sum()), float(pm), float(lo is not None and (lh is None or lo > lh)), (U - lo) / DAY if lo is not None else np.nan, float(lo is not None and pt[oth[-1]] in sis),
                                 (U - joined[p]) / DAY if p in joined else np.nan, (U - left[p]) / DAY if p in left else np.nan, float(sub.get(p, (False,))[0]), float(p not in own),
                                 float(np.mean(changes)) if changes else np.nan, float(sum(changes[:5])), (st - t20[0]) / DAY if len(t20) else np.nan, float(m), (st - o) / DAY, float(minor[row]), float(len(c)), 0., 0., float(r)])
                for a in rows:
                    a[4 + FEATS.index("best_other")] = max([x[4 + FEATS.index("d30")] for x in rows if x is not a and x[4 + FEATS.index("d30")] == x[4 + FEATS.index("d30")]], default=0.)
                out += rows
    d = pd.DataFrame(out, columns=["job", "side", "player", "y"] + FEATS).drop(columns="same_league")
    d.to_parquet(b / f"cand_{k}.parquet", index=False)
    print(k, "rows", len(d), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "log":
        appearances(sys.argv[2])
    else:
        candidates(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
