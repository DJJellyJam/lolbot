"""Lineup guess (B1, single best guess): who starts for a team in its next match. SHADOW ONLY: the primary model keeps "last lineup plus dated moves".

Candidates per team and role: the present guess, everyone who started there in the team's last 20 games, listed arrivals, and players of a sister team. A
small boosted-tree model (trained on 2021-25 line-ups, no match results, no 2026) gives each a chance; the best one is used. The same code makes the
research tables (scripts/improve/lineup_model.py), so live and the 2024-25 test can't drift apart.

    python -m lolbot.lineup_guess     # appearances of all players -> data/processed/appear.pkl (step of the daily update)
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

ROOT = Path(__file__).resolve().parents[2]
PROC, LP = ROOT / "data" / "processed", ROOT / "data" / "leaguepedia"
MODEL = ROOT / "data" / "paper" / "lineup_model.txt"
HOUR = 3600 * 10**9
DAY = 24 * HOUR
POS = ["top", "jng", "mid", "bot", "sup"]
ORG = re.compile(r"\b(academy|youth|challengers?|juniors?|rising|esports?|e sports?|gaming|team|club|prime|blue|white|young|next|rookies|talents?)\b")
FEATS = ["is_now", "is_last", "s5", "s10", "s20", "d30", "streak", "since_here", "games_since", "any20", "total_here", "total", "elsewhere", "else_days", "else_sister", "joined", "left", "sub",
         "sister_only", "turnover", "changes5", "gap", "known", "opening", "minor", "n_cand", "best_other", "same_league", "role"]
USED = [f for f in FEATS if f != "same_league"]  # a leftover that is always 0
D, F = FEATS.index("d30"), FEATS.index("best_other")
ns = lambda s: pd.DatetimeIndex(s).as_unit("ns").asi8


def appearances(pg, gm, lg, lp):
    """Every appearance in a starting line-up: rows t (start), e (end), team, role, player, game; keys are OE's wherever the player or team is known there.
    pg, gm: our player and game tables; lg, lp: Leaguepedia scoreboard games and players (all leagues, also those OE lacks). Returns (rows, team names)."""
    from lolbot import lp_bridge as B
    lg, lp = lg.copy(), lp.copy()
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
    return out, names


class World:
    """Everything known about who played where, in order, for quick look-ups at a moment U."""

    def __init__(self, ap: pd.DataFrame, names: dict, pg: pd.DataFrame, rc: pd.DataFrame):
        from lolbot import lineups as LU
        from lolbot.matching import norm
        self.names, self.T = names, {}
        for tm, d in ap.groupby("team", sort=False):  # teams: games in order with the five starters
            i = pd.factorize(d["game"])[0]
            lu = np.full((i.max() + 1, 5), None, object)
            lu[i, d["role"].to_numpy()] = d["player"].to_numpy()
            f = ~pd.Series(i).duplicated().to_numpy()
            self.T[tm] = (d["t"].to_numpy()[f], d["e"].to_numpy()[f], lu)
        self.P = {p: (d["e"].to_numpy(), d["team"].to_numpy()) for p, d in ap.groupby("player", sort=False)}
        self.by_org = defaultdict(set)
        for tm in self.T:
            o = self.org(tm)
            if len(o) >= 3:
                self.by_org[o].add(tm)
        rc = rc[rc["role"].fillna("").str.lower().isin(LU.LP_ROLE)]
        rc = rc.assign(tn=rc["team"].map(norm), base=rc["player"].map(LU._base), r=rc["role"].str.lower().map(LU.LP_ROLE).map(POS.index), t=ns(pd.to_datetime(rc["date"], utc=True)),
                       sub=rc["role_modifier"].fillna("").str.lower().str.contains("sub|trainee|stand", regex=True), way=rc["direction"].str.lower()).sort_values("t", kind="stable")
        self.moves = {tn: list(zip(d["t"], d["base"], d["r"], d["way"], d["sub"])) for tn, d in rc.groupby("tn")}
        self.lp = rc.loc[~rc["sub"] | (rc["way"] == "leave"), "tn"].unique()  # the teams lineups.roster_adjusted knows
        p = pg.dropna(subset=["playername"])[["player_key", "playername", "team_key", "date"]].sort_values("date", kind="stable")
        p = p.assign(base=p["playername"].map({x: LU._base(x) for x in p["playername"].unique()}), t=ns(p["date"]))
        self.by = {k: (d["t"].to_numpy(), d["team_key"].to_numpy(), d["player_key"].to_numpy()) for k, d in p[p["base"].isin(set(rc["base"]))].groupby("base")}
        self.oe_names = pg[["team_key", "teamname"]].dropna().drop_duplicates().groupby("team_key")["teamname"].agg(lambda s: {norm(x) for x in s}).to_dict()
        self.nm: dict = {}

    def org(self, tm: str) -> str:
        from lolbot.matching import norm
        return " ".join(ORG.sub(" ", norm(self.names.get(tm, ""))).split())

    def lp_names(self, tm: str) -> set:
        """The team's names on Leaguepedia's list of moves (rule of lineups.roster_adjusted)."""
        from lolbot.matching import sim
        if tm not in self.nm:
            n0 = self.oe_names.get(tm, set())
            hit = {t for t in self.lp if t in n0}
            if not hit:
                for n in n0:
                    b = max(self.lp, key=lambda t: sim(n, t), default=None)
                    if b is not None and sim(n, b) >= .85:
                        hit.add(b)
            self.nm[tm] = hit
        return self.nm[tm]

    def player(self, base: str, team: str, U: int) -> str:
        d = self.by.get(base)
        m = np.searchsorted(d[0], U) if d is not None else 0
        if not m:
            return f"new:{base}"
        same = np.flatnonzero(d[1][:m] == team)
        return d[2][same[-1]] if len(same) else d[2][m - 1]

    def candidates(self, tm: str, now: list, U: int, st: int, o: int, minor: bool, post: int = HOUR) -> list[list]:
        """Rows [role, player, *FEATS] for a match starting at st, seen at U (ns). now: the present guess (last line-up plus dated moves); o: the start of the
        league's first match after its last break of 21 days or more; post: how long after its end a game is known."""
        out = []
        t, e, lu = self.T.get(tm, (np.array([]), np.array([]), np.empty((0, 5), object)))
        m = bisect_right(e, U - post)
        L20, t20 = lu[max(0, m - 20):m][::-1], t[max(0, m - 20):m][::-1]  # newest first
        changes = [sum(x != y for x, y in zip(a, c)) for a, c in zip(L20[:-1], L20[1:])]
        sis = self.by_org.get(self.org(tm), set()) - {tm}
        pool = Counter()
        for p in {x for x in L20[:10].ravel() if x is not None}:
            pe, pt = self.P[p]
            w = pt[np.searchsorted(pe, U - 180 * DAY):bisect_right(pe, U - post)]
            pool.update(set(w) - {tm})
        sis = sis | {x for x, c in pool.items() if c >= 3}
        mv = [x for tn in self.lp_names(tm) for x in self.moves.get(tn, ()) if U - 200 * DAY <= x[0] <= U - DAY]
        joined, left, sub = {}, {}, {}
        for d0, base, r, way, sb in sorted(mv, key=lambda x: x[0]):
            q = self.player(base, tm, U)
            if way == "leave":
                left[q] = d0
                joined.pop(q, None)
            else:
                joined[q] = d0
                sub[q] = (sb, r)
                left.pop(q, None)
        for r in range(5):
            col = L20[:, r] if len(L20) else np.array([], object)
            c = {now[r]} | set(col) | {q for q, (sb, rr) in sub.items() if rr == r and q in joined}
            sx = {}
            for x in sis:
                if x in self.T:
                    mm = bisect_right(self.T[x][1], U - post)
                    if mm and U - self.T[x][1][mm - 1] < 60 * DAY and self.T[x][2][mm - 1, r] is not None:
                        sx[self.T[x][2][mm - 1, r]] = 1
            own = c | set()
            c = (c | set(sx)) - {None}
            rows = []
            for p in c:
                hit = np.flatnonzero(col == p) if len(col) else np.array([], int)
                pe, pt = self.P.get(p, (np.array([]), np.array([], object)))
                pm = bisect_right(pe, U - post)
                pe, pt = pe[:pm], pt[:pm]
                here = pt == tm if pm else np.array([], bool)
                lh = pe[np.flatnonzero(here)[-1]] if here.any() else None
                oth = np.flatnonzero(~here) if pm else []
                lo = pe[oth[-1]] if len(oth) else None
                w = .5 ** ((U - t20) / DAY / 30) if len(t20) else np.array([])
                streak = 0
                while streak < len(col) and col[streak] == p:
                    streak += 1
                rows.append([r, p, float(p == now[r]), float(len(col) > 0 and col[0] == p), (hit < 5).sum() / max(min(len(col), 5), 1), (hit < 10).sum() / max(min(len(col), 10), 1), len(hit) / max(len(col), 1),
                             float(w[hit].sum() / w.sum()) if len(w) else np.nan, streak, (U - lh) / DAY if lh is not None else np.nan, float(hit[0]) if len(hit) else np.nan, float((L20 == p).any(axis=1).sum()) if len(L20) else 0.,
                             float(here.sum()), float(pm), float(lo is not None and (lh is None or lo > lh)), (U - lo) / DAY if lo is not None else np.nan, float(lo is not None and pt[oth[-1]] in sis),
                             (U - joined[p]) / DAY if p in joined else np.nan, (U - left[p]) / DAY if p in left else np.nan, float(sub.get(p, (False,))[0]), float(p not in own),
                             float(np.mean(changes)) if changes else np.nan, float(sum(changes[:5])), (st - t20[0]) / DAY if len(t20) else np.nan, float(m), (st - o) / DAY, float(minor), float(len(c)), 0., 0., float(r)])
            for a in rows:
                a[2 + F] = max([x[2 + D] for x in rows if x is not a and x[2 + D] == x[2 + D]], default=0.)
            out += rows
        return out


def openings(leagues, starts) -> dict:
    """Per league the starts (ns) of the first match after each break of 21 days or more."""
    out = {}
    for l, d in pd.DataFrame(dict(l=leagues, t=starts)).groupby("l"):
        t = np.sort(d["t"].to_numpy())
        out[l] = t[np.r_[True, np.diff(t) > 21 * DAY]]
    return out


def opening(op: dict, league: str, st: int) -> int:
    x = op.get(league)
    return st if x is None or st < x[0] else x[np.searchsorted(x, st, side="right") - 1]


def choose(rows: pd.DataFrame, now: list[str | None]) -> list[str | None]:
    """The likeliest player per role; the present guess where nobody has a chance."""
    out = [x if isinstance(x, str) else None for x in now]
    for r, p in rows.sort_values(["p", "is_now"], ascending=False, kind="stable").drop_duplicates("role")[["role", "player"]].itertuples(index=False):
        out[int(r)] = p
    return out


class Guesser:
    """Called by live.features_for with the matches and the assumed line-ups; returns the likeliest ones."""

    def __init__(self, games: pd.DataFrame, pg: pd.DataFrame, now: pd.Timestamp, mu: pd.DataFrame, box: dict | None = None, post: int = 0):
        import lightgbm as lgb
        box = box or pickle.loads((PROC / "appear.pkl").read_bytes())
        if box["games"] != len(games) or box["to"] != games["date"].max():
            raise RuntimeError(f"appear.pkl was made from other tables ({box['games']} games to {box['to']}); python -m lolbot.lineup_guess")
        self.w = box.get("world") or World(box["ap"], box["names"], pg, pd.read_parquet(LP / "roster_changes.parquet"))
        self.model, self.U, self.post = lgb.Booster(model_str=MODEL.read_text(encoding="utf-8")), ns([now])[0], post
        st = ns(pd.to_datetime(mu["start"], utc=True))
        self.op = openings([*games["league"], *mu["league"]], np.r_[ns(games["date"]), st])
        self.changed, self.rows = 0, None

    def __call__(self, m: pd.DataFrame, assumed: dict) -> dict:
        from lolbot.evaluate import MAJOR_LEAGUES
        out, keys = [], []
        for gid, a, b, start, lg in zip(m["gameid"], m["team_a"], m["team_b"], ns(m["start"]), m["league"]):
            for side, tm in (("Blue", a), ("Red", b)):
                now = [x if isinstance(x, str) else None for x in assumed[(gid, side, tm)]]
                keys.append((gid, side, tm))
                out += [[len(keys) - 1, *x] for x in self.w.candidates(tm, now, self.U, int(start), opening(self.op, lg, int(start)), lg not in MAJOR_LEAGUES, self.post)]
        d = pd.DataFrame(out, columns=["k", "role", "player", *FEATS]) if out else pd.DataFrame(columns=["k", "role", "player", "is_now", "p"])
        if "role" in d.columns and len(d):
            d = d.loc[:, ~d.columns.duplicated()]
            d["p"] = self.model.predict(d[USED].astype(float))
        self.rows, by = d, dict(list(d.groupby("k")))
        res = {k: choose(by[i], assumed[k]) if i in by else assumed[k] for i, k in enumerate(keys)}
        none = lambda lu: [x if isinstance(x, str) else None for x in lu]
        self.changed = sum(none(res[k]) != none(assumed[k]) for k in keys)
        return res


def tables() -> None:
    """appear.pkl: all appearances known today. Scoreboards: the stored history up to 2025, then the daily files."""
    from lolbot.fsio import _swap
    c = ["GameId", "DateTime_UTC", "Gamelength_Number", "Team1", "Team2", "Team1Picks", "Team2Picks"]
    h = LP / "history"
    lg = pd.concat([pd.read_parquet(f, columns=c) for f in [*sorted(glob.glob(str(h / "games_202[0-5]-*.parquet"))), LP / "sb_games.parquet"]]).dropna(subset=["GameId"]).drop_duplicates("GameId")
    lp = pd.concat([pd.read_parquet(f, columns=["GameId", "Link", "Side", "Role"]) for f in [*sorted(glob.glob(str(h / "players_202[0-5]-*.parquet"))), LP / "sb_players.parquet"]]).drop_duplicates(["GameId", "Side", "Role"])
    pg = pd.read_parquet(PROC / "player_games.parquet", columns=["gameid", "date", "side", "position", "champion", "player_key", "playername", "team_key", "teamname"])
    gm = pd.read_parquet(PROC / "games.parquet", columns=["gameid", "date", "gamelength"])
    ap, names = appearances(pg.drop(columns=["playername", "teamname"]), gm, lg, lp)
    tmp = PROC / "appear.pkl.tmp"
    tmp.write_bytes(pickle.dumps(dict(ap=ap, names=names, games=len(gm), to=gm["date"].max())))
    _swap(tmp, PROC / "appear.pkl")


if __name__ == "__main__":
    tables()
