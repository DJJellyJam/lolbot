"""Part N: what the search's models would have said at an earlier moment, from finished games only.

frame(cfg, jobs) builds the model inputs for (series, update time) pairs. A game is known at update U if it ended `post` before U.
Reference for the live code (gate 4) and source of the as-of predictions of gates 1 and 3 and of the H35 run. Needs the environment of gates.py.
"""
import bisect
import os
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import engine as E

PROC = Path(os.environ["LOLBOT_SEARCH_PROC"])
OUT = E.ROOT / "data" / "search" / "gates"
POS = E.POS
ns = lambda s: pd.DatetimeIndex(s).as_unit("ns").asi8
H, DAY = 3600 * 10**9, 86400 * 10**9


def updates(a="2023-01-01", b="2026-12-22"):
    """07:30 and 19:30 Central, as UTC nanoseconds."""
    d = pd.date_range(a, b, freq="D")
    t = pd.DatetimeIndex(np.sort(np.r_[(d + pd.Timedelta(hours=7.5)).values, (d + pd.Timedelta(hours=19.5)).values]))
    return ns(t.tz_localize("America/Chicago").tz_convert("UTC"))


@lru_cache(None)
def tables():
    D = E.data()
    g = D["g"]
    end = ns(g["date"]) + (g["gamelength"].fillna(2400).to_numpy() * 1e9).astype("int64")
    return dict(D=D, g=g, start=ns(g["date"]), end=end)


# ------------------------------------------------------------------ roster moves (same rule as lineups.roster_adjusted, indexed)

@lru_cache(None)
def moves():
    from lolbot import lineups as LU
    from lolbot.matching import norm, sim
    pg = pd.read_parquet(PROC / "player_games.parquet", columns=["player_key", "playername", "team_key", "teamname", "date"])
    names = pg[["team_key", "teamname"]].dropna().drop_duplicates().groupby("team_key")["teamname"].agg(lambda s: {norm(x) for x in s}).to_dict()
    p = pg.dropna(subset=["playername"]).sort_values("date", kind="stable")
    p = p.assign(base=p["playername"].map(LU._base), t=ns(p["date"]))
    by = {k: (d["t"].to_numpy(), d["team_key"].to_numpy(), d["player_key"].to_numpy()) for k, d in p.groupby("base")}
    rc = pd.read_parquet(PROC / "roster_changes.parquet")
    rc = rc[rc["role"].fillna("").str.lower().isin(LU.LP_ROLE)].copy()
    rc["pos"], rc["base"], rc["tn"] = rc["role"].str.lower().map(LU.LP_ROLE), rc["player"].map(LU._base), rc["team"].map(norm)
    st = ~rc["role_modifier"].fillna("").str.lower().str.contains("sub|trainee|stand", regex=True)
    rc = rc[st | (rc["direction"].str.lower() == "leave")]
    rc["t"] = ns(rc["date"])
    lp = rc["tn"].unique()
    f = OUT / "team_names.pkl"
    if f.exists():
        m = pickle.loads(f.read_bytes())
    else:
        m = {}
        for k, nn in names.items():
            hit = {t for t in lp if t in nn}
            if not hit:
                for n in nn:
                    b = max(lp, key=lambda t: sim(n, t), default=None)
                    if b is not None and sim(n, b) >= .85:
                        hit.add(b)
            m[k] = hit
        f.write_bytes(pickle.dumps(m))
    return m, {t: d.sort_values("date", kind="stable") for t, d in rc.groupby("tn")}, by


@lru_cache(None)
def team_moves(team):
    m, by_team, _ = moves()
    hit = [by_team[n] for n in sorted(m.get(team, ())) if n in by_team]
    if not hit:
        return None
    d = pd.concat(hit).sort_values("date", kind="stable") if len(hit) > 1 else hit[0]
    return d["t"].to_numpy(), list(zip(d["base"], d["direction"].str.lower(), d["pos"]))


def adjust(team, lineup, prev, U):
    """Last lineup with the moves dated from the day of the team's last game to 24 h before U."""
    tm = team_moves(team)
    lineup = list(lineup)
    if tm is None:
        return lineup
    t, mv = tm
    lo = -1 if prev is None else prev // DAY * DAY
    for i in np.flatnonzero((t <= U - DAY) & (t >= lo)):
        base, way, pos = mv[i]
        pk = None
        d = moves()[2].get(base)
        if d is not None:
            n = np.searchsorted(d[0], U)
            if n:
                same = np.flatnonzero(d[1][:n] == team)
                pk = d[2][same[-1]] if len(same) else d[2][n - 1]
        if way == "leave":
            lineup = [None if pk is not None and x == pk else x for x in lineup]
        else:
            lineup[POS.index(pos)] = pk if pk is not None else f"new:{base}"
    return lineup


# ------------------------------------------------------------------ per-team and per-player states after each game

@lru_cache(None)
def team_rows(hl):
    """Per team: games in order with the form AFTER each."""
    from lolbot import features as F
    t = tables()
    tg = pd.read_parquet(PROC / "team_games.parquet")
    s = F._team_stats(tg).sort_values(["team_key", "date", "gameid"], kind="stable").reset_index(drop=True)
    c = [x for x in s.columns if x not in ("team_key", "gameid", "side", "date")]
    w = s.groupby("team_key", sort=False)[c].ewm(halflife=hl, ignore_na=True).mean().reset_index(level=0, drop=True).to_numpy(float)
    end = pd.Series(t["end"], index=t["g"]["gameid"]).reindex(s["gameid"]).to_numpy()
    return c, {k: (ns(s["date"].iloc[i]), end[i], w[i]) for k, i in s.groupby("team_key", sort=False).indices.items()}


@lru_cache(None)
def team_history():
    """Per team in game order: lineup, patch, residual against the current rating, early-patch skill after each game."""
    from lolbot.extra_features import EARLY
    t = tables()
    g = t["g"]
    hp = pd.read_parquet(PROC / "hybrid_game_preds.parquet", columns=["gameid", "p_blue"]).drop_duplicates("gameid").set_index("gameid")["p_blue"]
    res = g["blue_win"].to_numpy(float) - hp.reindex(g["gameid"]).to_numpy(float)
    P = g["patch"].astype(str).to_numpy()
    out = {}
    lu = {s: g[[f"{s}_{p}" for p in POS]].to_numpy(object) for s in ("blue", "red")}
    rows = pd.concat([pd.DataFrame(dict(team=g[f"{s}_key"], i=np.arange(len(g)), sg=v)) for s, v in (("blue", 1), ("red", -1))]).sort_values(["team", "i"], kind="stable")
    for k, d in rows.groupby("team", sort=False):
        i, sg = d["i"].to_numpy(), d["sg"].to_numpy()
        r, p = res[i] * sg, P[i]
        cnt = pd.Series(p).groupby(p).cumcount().to_numpy()
        e = pd.Series(np.where(cnt < EARLY, r, np.nan))
        m, n = e.ewm(halflife=15, ignore_na=True).mean().ffill().to_numpy(), e.notna().cumsum().to_numpy()
        out[k] = dict(start=t["start"][i], end=t["end"][i], patch=p, resid=r, skill=np.nan_to_num(m * n / (n + 10)), lineup=[lu["blue" if a == 1 else "red"][j] for a, j in zip(sg, i)])
    return out


@lru_cache(None)
def league_patches():
    t = tables()
    g = t["g"]
    ok = g["patch"].notna().to_numpy()
    p = g["patch"].astype(str).to_numpy()
    return {k: (t["end"][i], p[i]) for k, i in ((k, np.array([x for x in v if ok[x]])) for k, v in g.groupby("league").indices.items()) if len(i)}, (t["end"], p)


@lru_cache(None)
def states(hl):
    from lolbot import lineups as LU
    LU.P_HALFLIFE = hl
    t = tables()
    pg = pd.read_parquet(PROC / "player_games.parquet")
    st = LU.player_states(pg)
    e = pd.Series(t["end"], index=t["g"]["gameid"])
    q = pg[pg["player_key"].notna()].sort_values(["player_key", "date", "gameid"], kind="stable")
    st["end"] = e.reindex(q["gameid"]).to_numpy()
    st = st[st["end"].notna()]
    return st.assign(date=pd.to_datetime(st["end"].astype("int64"), utc=True)).drop(columns="end")


# ------------------------------------------------------------------ jobs: (series, update) -> assumed lineups, patch, counts

def prepare(jobs, post, own_patch=False, moves_before=0):
    """own_patch, moves_before (ns): only for the check against the search code, which knows the match's patch and reads moves 6 h before.
    jobs: row (game index of the series' first game), U (ns). Adds everything that doesn't depend on model settings."""
    t = tables()
    g, th = t["g"], team_history()
    lp, (aend, apatch) = league_patches()
    J = jobs.reset_index(drop=True).copy()
    J["id"] = [f"j{i}" for i in range(len(J))]
    rec = {k: [] for k in ("lineup", "n", "last", "g30", "pg", "pr", "sk", "now", "ov")}
    lg, keys = g["league"].to_numpy(), {s: g[f"{s}_key"].to_numpy() for s in ("blue", "red")}
    for row, U, T in zip(J["row"], J["U"], t["start"][J["row"]]):
        e, p = lp.get(lg[row], (np.array([]), None))
        k = np.flatnonzero(e <= U - post)
        patch = p[k[-1]] if len(k) else (apatch[np.flatnonzero(aend <= U - post)[-1]])
        if own_patch:
            patch = apatch[row]
        side = {x: [] for x in rec}
        for s in ("blue", "red"):
            h = th[keys[s][row]]
            a = np.flatnonzero(h["end"][:np.searchsorted(h["start"], T)] <= U - post)
            n = len(a)
            prev = h["start"][a[-1]] if n else None
            raw = list(h["lineup"][a[-1]]) if n else [None] * 5
            raw = [x if isinstance(x, str) else None for x in raw]
            # A team without a known game has no known name either, so its roster moves can't be found (live can't; fixed in gate 4).
            lu = adjust(keys[s][row], raw, prev, U - moves_before) if n else raw
            q = h["patch"][a] == patch
            c, sk = int(q.sum()), h["skill"][a[-1]] if n else 0.
            side["lineup"].append(lu)
            side["n"].append(a)
            side["last"].append(prev)
            side["g30"].append(int((h["start"][a] >= T - 30 * DAY).sum()))
            side["pg"].append(min(c, 20))
            side["pr"].append(np.nansum(h["resid"][a][q]) / (c + 3))
            side["sk"].append(sk)
            side["now"].append(sk * (c < 5))
            side["ov"].append(float(len(set(filter(None, lu)) & set(filter(None, raw)))) if any(lu) else 5.)
        for x in rec:
            rec[x].append(side[x])
    J["T"] = t["start"][J["row"]]
    J["post"] = post
    return J, rec


def rate(c, J, rec):
    """Rating gap at U: games in date order, exactly as the live code would replay them (copy of the state, then late finishers)."""
    t = tables()
    D, g = t["D"], t["g"]
    code = {}
    for s_i, s in enumerate(("blue", "red")):  # the engine's player numbers
        for p_i, p in enumerate(POS):
            for k, v in zip(g[f"{s}_{p}"], D["lin"][s_i][:, p_i]):
                if v >= 0:
                    code[k] = v
    P, T, L, step = machine(c)
    order = np.argsort(J["U"].to_numpy(), kind="stable")
    out, done, late, n = np.full(len(J), np.nan), 0, [], len(g)
    start, end, dd, yy = t["start"], t["end"], D["day"], g["date"].dt.year.to_numpy()
    U_, R_, post = J["U"].to_numpy(), J["row"].to_numpy(), int(J["post"].iloc[0])
    w = c["w"]
    i = 0
    while i < len(order):
        U = U_[order[i]]
        while done < n and end[done] <= U - post:  # everything up to `done` is known
            step(done)
            done += 1
        extra = [k for k in range(done, bisect.bisect_left(start, U)) if end[k] <= U - post]
        saved = None
        if extra:
            saved = snapshot(P, T, L)
            for k in extra:
                step(k)
        while i < len(order) and U_[order[i]] == U:
            j = order[i]
            row = R_[j]
            now, lg, yr = dd[row], D["lg"][row], yy[row]
            v = []
            for s_i in (0, 1):
                tr = T.value(D["team"][s_i][row], lg, now, yr)
                q = []
                for x in rec["lineup"][j][s_i]:
                    if x is None:
                        continue
                    if x in code:
                        q.append(P.value(code[x], lg, now, yr))
                    else:
                        m = P.mean(lg, now)
                        q.append(m - P.off if m is not None else 1400.)
                v.append(w * sum(q) / len(q) + (1 - w) * tr if q else tr)
            out[j] = v[0] - v[1]
            i += 1
        if saved:
            restore(P, T, L, saved)
    return out


def snapshot(P, T, L):
    return [[list(x.r), list(x.n), list(x.y), list(x.home), list(x.snap), [dict(d) for d in x.seen]] for x in (P, T)] + [list(L)]


def restore(P, T, L, z):
    for x, v in zip((P, T), z):
        x.r, x.n, x.y, x.home, x.snap, x.seen = v
    L[:] = z[2]


def machine(c):
    """The engine's rating loop as a step function."""
    D = tables()["D"]
    g = D["g"]
    L = [0.] * (D["lg"].max() + 1)
    P, T = E.Pool(D["np"], c["off_p"], c["reg_p"], L, len(L)), E.Pool(D["nt"], c["off_t"], c["reg_t"], L, len(L))
    lgs, day, yr, y, mg = D["lg"].tolist(), D["day"].tolist(), g["date"].dt.year.tolist(), g["blue_win"].tolist(), g["margin"].fillna(7).tolist()
    lb, lr_, tb, tr = (x.tolist() for x in (D["lin"][0], D["lin"][1], D["team"][0], D["team"][1]))
    w, away = c["w"], D["away"].tolist()
    mult = [1 + (c["new_mult"] - 1) * (np.exp(-i / max(c["new_games"], 1)) if c["smooth_new"] else i < c["new_games"]) for i in range(401)]

    def step(i):
        now, lg, yy = day[i], lgs[i], yr[i]
        rt = (T.get(tb[i], lg, now, yy), T.get(tr[i], lg, now, yy))
        ps = ([p for p in lb[i] if p >= 0], [p for p in lr_[i] if p >= 0])
        st = [w * sum([P.get(p, lg, now, yy) for p in q]) / len(q) + (1 - w) * r if q else r for q, r in zip(ps, rt)]
        if y[i] != y[i]:
            return
        e = (y[i] - 1 / (1 + 10 ** (-(st[0] - st[1] + c["blue_adv"]) / 400))) * (1 - c["mov"] + c["mov"] * mg[i] / 7)
        if c["k_league"]:
            hb, hr = T.home[tb[i]], T.home[tr[i]]
            if hb >= 0 and hr >= 0 and hb != hr:
                L[hb] += c["k_league"] * e
                L[hr] -= c["k_league"] * e
        for sg, tm, q in ((1, tb[i], ps[0]), (-1, tr[i], ps[1])):
            for pool, k, es in ((T, c["k_team"], (tm,)), (P, c["k_player"], q)):
                for x in es:
                    pool.r[x] = pool.cur(x) + sg * k * e * mult[min(pool.n[x], 400)]
                    pool.n[x] += 1
                    if not away[lg] or pool.home[x] < 0:
                        pool.home[x] = lg if not away[lg] else -1
                    if pool.home[x] >= 0:
                        pool.snap[x] = L[pool.home[x]]
                    pool.seen[lg][x] = now
    return P, T, L, step


def frame(c, J, rec):
    """Model inputs in the engine's column order."""
    from lolbot import lineups as LU
    c = {**E.BASE, **c}
    g = tables()["g"]
    names, tr = team_rows(int(c["hl_team"]))
    keys = {s: g[f"{s}_key"].to_numpy() for s in ("blue", "red")}
    nan = np.full(len(names), np.nan)
    f = np.empty((2, len(J), len(names)))
    tgt, ids = [], J["id"].to_numpy()
    for j, row in enumerate(J["row"]):
        for s_i, s in enumerate(("blue", "red")):
            a = rec["n"][j][s_i]
            f[s_i, j] = tr[keys[s][row]][2][a[-1]] if len(a) else nan
            tgt += [(ids[j], "Blue" if s_i == 0 else "Red", keys[s][row], p, J["U"].iloc[j] - J["post"].iloc[j] + 1) for p in rec["lineup"][j][s_i] if p is not None]
    t = pd.DataFrame(tgt, columns=["gameid", "side", "team_key", "player_key", "date"])
    t["date"] = pd.to_datetime(t["date"], utc=True)
    lf = LU.lineup_features(states(int(c["hl_player"])), t)
    b, r = (lf[lf["side"] == s].set_index("gameid").drop(columns="side").reindex(ids) for s in ("Blue", "Red"))
    col = {f"diff_{x}": f[0, :, i] - f[1, :, i] for i, x in enumerate(names)}
    col.update({f"diff_{x}": (b[x] - r[x]).to_numpy(float) for x in b.columns})
    two = lambda k: np.array([[np.nan if v is None else v for v in x] for x in rec[k]], float)
    ln, last = np.array([[len(x) for x in z] for z in rec["n"]], float), two("last")
    rest = (J["T"].to_numpy()[:, None] - last) / DAY
    col["diff_games"], col["diff_rest_days"], col["diff_games_30d"] = ln[:, 0] - ln[:, 1], rest[:, 0] - rest[:, 1], two("g30")[:, 0] - two("g30")[:, 1]
    for k, n in (("pg", "patch_games"), ("pr", "patch_resid"), ("sk", "adapt_skill"), ("now", "adapt_now"), ("ov", "p_overlap_prev")):
        v = two(k)
        col[f"diff_{n}"] = v[:, 0] - v[:, 1]
    col["diff_rating"] = rate(c, J, rec)
    rows = J["row"].to_numpy()
    col["playoffs"], col["international"], col["game_num"] = g["playoffs"].to_numpy(float)[rows], g["international"].to_numpy(float)[rows], np.ones(len(J))
    keep = [x for x in E.ORDER]
    return np.column_stack([col[x] for x in keep]), keep


def fit(c, X, y, dt, minor, cut, Xt, keep):
    """The engine's fit on games known before `cut` (boolean mask given as cut), predicting Xt."""
    c = {**E.BASE, **c}
    tr = cut & (dt >= E.ts(c["start"])).to_numpy() & ~np.isnan(y)
    ref = dt[tr].max()
    w = np.ones(tr.sum())
    if c["halflife"]:
        w *= .5 ** ((ref - dt[tr]).dt.total_seconds().to_numpy() / 86400 / c["halflife"])
    if c["minor_w"] != 1:
        w *= np.where(minor[tr], c["minor_w"], 1)
    w = None if np.ptp(w) == 0 else w / w.mean()
    return E.fit_predict(c, X[tr], y[tr], w, Xt, np.array([k.startswith("diff_") for k in keep]), keep)
