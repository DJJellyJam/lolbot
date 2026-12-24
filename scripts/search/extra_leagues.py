"""Part N, B3: do games of competitions OE doesn't cover (second divisions, ...) improve B's RATINGS? 2022-23 only, as of 24 h.
Rules: docs/research_log.md, "Part N, overnight job". Environment as for gates.py; needs overnight.py prep.

  python scripts/search/extra_leagues.py names            (name matching, on the months of player rows that are there)
  python scripts/search/extra_leagues.py run              (needs all months 2020-2023; refuses when names match in under 95%)
  python scripts/search/extra_leagues.py smoke            (code test: no score is printed)
  python scripts/search/extra_leagues.py wait             (unattended: waits for the rows and the search, then runs)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asof as A  # noqa: E402
import engine as E  # noqa: E402
import gates as G  # noqa: E402
import overnight as O  # noqa: E402
import stats  # noqa: E402
from lolbot.lp_bridge import _champ_key  # noqa: E402

H = E.ROOT / "data" / "leaguepedia" / "history"
ROLE = {"top": "top", "jungle": "jng", "mid": "mid", "bot": "bot", "support": "sup"}
END = E.ts("2024-01-01")


def load():
    """Leaguepedia games before 2024 with ten known players, the OE game where there is one, and the name maps learned from the shared games."""
    months = [f"{m:%Y-%m}" for m in pd.date_range("2020-01-01", "2023-12-01", freq="MS")]
    have = [m for m in months if (H / f"players_{m}.parquet").exists()]
    lg = pd.concat([pd.read_parquet(f) for f in sorted(H.glob("games_202[0-3]-*.parquet"))], ignore_index=True)
    lg = lg[lg["GameId"].notna()].drop_duplicates("GameId")
    lp = pd.concat([pd.read_parquet(H / f"players_{m}.parquet") for m in have], ignore_index=True) if have else pd.DataFrame()
    lp["pos"] = lp["Role"].str.lower().map(ROLE)
    lp = lp[lp["pos"].notna()].drop_duplicates(["GameId", "Side", "pos"])
    lg["ck"] = [_champ_key((str(a) + "," + str(b)).split(",")) for a, b in zip(lg["Team1Picks"], lg["Team2Picks"])]
    pg = pd.read_parquet(A.PROC / "player_games.parquet", columns=["gameid", "date", "side", "position", "champion", "player_key", "team_key"], filters=[("date", "<", END)])
    og = pg.groupby("gameid").agg(date=("date", "first"), ck=("champion", _champ_key)).reset_index()
    m = lg.loc[lg["ck"].str.count(r"\|") == 9, ["GameId", "DateTime_UTC", "ck"]].merge(og, on="ck")
    m["gap"] = (m["DateTime_UTC"] - m["date"]).abs()
    m = m[m["gap"] <= pd.Timedelta(hours=36)].sort_values("gap").drop_duplicates("GameId").drop_duplicates("gameid")
    j = lp.merge(m[["GameId", "gameid"]], on="GameId").merge(pg.assign(ch=pg["champion"].str.lower()), left_on=["gameid", lp.merge(m[["GameId", "gameid"]], on="GameId")["Champion"].str.lower()], right_on=["gameid", "ch"])
    j = j[j["player_key"].notna()]
    return have, months, lg, lp, m, j


def maps(j):
    top = lambda a, b: j.groupby([a, b]).size().sort_values(ascending=False).reset_index().drop_duplicates(a).set_index(a)[b]
    return top("Link", "player_key"), top("Team", "team_key")


def names(quiet=False):
    have, months, lg, lp, m, j = load()
    # learned on the games of even days, checked on the odd ones
    odd = j["DateTime_UTC"].dt.dayofyear % 2 == 1
    pm, tm = maps(j[~odd])
    c = j[odd]
    p, t = c["Link"].map(pm), c["Team"].map(tm)
    ok = float((p == c["player_key"])[p.notna()].mean())
    okt = float((t == c["team_key"])[t.notna()].mean())
    P, TM = maps(j)
    ex = lp[~lp["GameId"].isin(m["GameId"])]
    res = dict(months=f"{len(have)} of {len(months)}", shared_games=int(j["GameId"].nunique()), player_match=ok, team_match=okt, extra_games=int(ex["GameId"].nunique()),
               extra_players=int(ex["Link"].nunique()), extra_players_known_in_OE=int(ex["Link"].drop_duplicates().isin(P.index).sum()),
               two_links_one_player=int((P.value_counts() > 1).sum()))
    print("names:", json.dumps(res), flush=True)
    return res, (have, months, lg, lp, m, j, P, TM)


def extend(pack):
    """OE games plus the extra ones, in the engine's format. -> data dict, tables dict, row of every OE game"""
    have, months, lg, lp, m, j, P, TM = pack
    D, T0 = E.data(), A.tables()
    x = lg[~lg["GameId"].isin(m["GameId"]) & (lg["DateTime_UTC"] < END) & lg["Winner"].isin(["1", "2"])].copy()
    w = lp[lp["GameId"].isin(x["GameId"])].copy()
    w["k"] = w["Link"].map(P).fillna("lp:" + w["Link"].astype(str))
    w = w.assign(c=np.where(w["Side"].astype(str) == "1", "blue_", "red_") + w["pos"]).pivot(index="GameId", columns="c", values="k")
    w = w.reindex(columns=[f"{s}_{p}" for s in ("blue", "red") for p in E.POS]).dropna()
    x = x[x["GameId"].isin(w.index)].set_index("GameId")
    from lolbot.lp_bridge import _league_token
    n = lambda c: pd.to_numeric(x[c], errors="coerce")
    g = pd.DataFrame(dict(gameid="lpx:" + x.index, date=x["DateTime_UTC"].to_numpy(), league=("LP:" + x["OverviewPage"].map(_league_token)).to_numpy(), blue_win=(x["Winner"] == "1").astype(float).to_numpy(),
                          margin=(n("Team1Towers") - n("Team2Towers")).abs().to_numpy(), gamelength=(n("Gamelength_Number") * 60).to_numpy(), first=False,
                          blue_key=x["Team1"].map(TM).fillna("lp:" + x["Team1"].astype(str)).to_numpy(), red_key=x["Team2"].map(TM).fillna("lp:" + x["Team2"].astype(str)).to_numpy()))
    for c in w.columns:
        g[c] = w[c].reindex(x.index).to_numpy()
    g["date"] = pd.to_datetime(g["date"], utc=True).astype(D["g"]["date"].dtype)
    old = D["g"].assign(_i=np.arange(len(D["g"])))
    e = pd.concat([old, g.assign(_i=-1)], ignore_index=True).sort_values(["date", "gameid"], kind="stable").reset_index(drop=True)
    row = np.empty(len(old), int)
    isoe = e["_i"].to_numpy() >= 0
    row[e["_i"].to_numpy()[isoe]] = np.flatnonzero(isoe)
    code = {}
    for s_i, s in enumerate(("blue", "red")):
        for p_i, p in enumerate(E.POS):
            code.update({k: v for k, v in zip(D["g"][f"{s}_{p}"], D["lin"][s_i][:, p_i]) if v >= 0})
    num = lambda v: code.setdefault(v, max(D["np"], len(code) + D["np"])) if isinstance(v, str) else -1
    lin = np.array([[[num(p) for p in r] for r in e[[f"{s}_{p}" for p in E.POS]].to_numpy()] for s in ("blue", "red")])
    tc = {}
    for s_i, s in enumerate(("blue", "red")):
        tc.update(dict(zip(D["g"][f"{s}_key"], D["team"][s_i])))
    team = np.array([[tc.setdefault(k, len(tc)) for k in e[f"{s}_key"]] for s in ("blue", "red")])
    lg_ = pd.factorize(e["league"])
    alt = {k: np.full((2, len(e), 5), -1) for k in D["alt"]}
    for k in alt:
        alt[k][:, row] = D["alt"][k]
    X = dict(D, g=e, lin=lin, alt=alt, team=team, nt=len(tc), np=int(lin.max()) + 1, lg=lg_[0], away=np.array([v in E.AWAY for v in lg_[1]]),
             day=(e["date"] - E.ts("1970-01-01")).dt.total_seconds().to_numpy() / 86400)
    end = A.ns(e["date"]) + (e["gamelength"].fillna(2400).to_numpy() * 1e9).astype("int64")
    return X, dict(D=X, g=e, start=A.ns(e["date"]), end=end), row, len(g)


def probs(c, ext):
    """One member as in overnight.raw, monthly; ext: ratings that also saw the extra games. Everything else is the same."""
    if ext is None:
        return O.raw(c, 1)
    X, T, row, _ = ext
    data, tables, rate, ratings = E.data, A.tables, A.rate, E.ratings

    def ratings2(c, alt="last", end=None):
        E.data = lambda: X
        try:
            a, b = ratings(c, alt, end)
        finally:
            E.data = data
        n = int((data()["g"]["date"] < E.ts(end)).sum())
        return a[row[:n]], b[row[:n]]

    def rate2(c, J, rec):
        A.tables = lambda: T
        try:
            return rate(c, J.assign(row=row[J["row"].to_numpy()]), rec)
        finally:
            A.tables = tables
    E.ratings, A.rate = ratings2, rate2
    try:
        return O.raw(c, 1)
    finally:
        E.ratings, A.rate = ratings, rate


def newcomer(limit=20):
    """Series in which an assumed starter has fewer than `limit` OE games before the update."""
    J, rec, _, _ = O.jobs()
    pg = pd.read_parquet(A.PROC / "player_games.parquet", columns=["gameid", "player_key"])
    e = pg["gameid"].map(pd.Series(A.tables()["end"], index=A.tables()["g"]["gameid"]))
    t = {k: np.sort(d.to_numpy()) for k, d in e[pg["player_key"].notna()].groupby(pg["player_key"])}
    v = [any(p is not None and np.searchsorted(t.get(p, np.array([])), U - G.H, side="right") < limit for s in lu for p in s) for lu, U in zip(rec["lineup"], J["U"])]
    return pd.Series(v, index=J["row"].to_numpy())


def run(smoke=False):
    from concurrent.futures import ProcessPoolExecutor
    res, pack = names()
    if not smoke and (len(pack[0]) < len(pack[1]) or res["player_match"] < .95):
        print("NOT RUN:", "player rows are incomplete" if len(pack[0]) < len(pack[1]) else "names match in under 95%")
        return
    ext = extend(pack)
    print("extra games in the ratings:", ext[3], flush=True)
    if smoke:
        for c in O.MEMBERS.values():
            X0, X1 = O.inputs(c), None
            zero = (E.data(), A.tables(), np.arange(len(E.data()["g"])), 0)
            a = probs({**c, "trees": 20}, zero)
            b = O.raw({**c, "trees": 20}, 1)
            print("no extra games gives the same result:", np.nanmax(np.abs(a - b)) < 1e-9)
            r = probs({**c, "trees": 20}, ext)
            print("with extra games: missing", int(np.isnan(r).sum()), "of the same", int(np.isnan(b).sum()), "; changed series", int((np.abs(r - b) > 1e-6).sum()))
            break
        return
    jobs = [(c, x) for x in (None, ext) for c in O.MEMBERS.values()]
    with ProcessPoolExecutor(4) as ex:
        a, b, c, d = ex.map(probs, *zip(*jobs))
    s = E.data()["s"]
    p0, p1 = (E.calibrate(G.mix(*z), "search") for z in ((a, b), (c, d)))
    l0, l1, mi = E.loss(p0), E.loss(p1), s["minor"].to_numpy()
    new = s["row"].map(newcomer()).fillna(False).astype(bool).to_numpy()
    ok = ~np.isnan(l0) & ~np.isnan(l1) & ~np.isnan(p0)
    out = dict(names=res, extra_games=ext[3])
    for n, m in (("minor (verdict)", mi), ("minor with a newcomer", mi & new), ("minor without", mi & ~new), ("major", ~mi)):
        q = ok & m
        x, lo, hi = stats.boot((l1 - l0)[q], s["day"].to_numpy()[q])
        out[n] = dict(n=int(q.sum()), without=float(l0[q].mean()), with_extra=float(l1[q].mean()), diff=x, lo=lo, hi=hi)
        print(f"{n:24s} n {q.sum():6d}  B {l0[q].mean():.5f}  B with extra leagues {l1[q].mean():.5f}  {x:+.5f} [{lo:+.5f}, {hi:+.5f}]")
    print("USEFUL:", "yes" if out["minor (verdict)"]["hi"] < 0 else "no")
    (O.OUT / "extra_leagues.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def waiting(until="2026-12-26T12:00"):
    """Unattended: runs once every month of player rows is there and the overnight search has written its report."""
    import ctypes
    import time
    from datetime import datetime
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # no idle sleep while waiting
    need = [H / f"players_{m:%Y-%m}.parquet" for m in pd.date_range("2020-01-01", "2023-12-01", freq="MS")]
    while datetime.now() < datetime.fromisoformat(until):
        left = sum(not f.exists() for f in need)
        if not left and ((O.OUT / "report.txt").exists() or datetime.now().isoformat() > "2026-12-24T07:00"):
            time.sleep(60)
            return run()
        if datetime.now().minute % 30 == 0:
            print(f"{datetime.now():%H:%M} waiting; months of player rows still missing: {left}", flush=True)
        time.sleep(60)
    print("STOP: time limit, not run")


if __name__ == "__main__":
    import run as R
    R.low_priority()
    {"names": names, "run": run, "smoke": lambda: run(True), "wait": waiting}[sys.argv[1]]()
