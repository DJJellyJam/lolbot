"""Part N, B2: search beyond the edges of the old ranges, around B, on 2022-23 only, scored with data as of 24 h before the match.
Rules: docs/research_log.md, "Part N, overnight job". Environment as for gates.py. Resumable (data/search/overnight/trials.jsonl).

  python scripts/search/overnight.py prep                 (once: feature blocks and as-of inputs)
  python scripts/search/overnight.py search --until 2026-12-24T06:30
  python scripts/search/overnight.py report
"""
import argparse
import ctypes
import json
import os
import pickle
import sys
import threading
import time
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E  # noqa: E402
import gates as G   # noqa: E402
import run as R     # noqa: E402

OUT = E.ROOT / "data" / "search" / "overnight"
T_HL, P_HL = (1, 2, 3, 4, 6), (40, 70, 110, 180, 300)
END, WORKERS = "2024-01-01", 5
RANGE = {**R.RANGE, "k_league": (8, 160, 1, 0), "leaves": (2, 12, 1, 1)}  # hl_team and hl_player come from the lists above
MEMBERS = {"lgb": G.CFG["lgb"], "logit": G.CFG["logit"]}
SHARED = ["w", "k_player", "k_team", "blue_adv", "reg_p", "reg_t", "off_p", "off_t", "new_mult", "new_games", "mov", "halflife", "minor_w"]
OWN = {"lgb": ["trees", "min_leaf", "ff", "bf", "l2"], "logit": ["C"]}


def prep():
    import asof as A
    import prep as PR
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pred").mkdir(exist_ok=True)
    for k in T_HL:
        if not (E.PREP / f"team_{k}.parquet").exists():
            PR.team(k)
    for k in P_HL:
        if not (E.PREP / f"player_{k}_actual.parquet").exists():
            PR.player(k)
    s, st, u = E.data()["s"], A.tables()["start"], A.updates("2021-06-01", END)
    r = s.loc[(s["t"] >= E.ts("2021-07-01")) & (s["t"] < E.ts(END)), "row"].to_numpy()
    J, rec = A.prepare(pd.DataFrame(dict(row=r, h=24, U=u[np.searchsorted(u, st[r] - 24 * G.H - G.MIN15, side="right") - 1])), G.H)
    A.rate = lambda c, J, rec: np.full(len(J), np.nan)
    for i in range(5):
        X, keep = A.frame(dict(hl_team=T_HL[i], hl_player=P_HL[i]), J, rec)
        np.savez(OUT / f"x_{i}.npz", X=X)
    (OUT / "jobs.pkl").write_bytes(pickle.dumps((J, rec, keep)))
    print("prepared", len(J), "series as of 24 h;", X.shape)


@lru_cache(None)
def jobs():
    J, rec, keep = pickle.loads((OUT / "jobs.pkl").read_bytes())
    return J, rec, keep, [np.load(OUT / f"x_{i}.npz")["X"] for i in range(5)]


def inputs(c):
    """Training inputs (actual lineups) and prediction inputs (as of 24 h) for one setting."""
    import asof as A
    c = {**E.BASE, **c}
    J, rec, keep, xs = jobs()
    X, _, k2, diff = E.frames(c, "last", END)
    assert k2 == keep
    a, b = xs[T_HL.index(c["hl_team"])], xs[P_HL.index(c["hl_player"])]
    player = np.array([k.startswith("diff_p_") and k != "diff_p_overlap_prev" for k in keep])
    Xt = np.where(player, b, a)
    Xt[:, keep.index("diff_rating")] = A.rate(c, J, rec)
    return c, X, Xt, keep, diff


def raw(c, step):
    """P(team_a wins a game) per series, trained every `step` months on games that ended 3 days before the month (as in gate 1)."""
    import asof as A
    c, X, Xt, keep, diff = inputs(c)
    D, J = E.data(), jobs()[0]
    y, dt, end = D["g"]["blue_win"].to_numpy(float)[:len(X)], D["g"]["date"].iloc[:len(X)], A.tables()["end"][:len(X)]
    out = np.full(len(J), np.nan)
    ms = pd.date_range("2021-07-01", END, freq=f"{step}MS", tz="UTC").as_unit("ns")
    for a, b in zip(ms[:-1], ms[1:]):
        te = ((J["T"] >= a.value) & (J["T"] < b.value)).to_numpy()
        out[te] = A.fit(c, X, y, dt, D["minor"][:len(X)], end <= a.value - 72 * G.H, Xt[te], keep)
    s = D["s"]
    p = pd.Series(out, index=J["row"].to_numpy()).reindex(s["row"].to_numpy()).to_numpy()
    return np.where(s["flip"], 1 - p, p)


def work(cfg, mode):
    t = time.time()
    pg = raw(cfg, 6 if mode == "screen" else 1)
    i = R.tid(cfg, mode)
    if mode == "full":
        np.save(OUT / "pred" / f"{i}.npy", pg)
    return dict(id=i, mode=mode, cfg=cfg, secs=round(time.time() - t, 1), **E.score(E.calibrate(pg, "search")))


rng = R.rng


def near(cfg, kind, size=.15):
    """A neighbour: the four settings that sat at an edge move often and far, the others sometimes and a little."""
    old, R.RANGE = R.RANGE, RANGE
    try:
        o = R.near(cfg, SHARED + OWN[kind], size, .3)
        o = R.near(o, ["k_league"] + (["leaves"] if kind == "lgb" else []), .5, .6)
    finally:
        R.RANGE = old
    for k, v in (("hl_team", T_HL), ("hl_player", P_HL)):
        if rng.random() < .5:
            o[k] = int(v[int(np.clip(v.index(cfg[k]) + rng.choice([-1, 1]), 0, 4))])
    return o


def grid(cfg, kind):
    """One setting at a time across its extended range: shows whether the optimum lies beyond the old edge."""
    for k, vs in (("k_league", (10, 20, 30, 40, 60, 90, 140)), ("hl_team", T_HL), ("hl_player", P_HL), ("leaves", (2, 3, 4, 6, 9))):
        if k != "leaves" or kind == "lgb":
            for v in vs:
                yield {**cfg, k: float(v) if k == "k_league" else v}


def search(until):
    R.TR, R.OUT, R.work, R.WORKERS = OUT / "trials.jsonl", OUT, work, WORKERS
    R.low_priority()
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    r = R.Runner()
    t0 = datetime.now()

    def guard():
        while datetime.now() < until + timedelta(minutes=15):
            time.sleep(5)
        for p in list(((r.pool and r.pool._processes) or {}).values()):
            p.terminate()
        os._exit(3)
    threading.Thread(target=guard, daemon=True).start()
    at = lambda f: t0 + (until - t0) * f
    for i, (k, c) in enumerate(MEMBERS.items()):
        r.stage = f"{k} centre and grid"
        r.run([c, *grid(c, k)], "full", until)
    for i, (k, c) in enumerate(MEMBERS.items()):
        a, b, e = (.1, .45, .55) if k == "lgb" else (.55, .85, .95)
        r.stage = f"{k} screens"
        recs = r.run((near(c, k) for _ in range(100000)), "screen", at(a + (b - a) * .5))
        top = sorted(recs, key=lambda x: x["minor"])[:8] or [dict(cfg=c)]
        recs += r.run((near(top[int(rng.integers(len(top)))]["cfg"], k, .1) for _ in range(100000)), "screen", at(b))
        r.stage = f"{k} full"
        r.run([x["cfg"] for x in sorted({x["id"]: x for x in recs}.values(), key=lambda x: x["minor"])[:25]], "full", at(e))
    if r.pool:
        r.pool.shutdown(wait=False, cancel_futures=True)
    report()
    print("DONE; failed", r.failed, flush=True)
    os._exit(0)


def report():
    import stats
    rows = [json.loads(x) for x in (OUT / "trials.jsonl").read_text(encoding="utf-8").splitlines()]
    full = {}
    for x in rows:
        if x["mode"] == "full":
            full.setdefault("logit" if x["cfg"].get("model") == "logit" else "lgb", {})[x["id"]] = x
    s = E.data()["s"]
    load = lambda i: np.load(OUT / "pred" / f"{i}.npy")
    L = [f"trials {len(rows)}: {sum(x['mode'] == 'screen' for x in rows)} screens, {sum(x['mode'] == 'full' for x in rows)} full"]
    for k, c in MEMBERS.items():
        b = full[k][R.tid(c, "full")]
        L.append(f"{k}: B's setting {b['minor']:.5f} (minor, 2022-23, as of 24 h); best full {min(x['minor'] for x in full[k].values()):.5f} of {len(full[k])}")
        for g in grid(c, k):
            x = full[k].get(R.tid(g, "full"))
            d = [a for a in ("k_league", "hl_team", "hl_player", "leaves") if g.get(a) != c.get(a)]
            if x and d:
                L.append(f"    {d[0]:9s} {g[d[0]]:>6} (B: {c[d[0]]}): {x['minor'] - b['minor']:+.5f}")
    top = {k: [x["id"] for x in sorted(v.values(), key=lambda x: x["minor"])[:12]] for k, v in full.items()}
    cal = lambda a, b: E.loss(E.calibrate(G.mix(load(a), load(b)), "search"))
    ref = cal(R.tid(MEMBERS["lgb"], "full"), R.tid(MEMBERS["logit"], "full"))
    ok = ~np.isnan(ref) & s["minor"].to_numpy()
    half = (s["t"].dt.isocalendar().week.to_numpy(int) % 2)
    pairs = {(a, b): cal(a, b) for a in top["lgb"] for b in top["logit"]}
    d = np.full(len(s), np.nan)
    for h in (0, 1):  # chosen on the other half of the weeks
        a = min(pairs, key=lambda p: pairs[p][ok & (half != h)].mean())
        m = ok & (half == h)
        d[m] = pairs[a][m] - ref[m]
    x, lo, hi = stats.boot(d[ok], s["day"].to_numpy()[ok])
    best = min(pairs, key=lambda p: pairs[p][ok].mean())
    x2 = pairs[best][ok].mean() - ref[ok].mean()
    win = x <= -.001 and hi < 0
    L += [f"B as of 24 h: {ref[ok].mean():.5f}, n {ok.sum()}", f"best pair on all of 2022-23 (flattering, chosen and scored on the same matches): {x2:+.5f}",
          f"chosen on half the weeks, scored on the other half: {x:+.5f} [{lo:+.5f}, {hi:+.5f}]", "CLEAR WINNER: " + ("yes, may run as a shadow" if win else "no"),
          "best pair settings: " + json.dumps([full[k][i]["cfg"] for k, i in zip(("lgb", "logit"), best)])]
    (OUT / "report.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["prep", "search", "report"])
    ap.add_argument("--until", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    search(datetime.fromisoformat(a.until)) if a.what == "search" else {"prep": prep, "report": report}[a.what]()
