"""JOB 2: the unattended model search. Plan and pass rules: docs/research_log.md, "Model search, 2026-12-23".

  python scripts/search/run.py --stop 15:45      resumable: finished trials are read back from data/search/trials.jsonl
"""
import argparse
import ctypes
import hashlib
import itertools
import json
import os
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E  # noqa: E402

OUT = E.ROOT / "data" / ("search_test" if E.TEST else "search")
TR, DAILY, PRED = OUT / "trials.jsonl", OUT / "daily", OUT / "pred"
WORKERS = 2 if E.TEST else 8


def low_priority():
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)  # below normal
    # Hidden background processes are otherwise put on slow, power-saving cores (half the speed); priority stays below normal.
    st = (ctypes.c_ulong * 3)(1, 1, 0)
    k.SetProcessInformation(ctypes.c_void_p(k.GetCurrentProcess()), 4, ctypes.byref(st), ctypes.sizeof(st))


def free_gb():
    class M(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(x, ctypes.c_ulonglong) for x in ("tot", "avail", "a", "b", "c", "d", "e")]
    m = M()
    m.l = ctypes.sizeof(M)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.avail / 2**30, shutil.disk_usage(OUT).free / 2**30


def log(*a):
    print(f"{datetime.now():%H:%M:%S}", *a, flush=True)


def tid(cfg, mode):
    return hashlib.md5((mode + json.dumps(cfg, sort_keys=True)).encode()).hexdigest()[:14]


def work(cfg, mode):
    """mode: screen (search window, 6-monthly) | full (search, monthly) | confirm (2024-25, monthly, roster lineups)"""
    t = time.time()
    win = "confirm" if mode == "confirm" else "search"
    pg = E.raw(cfg, win, (12 if mode == "screen" else 6) if E.TEST else (6 if mode == "screen" else 1))
    p = E.calibrate(pg, win)
    i = tid(cfg, mode)
    s, l = E.data()["s"], E.loss(p)
    m = ~np.isnan(p) & s["minor"].to_numpy()
    np.save(DAILY / f"{i}.npy", pd.Series(np.where(m, l, 0.)).groupby(s["day"].to_numpy()).sum().to_numpy().astype(np.float32))
    if mode != "screen":
        np.save(PRED / f"{i}.npy", pg.astype(np.float32))
    return dict(id=i, mode=mode, cfg=cfg, secs=round(time.time() - t, 1), **E.score(p))


class Runner:
    def __init__(self):
        self.done, self.failed, self.pool, self.stage = {}, 0, None, ""
        if TR.exists():
            for x in TR.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(x)
                    self.done[r["id"]] = r
                except ValueError:
                    pass
            log("resumed with", len(self.done), "finished trials")

    def new_pool(self, kill=False):
        if self.pool:
            if kill:
                for p in list((self.pool._processes or {}).values()):
                    p.terminate()
            self.pool.shutdown(wait=False, cancel_futures=True)
        self.pool = ProcessPoolExecutor(WORKERS, initializer=low_priority)

    def run(self, gen, mode, until, tag=""):
        """Runs configs from an iterator until it ends or the clock says stop. -> finished records"""
        if not self.pool:
            self.new_pool()
        gen, live, out, last = iter(gen), {}, [], time.time()
        more = True
        while more or live:
            while more and len(live) < WORKERS + 2:
                if datetime.now() >= until:
                    more = False
                    break
                mem, disk = free_gb()
                if mem < 3 or disk < 20:
                    log(f"LOW RESOURCES: {mem:.1f} GB memory, {disk:.0f} GB disk free; waiting")
                    time.sleep(20)
                    break
                try:
                    cfg = next(gen)
                except StopIteration:
                    more = False
                    break
                i = tid(cfg, mode)
                if i in self.done:
                    out.append(self.done[i])
                    continue
                try:
                    live[self.pool.submit(work, cfg, mode)] = cfg
                except BrokenProcessPool:
                    self.new_pool()
            if not live:
                continue
            ok, _ = wait(live, timeout=30, return_when=FIRST_COMPLETED)
            for f in ok:
                cfg = live.pop(f)
                last = time.time()
                try:
                    r = f.result()
                    r["stage"], r["at"] = tag or self.stage, datetime.now().isoformat(timespec="seconds")
                    with open(TR, "a", encoding="utf-8") as h:
                        h.write(json.dumps(r) + "\n")
                    self.done[r["id"]] = r
                    out.append(r)
                except BrokenProcessPool:
                    self.failed += 1 + len(live)
                    log("FAILED: a worker died; pool restarted,", 1 + len(live), "trials skipped")
                    live.clear()
                    self.new_pool()
                    break
                except Exception as e:
                    self.failed += 1
                    log("FAILED trial skipped:", repr(e)[:300], json.dumps(cfg)[:300])
            if live and time.time() - last > 900:
                self.failed += len(live)
                log("FAILED: no trial finished in 15 minutes; pool restarted,", len(live), "trials skipped")
                live.clear()
                self.new_pool(kill=True)
                last = time.time()
        return out


rng = np.random.default_rng(20261223)
U = lambda a, b: round(float(rng.uniform(a, b)), 4)
G = lambda a, b: round(float(np.exp(rng.uniform(np.log(a), np.log(b)))), 5)
C = lambda *x: x[rng.integers(len(x))]
RANGE = {  # name: (low, high, log scale, integer)
    "w": (.4, 1, 0, 0), "k_player": (12, 90, 1, 0), "k_team": (12, 110, 1, 0), "blue_adv": (8, 45, 0, 0), "reg_p": (0, .7, 0, 0), "reg_t": (0, .8, 0, 0),
    "off_p": (30, 350, 0, 0), "off_t": (0, 250, 0, 0), "new_mult": (1, 4, 0, 0), "new_games": (3, 40, 1, 1), "mov": (0, 1, 0, 0), "k_league": (1, 40, 1, 0),
    "trees": (80, 1500, 1, 1), "leaves": (4, 63, 1, 1), "min_leaf": (40, 1500, 1, 1), "ff": (.25, 1, 0, 0), "bf": (.5, 1, 0, 0), "l2": (.1, 100, 1, 0), "l1": (.05, 30, 1, 0),
    "halflife": (250, 2000, 1, 0), "minor_w": (1, 3, 0, 0), "C": (1e-4, 1, 1, 0), "et_leaf": (15, 250, 1, 1), "et_mf": (.15, .9, 0, 0), "nn_h": (6, 64, 1, 1), "nn_a": (.01, 50, 1, 0), "nn_it": (4, 25, 1, 1)}
RATING = ["w", "k_player", "k_team", "blue_adv", "reg_p", "reg_t", "off_p", "off_t", "new_mult", "new_games", "mov", "k_league", "smooth_new"]
LGB = ["trees", "leaves", "min_leaf", "ff", "bf", "l2", "l1", "halflife", "minor_w", "start", "mono"]


def draw(k):
    if k == "smooth_new":
        return C(0, 1)
    if k == "start":
        return C("2020-01-01", "2021-01-01")
    if k == "mono":
        return C(0, 1)
    if k in ("mov", "k_league", "l1", "halflife") and rng.random() < .4:
        return 0.
    if k == "minor_w" and rng.random() < .4:
        return 1.
    lo, hi, lg, it = RANGE[k]
    v = G(lo, hi) if lg else U(lo, hi)
    return int(round(v)) if it else v


def near(cfg, keys, size=.15, share=1.):
    """A close neighbour: every setting moved by up to `size` of its range."""
    out = dict(cfg)
    for k in keys:
        if k not in RANGE or rng.random() > share:
            continue
        v = cfg.get(k, E.BASE.get(k, 0))
        if v == 0 and k in ("mov", "k_league", "l1", "halflife"):
            continue
        lo, hi, lg, it = RANGE[k]
        f, inv = (np.log, np.exp) if lg else (float, float)
        x = np.clip(f(max(v, lo) if lg else v) + rng.uniform(-size, size) * (f(hi) - f(lo)), f(lo), f(hi))
        out[k] = int(round(inv(x))) if it else round(float(inv(x)), 5)
    return out


def hl_near(cfg):
    from prep import P_HL, T_HL
    o = dict(cfg)
    for k, v in (("hl_team", T_HL), ("hl_player", P_HL)):
        if rng.random() < .35:
            o[k] = int(v[int(np.clip(v.index(cfg.get(k, E.BASE[k])) + C(-1, 1), 0, len(v) - 1))])
    return o


def table(recs, keys):
    d = pd.DataFrame([{**{k: {**E.BASE, **r["cfg"]}.get(k, 0) for k in keys}, "minor": r["minor"], "id": r["id"]} for r in recs])
    X = d[keys].copy()
    if "start" in X:
        X["start"] = (X["start"] == "2020-01-01").astype(float)
    for k in keys:
        if k in RANGE and RANGE[k][2]:
            X[k] = np.log(X[k].astype(float).clip(lower=RANGE[k][0] / 2))
    return d, X.astype(float)


IMPORTANCE = {}


def rank(recs, keys, tag):
    """Records sorted by half own score, half smoothed score; also stores which settings mattered."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance
    recs = list({r["id"]: r for r in recs}.values())
    if len(recs) < 12:
        return sorted(recs, key=lambda r: r["minor"])
    d, X = table(recs, keys)
    y = d["minor"].clip(upper=d["minor"].quantile(.9)).to_numpy()
    rf = RandomForestRegressor(300, min_samples_leaf=4, max_features=.5, oob_score=True, n_jobs=1, random_state=0).fit(X, y)
    pi = permutation_importance(rf, X, y, n_repeats=5, random_state=0).importances_mean
    tot = max(pi.sum(), 1e-12)
    rows = []
    for k, v in sorted(zip(keys, pi), key=lambda z: -z[1]):
        x = pd.to_numeric(X[k])
        q = pd.qcut(x.rank(method="first"), 4, labels=False) if x.nunique() > 4 else pd.factorize(x, sort=True)[0]
        g = pd.DataFrame({"q": q, "x": d[k], "y": d["minor"]}).groupby("q")
        rows.append(dict(setting=k, share=round(float(v / tot), 3), best_range=" .. ".join(str(z) for z in g["x"].agg(["min", "max"]).loc[g["y"].median().idxmin()]),
                         best_median=round(float(g["y"].median().min()), 5), worst_median=round(float(g["y"].median().max()), 5)))
    IMPORTANCE[tag] = dict(n=len(recs), oob_r2=round(float(rf.oob_score_), 2), rows=rows)
    (OUT / "importance.json").write_text(json.dumps(IMPORTANCE, indent=1), encoding="utf-8")
    sm = .5 * d["minor"].to_numpy() + .5 * rf.oob_prediction_
    return [recs[i] for i in np.argsort(sm)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop", default="15:45")
    ap.add_argument("--start", default=None, help="pretend start time for the time plan, HH:MM")
    ap.add_argument("--minutes", type=float, default=None, help="test: squeeze the whole plan into this many minutes")
    a = ap.parse_args()
    at = lambda s: datetime.combine(datetime.now().date(), datetime.strptime(s, "%H:%M").time())
    hard, t0 = at(a.stop), datetime.now() if not a.start else at(a.start)
    if a.minutes:
        hard = datetime.now() + timedelta(minutes=a.minutes)
    low_priority()
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # awake while this process lives
    for d in (DAILY, PRED):
        d.mkdir(parents=True, exist_ok=True)
    R = Runner()

    def guard():
        while datetime.now() < hard:
            time.sleep(5)
        log("HARD STOP")
        for p in list(((R.pool and R.pool._processes) or {}).values()):
            p.terminate()
        os._exit(3)
    threading.Thread(target=guard, daemon=True).start()
    span = (hard - t0).total_seconds()
    T = lambda f: t0 + timedelta(seconds=span * f)
    state = dict(started=datetime.now().isoformat(timespec="seconds"), notes=[])
    note = lambda s: (state["notes"].append(s), log("NOTE", s))

    def save():
        (OUT / "state.json").write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")

    def stage(name, sampler, keys, until_screen, until_full, center, local=None):
        """Random screens (first global, then half near the best so far), neighbour check, best 10% in full. -> new centre settings"""
        R.stage = name
        recs = []
        try:
            mid = datetime.now() + (until_screen - datetime.now()) * .5
            recs += R.run(itertools.chain([center], (sampler() for _ in range(100000))), "screen", mid)
            top = [r["cfg"] for r in rank(recs, keys, name)[:8]]
            if top:
                recs += R.run(((local or (lambda c: near(c, keys)))(top[int(rng.integers(len(top)))]) if rng.random() < .6 else sampler() for _ in range(100000)), "screen", until_screen)
            order = rank(recs, keys, name)
            left = lambda: (until_full - datetime.now()).total_seconds()
            cand = []
            for r in order[:3]:
                nb = R.run([(local or (lambda c: near(c, keys, .08)))(r["cfg"]) for _ in range(6)], "screen", until_full - timedelta(seconds=left() * .6), name + " neighbours")
                cand.append((np.mean([r["minor"]] + [x["minor"] for x in nb]), r))
            state.setdefault("neighbours", {})[name] = [dict(own=r["minor"], with_neighbours=float(m), id=r["id"]) for m, r in cand]
            cand = [r for _, r in sorted(cand, key=lambda z: z[0])]
            fulls = R.run([r["cfg"] for r in [dict(cfg=center)] + cand + [r for r in order if r not in cand][:max(5, len(recs) // 10)]], "full", until_full)
            nbm = {r["id"]: m for m, r in ((x["with_neighbours"], x) for x in state["neighbours"][name])}
            best = min(fulls, key=lambda f: f["minor"] + .5 * (nbm.get(tid(f["cfg"], "screen"), 0) or R.done.get(tid(f["cfg"], "screen"), f)["minor"])) if fulls else None
            c0 = R.done.get(tid(center, "full"))
            state.setdefault("stages", {})[name] = dict(screens=len({r["id"] for r in recs}), fulls=len(fulls), best=best and best["minor"], centre=c0 and c0["minor"], cfg=best and best["cfg"])
            save()
            if best and (c0 is None or best["minor"] < c0["minor"]):
                log(f"stage {name}: {len({r['id'] for r in recs})} screens, {len(fulls)} full; minor {c0 and round(c0['minor'], 5)} -> {best['minor']:.5f}", best["cfg"])
                return best["cfg"]
            log(f"stage {name}: {len(recs)} screens, {len(fulls)} full; nothing better than the centre")
        except Exception:
            note(f"stage {name} failed: " + traceback.format_exc()[-600:])
        return center

    log("start; hard stop", hard, "; free memory/disk GB", [round(x) for x in free_gb()])
    R.stage = "baseline"
    b = R.run([{}], "screen", hard) + R.run([{}, {"seed": 11}, {"seed": 23}, {"seed": 37}, {"seed": 51}], "full", hard)
    for r in b:
        log("baseline", r["mode"], r["cfg"], round(r["minor"], 5), round(r["all"], 5), "ECE", round(r["ece"], 4), r["secs"], "s")
    from prep import P_HL, T_HL
    c = {}
    c = stage("1 ratings", lambda: {**c, **{k: draw(k) for k in RATING}}, RATING, T(.13), T(.19), c)
    rate = {k: c[k] for k in RATING if k in c}
    c = stage("2 form", lambda: {**c, "hl_team": C(*T_HL), "hl_player": C(*P_HL)}, ["hl_team", "hl_player"], T(.225), T(.255), c, hl_near)
    c = stage("3 lightgbm", lambda: {**c, **{k: draw(k) for k in LGB}}, LGB, T(.38), T(.44), c)
    keep = lambda *k: {x: c[x] for x in RATING + ["hl_team", "hl_player"] if x in c}
    other = {}
    for i, (m, ks) in enumerate((("logit", ["C", "halflife", "minor_w", "start"]), ("et", ["et_leaf", "et_mf", "halflife", "minor_w", "start"]), ("nn", ["nn_h", "nn_a", "nn_it", "halflife", "minor_w", "start"]))):
        c0 = {**keep(), "model": m, **{"logit": {"C": .01}, "et": {"et_leaf": 60, "et_mf": .4}, "nn": {"nn_h": 16, "nn_a": 1., "nn_it": 10}}[m]}
        other[m] = stage(f"4 {m}", lambda: {**c0, **{k: draw(k) for k in ks}}, ks, T(.44 + .027 * i + .017), T(.44 + .027 * (i + 1)), c0)
    R.stage = "4 rating only"
    other["rating"] = {**keep(), "model": "rating"}
    R.run([other["rating"]], "full", hard)
    allk = RATING + LGB
    c = stage("5 joint refinement", lambda: near(hl_near(c), allk, .25, .4), allk + ["hl_team", "hl_player"], T(.585), T(.62), c, lambda x: near(hl_near(x), allk, .12, .4))

    # ---- drop feature groups one at a time (3 seeds), from the best single LightGBM
    try:
        R.stage = "6 drop groups"
        sd = [7, 11, 23]
        fs = R.run([{**c, "drop": g, "seed": s} for s in sd for g in ["", *E.GROUPS]], "full", T(.67))
        d = pd.DataFrame([dict(g=r["cfg"]["drop"], s=r["cfg"]["seed"], v=r["minor"]) for r in fs]).pivot_table(index="g", columns="s", values="v")
        df = (d - d.loc[""]).drop(index="")
        state["groups"] = {g: dict(change=float(x.mean()), seeds=int(x.notna().sum()), worse_without=bool(x.mean() > 0)) for g, x in df.iterrows()}
        hurt = [g for g, x in df.iterrows() if x.notna().sum() == len(sd) and (x < 0).all() and x.mean() < -.0001 and g != "rating"]
        state["hurt"] = hurt
        if hurt:
            cd = {**c, "drop": "+".join(hurt)}
            z = R.run([{**cd, "seed": s} for s in sd], "full", T(.70))
            if len(z) == len(sd) and np.mean([r["minor"] for r in z]) < d.loc[""].mean():
                c = cd
        log("feature groups that hurt:", hurt or "none")
    except Exception:
        note("feature-group step failed: " + traceback.format_exc()[-600:])
    state["single"] = c
    save()

    # ---- ensembles
    finalists = {"A single LightGBM": dict(kind="avg", members=[[c]])}
    try:
        R.stage = "7 ensembles"
        import ensemble as Z
        fam = {"lgb": c, **other}
        lgbs = sorted((r for r in R.done.values() if r["mode"] == "full" and {**E.BASE, **r["cfg"]}["model"] == "lgb" and not r["cfg"].get("drop")), key=lambda r: r["minor"])
        base_rate = [r for r in lgbs if not any(k in r["cfg"] for k in RATING) and r["cfg"].get("model") is None]
        fam["lgb baseline"] = {}
        lk = allk + ["hl_team", "hl_player"]
        _, X = table(lgbs, lk)
        X = (X - X.mean()) / (X.std() + 1e-9)
        chosen = []
        for i in range(min(len(lgbs), 60)):  # good but different: at least a typical distance apart
            if len(chosen) < 4 and all(np.linalg.norm(X.iloc[i] - X.iloc[j]) > 4.5 for j in chosen):
                chosen.append(i)
        for n, i in enumerate(chosen):
            fam[f"lgb alt{n + 1}"] = lgbs[i]["cfg"]
        seeds = [7, 11, 23, 37, 51]
        jobs = [(n, {**f, "seed": s}) for s in seeds for n, f in fam.items() if s == 7 or f.get("model", "lgb") not in ("logit", "rating")]
        jobs = [(n, ({k: v for k, v in f.items() if k != "seed"} if f["seed"] == 7 else f)) for n, f in jobs]
        done = R.run([f for _, f in jobs], "full", T(.80))
        ids = {r["id"] for r in done}
        members = {n: [f for m, f in jobs if m == n and tid(f, "full") in ids] for n in fam}
        members = {n: f for n, f in members.items() if f}
        res = Z.search(members, PRED, tid, log)
        state["ensembles"] = res["table"]
        finalists.update(res["finalists"])
        # more members around the best ones while the reserved hour lasts, then choose again
        extra = (near(hl_near(dict(fam[n])), allk, .2, .5) for n in itertools.cycle(["lgb", *[x for x in fam if x.startswith("lgb alt")]]) if n in fam)
        more = R.run(extra, "full", T(.85))
        good = sorted(more, key=lambda r: r["minor"])[:6]
        for i, r in enumerate(good):
            members[f"lgb near{i + 1}"] = [r["cfg"]]
        res = Z.search(members, PRED, tid, log)
        state["ensembles"] = res["table"]
        finalists.update(res["finalists"])
    except Exception:
        note("ensemble step failed: " + traceback.format_exc()[-900:])
    save()

    # ---- confirmation window, once
    try:
        FF = OUT / "finalists.json"
        if FF.exists():
            finalists = json.loads(FF.read_text(encoding="utf-8"))
            note("finalists were already frozen by an earlier start of this job; the same ones are used")
        else:
            FF.write_text(json.dumps(finalists, indent=1), encoding="utf-8")
        log("finalists frozen:", {k: len(v["members"]) for k, v in finalists.items()})
        R.stage = "8 confirmation"
        need = {tid(m, "confirm"): m for f in finalists.values() for g in f["members"] for m in g}
        for s in (7, 11, 23, 37, 51):  # the baseline with 5 seeds, to see how much is only seed averaging
            x = {} if s == 7 else {"seed": s}
            need[tid(x, "confirm")] = x
        log("confirmation runs:", len(need))
        R.run(sorted(need.values(), key=lambda m: len(m) > 0), "confirm", T(.955))
    except Exception:
        note("confirmation step failed: " + traceback.format_exc()[-900:])
    save()
    import report
    report.write(R, state, finalists, hard, final=False)
    # ---- time left: new random settings on 2022-2023 only
    if datetime.now() < T(.955):
        log("time left: repeating the search with new random settings on 2022-2023")
        R.stage = "9 extra random search"
        ex = R.run(({**{k: draw(k) for k in RATING + LGB}, "hl_team": C(*T_HL), "hl_player": C(*P_HL)} for _ in range(100000)), "screen", T(.965))
        rank(ex, allk + ["hl_team", "hl_player"], "9 extra random search")
    report.write(R, state, finalists, hard, final=True)
    save()
    log("DONE. trials", len(R.done), "failed", R.failed)
    if R.pool:
        R.pool.shutdown(wait=False, cancel_futures=True)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    os._exit(0)


if __name__ == "__main__":
    main()
