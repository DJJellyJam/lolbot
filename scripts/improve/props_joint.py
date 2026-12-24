"""Part C: do team-mates, opponents and maps move together as in reality?   python scripts/improve/props_joint.py <box> <window> [matches]
Entries are built from stand-in lines (median of the last ten): the simulated chance that all picks hit, the product of the single chances, and what happened."""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402
from props_test import HALF, models  # noqa: E402

T, J, M, B, S = range(5)
# (stat, role, own team (0) or opponent (1), over?)
ENTRY = {"bot + sup, kills/assists over": [("k", B, 0, 1), ("a", S, 0, 1)], "mid + bot kills over": [("k", M, 0, 1), ("k", B, 0, 1)], "jng + sup assists over": [("a", J, 0, 1), ("a", S, 0, 1)],
         "bot kills over, opposing bot deaths over": [("k", B, 0, 1), ("d", B, 1, 1)], "bot kills over, opposing bot kills under": [("k", B, 0, 1), ("k", B, 1, 0)], "bot kills over, own deaths under": [("k", B, 0, 1), ("d", B, 0, 0)],
         "both mids kills over": [("k", M, 0, 1), ("k", M, 1, 1)], "3 picks: mid, bot kills + sup assists over": [("k", M, 0, 1), ("k", B, 0, 1), ("a", S, 0, 1)],
         "3 picks: winner story (bot, mid over, enemy bot under)": [("k", B, 0, 1), ("k", M, 0, 1), ("k", B, 1, 0)], "5 picks: whole team over": [("k", T, 0, 1), ("a", J, 0, 1), ("k", M, 0, 1), ("k", B, 0, 1), ("a", S, 0, 1)]}


def chunk(m, q, line, maps, seed):
    from lolbot import player_props as P
    n = len(q["p"])
    x = P.simulate(m, q, 3000, maps=maps, seed=seed, series=maps > 1)
    tot = {k: P.total(x[s], maps, "void").reshape(n, -1, 2, 5) for k, s in zip("kda", P.STATS)}
    ok = tot["k"][:, :, 0, 0] >= 0
    out = {}
    for nm, e in ENTRY.items():
        for s in (0, 1):
            h = [((tot[k][:, :, (s + o) % 2, r] > line[k][:, None, (s + o) % 2, r]) == bool(up)) for k, r, o, up in e]
            f = lambda v: (v & ok).sum(1) / np.maximum(ok.sum(1), 1)
            out[nm, s] = f(np.logical_and.reduce(h)), np.prod([f(v) for v in h], 0)
    z = {k: (tot[k] - np.where(ok[:, :, None, None], tot[k], 0).sum(1, keepdims=True) / np.maximum(ok.sum(1), 1)[:, None, None, None]) for k in "kda"}
    c = np.concatenate([z[k].reshape(n, -1, 10) for k in "kda"], 2)
    c = np.where(ok[:, :, None], c, 0)
    return out, np.einsum("mdi,mdj->ij", c, c) / ok.sum(), n, {k: np.where(ok[:, :, None, None], tot[k], 0).sum(1) / np.maximum(ok.sum(1), 1)[:, None, None] for k in "kda"}


def main(box, window, size=3000):
    from lolbot import player_props as P
    b = H.setup(box)
    import stats
    import run as R
    R.low_priority()
    z = pickle.load(open(b / "props.pkl", "rb"))
    s = P.Setup(**json.loads((b / "props_setup.json").read_text()))
    t = z["J"]["T"].to_numpy()
    lo, hi = (pd.Timestamp(x, tz="UTC").value for x in H.WINDOW[window])
    u = np.flatnonzero(t < hi)
    z = {**z, "m": z["m"].iloc[u].reset_index(drop=True), "y": {k: v[u] for k, v in z["y"].items()}, **{k: z[k][u] for k in ("win", "started", "med", "s10", "c10")}}
    day, t = z["J"]["day"].to_numpy()[u], t[u]
    q = P.features(P.History(z["d"][z["d"]["t"] < hi], z["nm"], s), z["m"])
    mm = models(z, q, t)
    good = z["started"].all((1, 2)) & (z["c10"] >= 3).all((1, 2)) & (t >= lo)
    # what one player keeps from map 1 to map 2, over what the model expects
    for maps in (1, 2):
        i = np.flatnonzero(good & ((z["win"][:, 1] >= 0) & (z["m"]["best_of"] >= 2).to_numpy() if maps == 2 else True))
        i = np.sort(np.random.default_rng(1).choice(i, min(size, len(i)), replace=False))
        med, avg = z["med"][i] * maps, z["s10"][i] * maps
        line = np.where(abs(med % 1 - .5) < .01, med, np.where(avg >= med, np.floor(med) + .5, np.maximum(np.floor(med) - .5, .5)))
        line = {k: line[..., c] for c, k in enumerate("kda")}
        y = {k: z["y"][k][i, :maps].sum(1) for k in "kda"}
        fs, parts = [], []
        with ProcessPoolExecutor(5) as ex:
            for a, e in zip(HALF[:-1], HALF[1:]):
                j = np.flatnonzero((t[i] >= a) & (t[i] < e))
                for c in range(0, len(j), 50):
                    h = j[c:c + 50]
                    fs.append((h, ex.submit(chunk, mm[a], {k: v[i[h]] for k, v in q.items()}, {k: v[h] for k, v in line.items()}, maps, c + 3)))
            parts = [(h, f.result()) for h, f in fs]
        print(f"\n== {window}, " + ("map 1" if maps == 1 else "maps 1-2") + f", {len(i)} matches: simulated chance / product of single chances / real")
        for nm, e in ENTRY.items():
            sim, pro, real, dd = [], [], [], []
            for h, r in parts:
                for sd in (0, 1):
                    sim.append(r[0][nm, sd][0]), pro.append(r[0][nm, sd][1]), dd.append(day[i[h]])
                    real.append(np.logical_and.reduce([(y[k][h, (sd + o) % 2, rr] > line[k][h, (sd + o) % 2, rr]) == bool(up) for k, rr, o, up in e]))
            sim, pro, real, dd = map(np.concatenate, (sim, pro, real, dd))
            _, l, u_ = stats.boot(real.astype(float), dd)
            ll = lambda p: -np.mean(np.where(real, np.log(np.clip(p, 1e-4, 1)), np.log(np.clip(1 - p, 1e-4, 1))))
            print(f"{nm:55s} {sim.mean():.3f} / {pro.mean():.3f} / {real.mean():.3f} [{l:.3f}, {u_:.3f}]   log loss {ll(sim):.4f} against {ll(pro):.4f} for the product")
        cs = sum(r[1] * r[2] for _, r in parts) / sum(r[2] for _, r in parts)
        res = np.concatenate([np.concatenate([(y[k][h] - r[3][k]).reshape(len(h), 10) for k in "kda"], 1) for h, r in parts])
        cr = res.T @ res / len(res)
        nz = lambda c: c / np.sqrt(np.outer(np.diag(c), np.diag(c)))
        cs, cr, A = nz(cs), nz(cr), {}
        at = lambda k, sd: "kda".index(k) * 10 + sd * 5 + np.arange(5)
        for nm, (k1, s1, k2, s2) in {"kills of team-mates": ("k", 0, "k", 0), "kills and team-mates' assists": ("k", 0, "a", 0), "assists of team-mates": ("a", 0, "a", 0), "deaths of team-mates": ("d", 0, "d", 0), "kills and own team's deaths": ("k", 0, "d", 0),
                                     "kills and opponents' deaths": ("k", 0, "d", 1), "kills and opponents' kills": ("k", 0, "k", 1)}.items():
            m = np.ones((5, 5), bool) if s1 != s2 else ~np.eye(5, dtype=bool)
            f = lambda c: (c[np.ix_(at(k1, 0), at(k2, s2))][m].mean() + c[np.ix_(at(k1, 1), at(k2, 1 - s2))][m].mean()) / 2
            A[nm] = f"{f(cs):+.2f} / {f(cr):+.2f}"
        print("correlations, simulated / real:", A)
        print("one player's own kills-deaths, kills-assists:", [f"{np.mean([c[r, 10 + r] for r in range(10)]):+.2f} {np.mean([c[r, 20 + r] for r in range(10)]):+.2f}" for c in (cs, cr)], "| spread real/sim:", {k: round(float(np.sqrt((res[:, 10 * c:10 * c + 10] ** 2).mean() / np.mean([np.trace(r[1][10 * c:10 * c + 10, 10 * c:10 * c + 10]) / 10 for _, r in parts]))), 3) for c, k in enumerate("kda")})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
