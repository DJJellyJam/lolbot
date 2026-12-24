"""Part C: maps 1-3 on 2024-25, described only (user, 2026-12-24). Nothing is tuned.   python scripts/improve/props_maps3.py"""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402
from props_run import STAT, TOP, baselines, nb_pmf  # noqa: E402
from props_test import HALF, models  # noqa: E402


def chunk(m, q, seed):
    from lolbot import player_props as P
    x = P.simulate(m, q, 2000, maps=3, seed=seed)
    return {(k, r): P.distribution(P.total(x[s], 3, r), TOP).reshape(len(q["p"]), 2, 5, -1).astype(np.float32) for k, s in zip(STAT, P.STATS) for r in P.UNPLAYED}


def main():
    b = H.setup("base")
    import run as R
    import stats
    from scipy.optimize import minimize
    from lolbot import player_props as P
    R.low_priority()
    z = pickle.load(open(b / "props.pkl", "rb"))
    t = z["J"]["T"].to_numpy()
    lo, hi = (pd.Timestamp(x, tz="UTC").value for x in H.WINDOW["2024-25"])
    q = P.features(P.History(z["d"][z["d"]["t"] < hi], z["nm"], P.Setup(**json.loads((b / "props_setup.json").read_text()))), z["m"])
    mm = models(z, q, t)
    bo, n = z["m"]["best_of"].to_numpy(), (z["win"][:, :3] >= 0).sum(1)
    done = np.maximum((z["win"] == 1).sum(1), (z["win"] == 0).sum(1)) >= bo // 2 + 1
    i = np.flatnonzero((t >= lo) & np.isin(bo, (3, 5)) & done)
    pm = {}
    with ProcessPoolExecutor(5) as ex:
        fs = []
        for a, e in zip(HALF[:-1], HALF[1:]):
            j = i[(t[i] >= a) & (t[i] < e)]
            fs += [(j[c:c + 50], ex.submit(chunk, mm[a], {k: v[j[c:c + 50]] for k, v in q.items()}, c + 11)) for c in range(0, len(j), 50)]
        for h, f in fs:
            for k, v in f.result().items():
                pm.setdefault(k, np.zeros((len(t), 2, 5, TOP + 1), np.float32))[h] = v
    y = {k: np.where(z["y"][k][:, :3] >= 0, z["y"][k][:, :3], 0).sum(1) for k in STAT}
    for nm, sel, rule in (("best of 5 (three maps are always played, both rules the same)", (bo == 5) & done, "void"), ("best of 3 that went to three maps (void rule)", (bo == 3) & done & (n == 3), "void"), ("best of 3, count the maps played", (bo == 3) & done, "played")):
        base, _, good = baselines(z, t, False, y, sel)
        w = (t >= lo)[:, None, None] & good
        day = np.broadcast_to(z["J"]["day"].to_numpy()[:, None, None], w.shape)[w]
        role = np.broadcast_to(np.arange(5), w.shape)[w]
        f = 3 if rule == "void" else (n[(t < lo) & sel]).mean()
        print(f"\n== maps 1-3, 2024-25, {nm}: {int((sel & (t >= lo)).sum())} matches, {w.sum()} player lines; stand-in line = {f:.2f} x the last-10 median")
        for c, k in enumerate(STAT):
            v, med = np.clip(y[k][w], 0, TOP).astype(int), z["med"][..., c][w] * f
            line = np.maximum(np.floor(med) + .5, .5) if rule == "played" else np.where(z["s10"][..., c][w] * 3 >= med, np.floor(med) + .5, np.maximum(np.ceil(med) - .5, .5))
            up, o = (v > line).astype(float), {}
            pmf = {"model": pm[k, rule][w].astype(float) + 1e-4 * nb_pmf(*(x[w] for x in base[k, "last10"])), **{b_: nb_pmf(*(x[w] for x in base[k, b_])) for b_ in ("last10", "adjusted")}}
            cl, L = {}, {}
            for b_, x in pmf.items():
                x = x / x.sum(-1, keepdims=True)
                cl[b_] = -np.log(np.maximum(x[np.arange(len(v)), v], 1e-9))
                o[b_] = np.clip(P.over(x, line)[0], 1e-4, 1 - 1e-4)
                L[b_] = -(up * np.log(o[b_]) + (1 - up) * np.log(1 - o[b_]))
            x = np.log(o["model"] / (1 - o["model"]))
            sl = minimize(lambda g: np.mean(np.logaddexp(0, g[0] + g[1] * x) - up * (g[0] + g[1] * x)), [0, 1.]).x[1]
            g = lambda S, b_: "{:+.4f} [{:+.4f}, {:+.4f}]".format(*stats.boot(S["model"] - S[b_], day))
            print(f"{P.STATS[c]:8s} over/under {L['model'].mean():.4f} (last10 {L['last10'].mean():.4f}, adjusted {L['adjusted'].mean():.4f}) vs adjusted {g(L, 'adjusted')} | count vs adjusted {g(cl, 'adjusted')} | over chance/real {o['model'].mean():.3f}/{up.mean():.3f} slope {sl:.2f}")


if __name__ == "__main__":
    main()
