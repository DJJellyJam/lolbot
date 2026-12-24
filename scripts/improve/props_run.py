"""Part C: scores of one window. Called by props_test.py run."""
import json
import pickle

import numpy as np
import pandas as pd

import harness as H
from props_test import HALF, models, nb_ll

STAT = ("k", "d", "a")
TOP = 60


def baselines(z, t, two, y2=None, use=None):
    """Per stat: {name: (mean, spread)} from regressions fitted on everything before each half-year. two: maps 1-2 instead of map 1."""
    from scipy.optimize import minimize
    n = len(t)
    side = np.stack([z["m"]["p"], 1 - z["m"]["p"]], 1)[:, :, None].repeat(5, 2)
    lp = np.log(np.clip(side, .02, .98) / (1 - np.clip(side, .02, .98)))
    y2 = y2 or {k: z["y"][k][:, :2].sum(1) if two else z["y"][k][:, 0] for k in STAT}
    good = z["started"] & (z["c10"] >= 3) & (use[:, None, None] if use is not None else (z["win"][:, 1] >= 0)[:, None, None] if two else True)
    out = {}
    for c, k in enumerate(STAT):
        s, o = np.log(z["s10"][..., c] + .3), np.log(np.nan_to_num(z["o10"][..., c], nan=np.nanmean(z["o10"][..., c])) + .3)
        for nm, X in (("last10", [np.ones_like(s), s]), ("adjusted", [np.ones_like(s), s, o, lp])):
            X = np.stack(X, -1)
            mu, sp = np.full((n, 2, 5), np.nan), np.full((n, 2, 5), np.nan)
            for a, e in zip(HALF[:-1], HALF[1:]):
                te = (t >= a) & (t < e)
                if not te.any():
                    continue
                tr = t < a - 3 * 86400 * 10**9
                for r in range(5):
                    i = tr[:, None] & good[:, :, r]
                    x, y = X[:, :, r][i], y2[k][:, :, r][i]

                    def f(b):
                        m, q = np.exp(np.clip(x @ b[:-1], -5, 6)), np.exp(b[-1])
                        g = (y - m) * q / (q + m)
                        from scipy.special import digamma
                        dq = digamma(y + q) - digamma(q) + np.log(q / (q + m)) + 1 - (y + q) / (q + m)
                        return -nb_ll(y, m, q).mean(), -np.r_[(x * g[:, None]).mean(0), (dq * q).mean()]
                    b = minimize(f, np.r_[0, 1, np.zeros(X.shape[-1] - 2), 2.], jac=True, method="L-BFGS-B", bounds=[(-5, 5)] * X.shape[-1] + [(-1, 6)]).x
                    mu[te, :, r], sp[te, :, r] = np.exp(X[te][:, :, r] @ b[:-1]), np.exp(b[-1])
            out[k, nm] = mu, sp
    return out, y2, good


def nb_pmf(mu, r):
    i = np.arange(TOP + 1)
    p = np.exp(nb_ll(i, mu[..., None], r[..., None]))
    return p / p.sum(-1, keepdims=True)


def chunk(m, q, draws, maps, seed):
    from lolbot import player_props as P
    x = P.simulate(m, q, draws, maps=maps, seed=seed, series=maps == 2)
    return {k: P.distribution(P.total(x[s], maps, "void"), TOP).reshape(len(q["p"]), 2, 5, -1).astype(np.float32) for k, s in zip(STAT, P.STATS)}


def run(box, window, draws=2000):
    from concurrent.futures import ProcessPoolExecutor
    from lolbot import player_props as P
    b = H.setup(box)
    z = pickle.load(open(b / "props.pkl", "rb"))
    s = P.Setup(**json.loads((b / "props_setup.json").read_text())) if (b / "props_setup.json").exists() else P.Setup()
    t = z["J"]["T"].to_numpy()
    lo, hi = (pd.Timestamp(x, tz="UTC").value for x in H.WINDOW[window])
    use = np.flatnonzero(t < hi)
    z = {**z, "m": z["m"].iloc[use].reset_index(drop=True), "J": z["J"].iloc[use].reset_index(drop=True), "y": {k: v[use] for k, v in z["y"].items()}, **{k: z[k][use] for k in ("win", "started", "s10", "med", "c10", "o10")}}
    t = t[use]
    q = P.features(P.History(z["d"][z["d"]["t"] < hi], z["nm"], s), z["m"])
    mm = models(z, q, t)
    print({k: (np.round(v.beta, 2).tolist(), v.pace.round(3).tolist(), v.own.round(3).tolist(), round(v.conc_k, 1), round(v.even_d, 3), v.conc_a.round(1).tolist(), {a: np.round(b, 2).tolist() for a, b in v.shape.items()}) for k, v in list(mm.items())[-1:]})
    te = np.flatnonzero(t >= lo)
    res = {}
    for maps in (1, 2):
        base, y2, good = baselines(z, t, maps == 2)
        i = te if maps == 1 else te[(z["win"][te, 1] >= 0) & (z["m"]["best_of"].to_numpy()[te] >= 2)]
        pm = {k: np.empty((len(i), 2, 5, TOP + 1), np.float32) for k in STAT}
        with ProcessPoolExecutor(5) as ex:
            fs = []
            for a, e in zip(HALF[:-1], HALF[1:]):
                j = np.flatnonzero((t[i] >= a) & (t[i] < e))
                for c in range(0, len(j), 50):
                    h = j[c:c + 50]
                    fs.append((h, ex.submit(chunk, mm[a], {k: v[i[h]] for k, v in q.items()}, draws, maps, c + 7)))
            for h, f in fs:
                for k, v in f.result().items():
                    pm[k][h] = v
        res[maps] = dict(i=i, model=pm, base={k: tuple(x[i] for x in v) for k, v in base.items()}, y={k: v[i] for k, v in y2.items()}, good=good[i], med=z["med"][i] * maps, avg=z["s10"][i] * maps, p=z["m"]["p"].to_numpy()[i],
                         minor=z["J"]["minor"].to_numpy(bool)[i], day=z["J"]["day"].to_numpy()[i], league=z["m"]["league"].to_numpy()[i])
        print("maps", maps, "matches", len(i), flush=True)
    pickle.dump(res, open(b / f"props_{window}.pkl", "wb"))
    report(box, window, res)


def report(box, window, res=None):
    import stats
    from scipy.optimize import minimize
    from lolbot import player_props as P
    res = res or pickle.load(open(H.setup(box) / f"props_{window}.pkl", "rb"))
    NAME = dict(zip(STAT, P.STATS))
    for maps, r in res.items():
        g = r["good"]
        day = np.broadcast_to(np.asarray(r["day"])[:, None, None], g.shape)[g]
        role = np.broadcast_to(np.arange(5), g.shape)[g]
        fav = np.stack([r["p"] >= .5, r["p"] < .5], 1)[:, :, None].repeat(5, 2)[g]
        minor = np.broadcast_to(r["minor"][:, None, None], g.shape)[g]
        print(f"\n== {window}, " + ("map 1" if maps == 1 else "maps 1-2") + f": {len(g)} matches, {g.sum()} player lines")
        for c, k in enumerate(STAT):
            y = np.clip(r["y"][k][g], 0, TOP).astype(int)
            pmf = {"model": (r["model"][k][g].astype(float) * 1 + 1e-4 * nb_pmf(*(x[g] for x in r["base"][k, "last10"])))}
            for nm in ("last10", "adjusted"):
                pmf[nm] = nb_pmf(*(x[g] for x in r["base"][k, nm]))
            avg, med = r["avg"][..., c][g], r["med"][..., c][g]
            line = np.where(np.abs(med % 1 - .5) < .01, med, np.where(avg >= med, np.floor(med) + .5, np.maximum(np.floor(med) - .5, .5)))
            up = (y > line).astype(float)
            ls, ou = {}, {}
            for nm, v in pmf.items():
                v = v / v.sum(-1, keepdims=True)
                ls[nm] = -np.log(np.maximum(v[np.arange(len(y)), y], 1e-9))
                o = np.clip(P.over(v, line)[0], 1e-4, 1 - 1e-4)
                ou[nm] = (o, -(up * np.log(o) + (1 - up) * np.log(1 - o)))
            for what, L in (("count", ls), ("over/under", {n: v[1] for n, v in ou.items()})):
                print(f"{NAME[k]:8s}{what:11s} " + "  ".join(f"{n} {v.mean():.4f}" for n, v in L.items()), end="")
                for n in ("last10", "adjusted"):
                    d, lo, hi = stats.boot(L["model"] - L[n], day)
                    print(f" | vs {n} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]", end="")
                print()
            o = ou["model"][0]
            x = np.log(o / (1 - o))
            cal = lambda m: minimize(lambda b: np.mean(np.logaddexp(0, b[0] + b[1] * x[m]) - up[m] * (b[0] + b[1] * x[m])), [0, 1.]).x
            f = lambda m: f"{o[m].mean():.3f}/{up[m].mean():.3f} slope {cal(m)[1]:.2f}"
            print(f"         over chance/real: all {f(up >= 0)} | " + " | ".join(f"{P.POS[i]} {f(role == i)}" for i in range(5)))
            print(f"         major {f(~minor)} | minor {f(minor)} | favourite {f(fav)} | underdog {f(~fav)}")
            b = pd.cut(o, [0, .3, .4, .45, .5, .55, .6, .7, 1])
            print("         by chance: " + "  ".join(f"{a}: {x['o'].mean():.2f}->{x['u'].mean():.2f} ({len(x)})" for a, x in pd.DataFrame(dict(o=o, u=up)).groupby(b, observed=True)))
            q = np.maximum(o, 1 - o)
            hit = np.where(o >= .5, up, 1 - up)
            print("         model's side, at least 55 / 58 / 60%: " + "  ".join(f"{hit[q >= v].mean():.1%} of {(q >= v).sum()}" for v in (.55, .58, .6)))
