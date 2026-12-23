"""JOB 2: averages and stacking of saved full trials."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import engine as E

sig = lambda x: 1 / (1 + np.exp(-x))


def game_logit(cfgs, pred, tid, mode):
    """Mean logit over the seeds of one member; seeds without a saved run are left out."""
    v = [E.lg_(np.load(pred / f"{tid(c, mode)}.npy").astype(float)) for c in cfgs if (pred / f"{tid(c, mode)}.npy").exists()]
    if not v:
        raise RuntimeError("no finished run for a member")
    return np.mean(v, 0)


def combine(fin, pred, tid, mode):
    """Series probabilities of a finalist, calibrated on earlier data only."""
    win = "confirm" if mode == "confirm" else "search"
    L = [game_logit(g, pred, tid, mode) for g in fin["members"]]
    if fin["kind"] == "avg":
        return E.calibrate(sig(np.mean(L, 0)), win)
    s = E.data()["s"]
    bo, y, t = s["best_of"].to_numpy(), s["a_win"].to_numpy(float), s["t"]
    X = np.column_stack([E.lg_(E.series_prob(sig(x), bo)) for x in L])
    ok, out, J = ~np.isnan(X).any(1), np.full(len(s), np.nan), X.shape[1]
    _, a0, a1 = E.WINDOWS[win]
    w = np.full(J, 1 / J)
    ms = pd.date_range(E.ts(a0), E.ts(a1), freq="MS")
    for a, b in zip(ms[:-1], ms[1:]):
        past, now = ok & (t < a).to_numpy(), ok & ((t >= a) & (t < b)).to_numpy()
        Xp, yp = X[past], y[past]

        def f(w):
            z = Xp @ w
            return np.logaddexp(0, -np.where(yp == 1, z, -z)).sum() + 50 * ((w - 1 / J) ** 2).sum(), Xp.T @ (sig(z) - yp) + 100 * (w - 1 / J)
        w = minimize(f, w, jac=True, method="L-BFGS-B", bounds=[(0, None)] * J).x
        for n in (1, 3, 5):
            q = past & (bo == n)
            q = q if q.sum() >= 200 else past
            m = now & (bo == n)
            out[m] = sig(E.slope(X[q] @ w, y[q]) * (X[m] @ w))
    fin["last_weights"] = [round(float(x), 3) for x in w]
    return out


def search(members, pred, tid, log):
    """Equal-weight averages (greedy, distinct members) and stacking over the model types. -> table and finalists B, C"""
    L = {n: game_logit(g, pred, tid, "full") for n, g in members.items()}
    ev = lambda ns: E.score(E.calibrate(sig(np.mean([L[n] for n in ns], 0))))
    tab = [dict(name=f"{n} ({len(members[n])} runs averaged)", **ev([n])) for n in L]
    one = {n: r["minor"] for n, r in zip(L, tab)}
    pick = [min(one, key=one.get)]
    best = one[pick[0]]
    while len(pick) < 6:
        c = {n: ev(pick + [n])["minor"] for n in L if n not in pick}
        if not c or min(c.values()) > best - .00005:
            break
        pick.append(min(c, key=c.get))
        best = c[pick[-1]]
    if len(pick) == 1:  # B must be an average of different models
        c = {n: ev(pick + [n])["minor"] for n in L if n not in pick}
        pick.append(min(c, key=c.get))
    tab.append(dict(name="AVERAGE: " + " + ".join(pick), **ev(pick)))
    types = [n for n in ("lgb", "logit", "et", "nn", "lgb baseline") if n in L]
    tab.append(dict(name="AVERAGE of all types: " + " + ".join(types), **ev(types)))
    st = [n for n in ("lgb", "logit", "et", "nn", "rating", "lgb baseline") if n in L]
    st += [n for n in pick if n not in st]
    C = dict(kind="stack", members=[members[n] for n in st], names=st)
    tab.append(dict(name="STACK: " + " + ".join(st), **E.score(combine(C, pred, tid, "full"))))
    for r in tab:
        log(f"  {r['name']}: minor {r['minor']:.5f} all {r['all']:.5f} ECE {r['ece']:.4f}")
    return dict(table=tab, finalists={"B average": dict(kind="avg", members=[members[n] for n in pick], names=pick), "C stacking": C})
