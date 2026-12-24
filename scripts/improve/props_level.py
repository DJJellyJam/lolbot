"""Part C: the running level correction, set up on 2022-23 only (later years aren't read).   python scripts/improve/props_level.py"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402
from props_test import HALF, models, nb_ll  # noqa: E402

b = H.setup("base")
import run as R  # noqa: E402
import stats  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from lolbot import player_props as P  # noqa: E402

R.low_priority()
z = pickle.load(open(b / "props.pkl", "rb"))
s = P.Setup(**json.loads((b / "props_setup.json").read_text()))
t = z["J"]["T"].to_numpy()
u = np.flatnonzero(t < HALF[4])
d = z["d"][z["d"]["t"] < HALF[4]]
z = {**z, "m": z["m"].iloc[u].reset_index(drop=True), "y": {k: v[u] for k, v in z["y"].items()}, "win": z["win"][u], "started": z["started"][u], "J": z["J"].iloc[u].reset_index(drop=True)}
t = t[u]
h = P.History(d, z["nm"], s)
q = P.features(h, z["m"])
mm = models(z, q, t, shape=False)
hist, w = {}, t >= HALF[0]
for i, a in enumerate(HALF[:4]):  # what the model in force expected of the games of its half-year; the half-year before 2022 warms up with the first
    e, v = P.level_history(mm[a], h, d[d["t"] < HALF[i + 1]], a if i else pd.Timestamp("2021-07-01", tz="UTC").value)
    hist[a] = e, v
e, v = np.concatenate([x[0] for x in hist.values()]), np.concatenate([x[1] for x in hist.values()])
o = np.argsort(e, kind="stable")
E_ = e[o], v[o]
yr = pd.to_datetime(E_[0], utc=True)
print("happened / expected by half-year (kills, assists):", {f"{y}H{k}": (round(g[0] / g[1], 3), round(g[2] / g[3], 3)) for (y, k), g in pd.DataFrame(E_[1]).groupby([yr.year, (yr.month > 6) + 1]).sum().iterrows()})


def score(level):
    f = P.level_at(E_, z["m"]["u"].to_numpy(), level) if level else np.ones((len(t), 2))
    qq, mu = P.with_level(q, f), {k: np.full((len(t), 2, 5), np.nan) for k in P.STATS}
    for a, c in zip(HALF[:4], HALF[1:5]):
        j = (t >= a) & (t < c)
        for k, x in P.means(mm[a], {k: x[j] for k, x in qq.items()}).items():
            if k in mu:
                mu[k][j] = x
    L = np.full((w.sum(), 3), 0.)
    for c, (k, st) in enumerate(zip("kda", P.STATS)):
        ok, y, m = z["started"][w], z["y"][k][w, 0], mu[st][w]
        for r in range(5):
            i = ok[:, :, r]
            f_ = lambda lr: -nb_ll(y[:, :, r][i], m[:, :, r][i], np.exp(lr))
            x = np.zeros(i.shape)
            x[i] = f_(minimize_scalar(lambda lr: f_(lr).mean(), bounds=(0, 7), method="bounded").x)
            L[:, c] += x.sum(1)
    return L, z["started"][w].sum(), f[w]


L0, n, _ = score(None)
day = z["J"]["day"].to_numpy()[w]
best = None
for hl in (150, 400, 1000, 2500):
    for m in (1000, 4000, 16000):
        L, _, f = score(P.Level(hl, m))
        d_ = (L - L0).sum(1) / z["started"][w].sum((1, 2)).mean()
        a, lo, hi = stats.boot(d_, day)
        print(f"half-life {hl:5d} games, weight {m:6d}: score per player line {a:+.5f} [{lo:+.5f}, {hi:+.5f}]  by stat {np.round((L - L0).sum(0) / n, 5)}  factor kills {f[:, 0].min():.3f}-{f[:, 0].max():.3f}, assists {f[:, 1].min():.3f}-{f[:, 1].max():.3f}", flush=True)
        if best is None or a < best[0]:
            best = a, hl, m
print("best", best)
