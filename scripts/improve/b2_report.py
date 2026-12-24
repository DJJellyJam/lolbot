"""B2 report: choose on 2022-23 (minor matches, first 4 weeks of a league's season), then one look at 2024-25."""
import pickle

import numpy as np
import pandas as pd

import harness as H
from b2_arms import ARMS
from b2_measure import new_share, weeks


def damp(d, new, c, k):
    """Uncertainty: the series logit times 1 - c x share of new starters (both teams' mean), and times 1 - k in the first week."""
    import engine as E
    x = E.lg_(np.clip(d["p"].to_numpy(), 1e-6, 1 - 1e-6)) * (1 - c * new) * np.where(d["wk"] < 7, 1 - k, 1.)
    p = 1 / (1 + np.exp(-x))
    y = d["y"].to_numpy(float)
    return d.assign(p=p, loss=-(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main(box, window="2022-23", arm=None, c=None, k=None):
    b = H.setup(box)
    J, rec = pickle.loads((b / "jobs.pkl").read_bytes())
    P = {n: pd.read_parquet(b / f"pred_b2_{n}.parquet") for n in ([arm, "same"] if arm else ARMS)}
    base = P["same"]
    wk, new = weeks(base), new_share(J, rec, base).mean(1)
    x = H.within(base.assign(wk=wk), window)
    x = x[x["loss"].notna()]
    early, minor = x["wk"] < 28, x["minor"]
    G = {"minor, first 4 weeks": set(x.loc[early & minor, "gameid"]), "minor, week 1": set(x.loc[(x["wk"] < 7) & minor, "gameid"]), "minor, later": set(x.loc[~early & minor, "gameid"]), "major, first 4 weeks": set(x.loc[early & ~minor, "gameid"])}
    if arm:
        y = damp(P[arm].assign(wk=wk), new, float(c), float(k))
        for n, g in G.items():
            H.show(f"{window} {n}: {arm}, c {c}, k {k}", H.compare(x, y, g))
        return
    now = pd.read_parquet(b / "pred_now.parquet") if (b / "pred_now.parquet").exists() else None
    if now is not None:
        print("'same' against the engine: largest difference", np.nanmax(np.abs(now["pg"] - base["pg"])))
    for n in list(ARMS)[1:]:
        for m, g in G.items():
            H.show(f"{n}: {m}", H.compare(x, P[n], g))
    print("uncertainty only:")
    for c in (0, .1, .2, .3, .5):
        for k in (0, .1, .2, .3):
            if c or k:
                H.show(f"c {c}, k {k}: minor, first 4 weeks", H.compare(x, damp(base.assign(wk=wk), new, c, k), G["minor, first 4 weeks"]))
