"""B2: how good is the model at the start of a season?   python scripts/improve/b2_measure.py <box> <window> [pred tag]"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

box, w = sys.argv[1:3] if __name__ == "__main__" else (sys.argv[2], None)  # imported by `b2_arms.py report <box>`
b = H.setup(box)
import engine as E  # noqa: E402
import stats  # noqa: E402
from lolbot.evaluate import ece  # noqa: E402


def weeks(d):
    """Days since the first match of the league after a break of 21 days or more."""
    s = d.sort_values("t")
    g = s.groupby("league")["t"]
    st = s["t"].where(g.diff().isna() | (g.diff() > pd.Timedelta(days=21))).groupby(s["league"]).ffill()
    return ((s["t"] - st).dt.total_seconds() / 86400).reindex(d.index)


def new_share(J, rec, d):
    """Mean share of the assumed starters who weren't in the team's lineup 5 games ago or earlier... = with under 10 games for the team."""
    import asof as A
    th, g = A.team_history(), A.tables()["g"]
    k = {s: g[f"{s}_key"].to_numpy() for s in ("blue", "red")}
    out = np.zeros((len(J), 2))
    for j, row in enumerate(J["row"]):
        for s_i, s in enumerate(("blue", "red")):
            n = rec["n"][j][s_i]
            L = [x for q in n[-60:] for x in th[k[s][row]]["lineup"][q] if isinstance(x, str)]
            c = pd.Series(L).value_counts() if L else {}
            out[j, s_i] = np.mean([c.get(p, 0) < 10 for p in rec["lineup"][j][s_i]])
    return out


if __name__ == "__main__":
    d = pd.read_parquet(b / f"pred_{(sys.argv[3:] or ['now'])[0]}.parquet")
    J, rec = pickle.loads((b / "jobs.pkl").read_bytes())
    d["wk"], d["new"] = weeks(d), new_share(J, rec, d).mean(1)
    x = H.within(d, w)
    x = x[x["loss"].notna()]
    def row(nm, m):
        z = x[m]
        if len(z) < 50:
            return
        e, lo, hi = stats.boot((z["loss"] - np.log(2)).to_numpy(), z["day"])
        sl = E.slope(E.lg_(z["p"].to_numpy()), z["y"].to_numpy(float))
        print(f"{nm:34s} n {len(z):6d}  log loss {z['loss'].mean():.4f}  better than 50/50 by {-e:.4f} [{-hi:.4f}, {-lo:.4f}]  slope {sl:.2f}  ECE {ece(z['y'], z['p']):.3f}  mean |p-.5| {abs(z['p'] - .5).mean():.3f}", flush=True)
    for nm, k in (("minor", x["minor"]), ("major", ~x["minor"])):
        for a, e, t in ((0, 7, "week 1"), (7, 14, "week 2"), (14, 21, "week 3"), (21, 28, "week 4"), (28, 999, "later")):
            row(f"{nm}, {t}", k & (x["wk"] >= a) & (x["wk"] < e))
        for a, e, t in ((-1, .15, "under 15% new"), (.15, .45, "15-45% new"), (.45, .75, "45-75% new"), (.75, 2, "over 75% new")):
            row(f"{nm}, first 4 weeks, {t}", k & (x["wk"] < 28) & (x["new"] > a) & (x["new"] <= e))
