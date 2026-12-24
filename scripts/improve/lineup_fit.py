"""B1: chances per candidate, the lineup arms, and the comparison.

  python scripts/improve/lineup_fit.py chances <box>            -> <box>/chances.parquet, hit rates 2022-23
  python scripts/improve/lineup_fit.py predict <box>            -> <box>/pred_b1_<arm>.parquet  (now, best, mean, control, known)
  python scripts/improve/lineup_fit.py report <box> [2024-25]   log loss (2022-23 only unless asked)
"""
import glob
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

G = ["job", "side", "role"]
SET = {"small": dict(num_leaves=7, min_data_in_leaf=200, learning_rate=.05, n=150), "mid": dict(num_leaves=15, min_data_in_leaf=100, learning_rate=.05, n=200), "large": dict(num_leaves=31, min_data_in_leaf=60, learning_rate=.05, n=300)}


def load(box):
    b = H.setup(box)
    J, rec = pickle.loads((b / "jobs.pkl").read_bytes())
    return b, J, rec


def chances(box):
    import lightgbm as lgb
    from lineup_model import FEATS
    b, J, rec = load(box)
    import run as R  # importable only after setup
    R.low_priority()
    d = pd.concat([pd.read_parquet(f) for f in glob.glob(str(b / "cand_*.parquet"))], ignore_index=True)
    assert d.groupby(G).ngroups <= len(J) * 10 and not d.duplicated(G + ["player"]).any()
    d["t"] = J["T"].to_numpy()[d["job"]]
    f = [x for x in FEATS if x in d]
    cuts = [pd.Timestamp(x, tz="UTC").value for x in ("2022-01-01", "2022-07-01", "2023-01-01", "2023-07-01", "2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01")]
    share = lambda p: p / p.groupby([d[g] for g in G]).transform("sum")
    best = None
    for name, s in SET.items():
        p = np.full(len(d), np.nan)
        for a, z in zip(cuts[:-1], cuts[1:]):
            tr, te = (d["t"] < a - 3 * 86400 * 10**9).to_numpy(), ((d["t"] >= a) & (d["t"] < z)).to_numpy()
            m = lgb.train({"objective": "binary", "verbose": -1, "num_threads": 2, "seed": 1, "deterministic": True, **{k: v for k, v in s.items() if k != "n"}}, lgb.Dataset(d.loc[tr, f], d.loc[tr, "y"]), s["n"])
            p[te] = m.predict(d.loc[te, f])
        w = ((d["t"] >= cuts[0]) & (d["t"] < cuts[4])).to_numpy()
        ll = float(-np.mean(d.loc[w, "y"] * np.log(np.clip(p[w], 1e-6, 1)) + (1 - d.loc[w, "y"]) * np.log(np.clip(1 - p[w], 1e-6, 1))))
        print(name, "candidate log loss 2022-23", round(ll, 5), flush=True)
        if best is None or ll < best[0]:
            best = ll, name, p
    d["p"] = best[2]
    d["q"] = share(d["p"])
    print("used:", best[1], "| weights:", dict(sorted(zip(f, m.feature_importance("gain").round()), key=lambda x: -x[1])[:10]))
    d[["job", "side", "role", "player", "y", "is_now", "p", "q"]].to_parquet(b / "chances.parquet", index=False)
    hits(b, J, rec, d, "2022-23")


def lineups(J, rec, d):
    """The best guess per job, side and role (today's guess where there is no candidate or no chance yet)."""
    new = [[list(x) for x in z] for z in rec["lineup"]]
    x = d.dropna(subset=["q"]).sort_values(["q", "is_now"], ascending=False, kind="stable").drop_duplicates(G)
    for j, s, r, p in zip(x["job"], x["side"], x["role"], x["player"]):
        new[j][s][int(r)] = p
    return new


def truth(J):
    import asof as A
    g = A.tables()["g"]
    a = [g[[f"{s}_{p}" for p in ("top", "jng", "mid", "bot", "sup")]].to_numpy(object)[J["row"]] for s in ("blue", "red")]
    return np.stack(a, 1)


def hits(b, J, rec, d, window):
    import asof as A
    import engine as E
    tr = truth(J)
    minor = E.data()["minor"][J["row"]]
    t = pd.to_datetime(J["T"], utc=True)
    a, z = (pd.Timestamp(x, tz="UTC") for x in H.WINDOW[window])
    w = ((t >= a) & (t < z)).to_numpy()
    o = d.drop_duplicates(["job"]).set_index("job")
    l = pd.DataFrame(dict(l=A.tables()["g"]["league"].to_numpy()[J["row"]], t=t))
    first = np.zeros(len(l), bool)
    for _, x in l.groupby("l"):
        s = x["t"].sort_values()
        st = s.where(s.diff().isna() | (s.diff() > pd.Timedelta(days=21))).ffill()
        first[s.index] = (s - st < pd.Timedelta(days=28)).to_numpy()
    for nm, lu in (("now", rec["lineup"]), ("new", lineups(J, rec, d))):
        ok = np.array(lu, object) == tr
        row = {k: f"{ok[w & m].all(2).mean():.1%} of teams, {ok[w & m].mean():.2%} of players" for k, m in (("minor", minor), ("major", ~minor), ("minor, first 4 weeks", minor & first), ("minor, later", minor & ~first))}
        print(window, nm, "all five right:", row, flush=True)


def arms(J, rec, d, seed=11):
    """Long job list: per job the lineups of each arm with their weights."""
    best, q = lineups(J, rec, d), d.dropna(subset=["q"])
    pick = {(j, s, r): p for j, s, r, p in zip(q["job"], q["side"], q["role"], [None] * len(q))}
    B = q.sort_values(["q", "is_now"], ascending=False, kind="stable")
    top = B.drop_duplicates(G)
    qb = {(j, s, int(r)): v for j, s, r, v in zip(top["job"], top["side"], top["role"], top["q"])}
    alt = B[B.duplicated(G) & (B["q"] >= .03)].copy()
    alt["odds"] = alt["q"] / np.array([qb[(j, s, int(r))] for j, s, r in zip(alt["job"], alt["side"], alt["role"])])
    alt["k"] = alt.groupby(G).cumcount()
    alt["year"] = pd.to_datetime(J["T"].to_numpy()[alt["job"]]).year
    rng = np.random.default_rng(seed)
    alt["odds_c"] = alt.groupby(["year", "side", "role", "k"])["odds"].transform(lambda s: rng.permutation(s.to_numpy()))
    del pick
    return best, alt


def predict(box):
    b, J, rec = load(box)
    d = pd.read_parquet(b / "chances.parquet")
    best, alt = arms(J, rec, d)
    n = len(J)
    src, lus = [np.arange(n)] * 3, [rec["lineup"], best, [[list(x) for x in z] for z in truth(J)]]
    sw = []
    for j, s, r, p in zip(alt["job"], alt["side"], alt["role"], alt["player"]):
        z = [list(best[j][0]), list(best[j][1])]
        z[s][int(r)] = p
        sw.append(z)
    src, lus = np.concatenate(src + [alt["job"].to_numpy()]), [z for x in lus + [sw] for z in x]
    R2 = {k: [v[i] for i in src] for k, v in rec.items()}
    R2["lineup"] = [[[p if isinstance(p, str) else None for p in x] for x in z] for z in lus]
    J2 = J.iloc[src].reset_index(drop=True)
    J2["id"] = [f"j{i}" for i in range(len(J2))]
    # overlap with the last lineup, as A.prepare counts it: known from the n-th last game
    import asof as A
    th, g = A.team_history(), A.tables()["g"]
    k = {s: g[f"{s}_key"].to_numpy() for s in ("blue", "red")}
    for i, (row, z) in enumerate(zip(J2["row"], R2["lineup"])):
        R2["ov"][i] = [float(len(set(filter(None, lu)) & {x for x in th[k[s][row]]["lineup"][a[-1]] if isinstance(x, str)})) if len(a) and any(lu) else 5. for s, lu, a in zip(("blue", "red"), z, R2["n"][i])]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as ex:
        x = [f.result() for f in [ex.submit(H.member, box, w, J2, R2) for w in ("lgb", "logit")]]
    p = H.mix(*x)
    out = {"now": p[:n], "best": p[n:2 * n], "known": p[2 * n:3 * n]}
    for nm, c in (("mean", "odds"), ("control", "odds_c")):
        w = np.bincount(alt["job"], alt[c], n)
        out[nm] = (out["best"] + np.bincount(alt["job"], alt[c] * p[3 * n:], n)) / (1 + w)
    for nm, v in out.items():
        H.series(J, v).to_parquet(b / f"pred_b1_{nm}.parquet", index=False)
    print("weight away from the best guess", round(float((w / (1 + w)).mean()), 3), "| rows", len(J2))


def report(box, windows):
    b, J, rec = load(box)
    P = {k: pd.read_parquet(b / f"pred_b1_{k}.parquet") for k in ("now", "best", "mean", "control", "known")}
    for w in windows:
        hits(b, J, rec, pd.read_parquet(b / "chances.parquet"), w)
        x = H.within(P["now"], w)
        for nm, m in (("minor", x["minor"]), ("major", ~x["minor"])):
            for k in ("best", "mean", "control", "known"):
                H.show(f"{w} {nm}: now -> {k}", H.compare(x, P[k], set(x.loc[m, "gameid"])))
            H.show(f"{w} {nm}: control -> mean", H.compare(H.within(P["control"], w), P["mean"], set(x.loc[m, "gameid"])))


if __name__ == "__main__":
    what, box = sys.argv[1:3]
    dict(chances=chances, predict=predict).get(what, lambda _: report(box, sys.argv[3:] or ["2022-23"]))(box)
