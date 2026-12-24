"""Part N: adoption gates for "B average". Rules: docs/research_log.md, "Part N". Needs the frozen copy that includes 2026:

  LOLBOT_SEARCH_PROC=data/search/proc26 LOLBOT_SEARCH_PREP=data/search/prep26 LOLBOT_SEARCH_END=2027-01-01
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E  # noqa: E402

OUT = E.ROOT / "data" / "search" / "gates"
FIN = json.loads((E.ROOT / "data" / "search" / "finalists.json").read_text(encoding="utf-8"))["B average"]
CFG = {"cur": {}, "lgb": FIN["members"][0][0], "logit": FIN["members"][1][0]}
sig = lambda x: 1 / (1 + np.exp(-x))
mix = lambda a, b: sig((E.lg_(a) + E.lg_(b)) / 2)  # B = equal average on the logit scale


def fmt(c):
    return f"{c['diff']:+.4f} [{c['ci90'][0]:+.4f}, {c['ci90'][1]:+.4f}]"


def fresh(which):
    """Walk-forward 2023 to 2026 with everything up to the start: gate 2, and the calibration of every other gate."""
    np.save(OUT / f"fresh_{which}.npy", E.raw(CFG[which], "fresh", 1, alt="roster"))


def fresh_probs():
    r = {k: np.load(OUT / f"fresh_{k}.npy") for k in CFG}
    return r["cur"], mix(r["lgb"], r["logit"])


def gate2():
    from report import compare
    s, (c, b) = E.data()["s"], fresh_probs()
    old = E.ROOT / "data" / "search" / "pred"
    from run import tid
    z = np.load(old / f"{tid({}, 'confirm')}.npy")
    n = min(len(z), int((s["start"] < E.ts("2026-01-01")).sum()))
    d = np.abs(z[:n] - c[:n])
    print(f"same code as the search? 2024-25 raw predictions differ by {np.nanmedian(d):.5f} (median), {np.nanmax(d):.4f} (max), n {int((~np.isnan(d)).sum())}")
    pc, pb = E.calibrate(c, "fresh"), E.calibrate(b, "fresh")
    sc, sb, cm = E.score(pc), E.score(pb), compare(pb, pc)
    print("current", sc, "\nB      ", sb)
    for k in ("minor", "all", "major"):
        print(f"  {k:6s} B minus current {fmt(cm[k])}")
    t = (cm["minor"]["ci90"][1] < 0, sb["ece_minor"] <= sc["ece_minor"], sb["ece"] <= sc["ece"])
    print("GATE 2:", "PASS" if all(t) else "FAIL", dict(zip(("minor interval below 0", "ECE minor not higher", "ECE all not higher"), t)))
    json.dump(dict(cur=sc, b=sb, cmp=cm, passed=all(t)), open(OUT / "gate2.json", "w"))


MIN15, H = 15 * 60 * 10**9, 3600 * 10**9


def jobs_gates():
    """2024 to 2026, every series, newest update usable 6, 24 and 48 h before."""
    import asof as A
    s, st, u = E.data()["s"], A.tables()["start"], A.updates()
    s = s[(s["start"] >= E.ts("2024-01-01"))]
    out = []
    for h in (6, 24, 48):
        r = s["row"].to_numpy()
        out.append(pd.DataFrame(dict(sid=s["series_id"].to_numpy(), row=r, h=h, U=u[np.searchsorted(u, st[r] - h * H - MIN15, side="right") - 1])))
    return pd.concat(out, ignore_index=True), H


def jobs_h35():
    """July-October 2026, every 00:30 / 12:30 UTC update, series of the next 60 h; a game is known 5 minutes after it ends (part L)."""
    import asof as A
    s, st = E.data()["s"], A.tables()["start"]
    r = s["row"].to_numpy()
    out = []
    for U in A.ns(pd.date_range("2026-06-29T00:30", "2026-10-31T23:59", freq="12h", tz="UTC")):
        m = (st[r] > U) & (st[r] <= U + 60 * H)
        out.append(pd.DataFrame(dict(sid=s["series_id"].to_numpy()[m], row=r[m], h=0, U=U)))
    return pd.concat(out, ignore_index=True), H // 12


def inputs(kind, which):
    """Model inputs of every job for one model, plus its training inputs."""
    import asof as A
    J, post = {"gates": jobs_gates, "h35": jobs_h35}[kind]()
    J, rec = A.prepare(J, post)
    X, keep = A.frame(CFG[which], J, rec)
    np.save(OUT / f"x_{kind}_{which}.npy", X)
    J.to_parquet(OUT / f"jobs_{kind}.parquet") if which == "cur" else None
    if kind == "gates":
        Xt, Xa, keep, _ = E.frames({**E.BASE, **CFG[which]}, "roster")
        np.save(OUT / f"train_{which}.npy", Xt)
        (OUT / f"keep_{which}.json").write_text(json.dumps(keep))
    print(kind, which, X.shape, "rows with a missing rating:", int(np.isnan(X[:, keep.index("diff_rating")]).sum()))


def one_fit(kind, which, key, only=False):
    """gates: key = month, trained on games that ended 3 days before it. h35: key = update time, trained on games known then."""
    import asof as A
    J = pd.read_parquet(OUT / f"jobs_{kind}.parquet", columns=["U", "T", "post"])
    m = (J["U"] == key).to_numpy() if kind == "h35" else (J["T"].to_numpy() >= key) & (J["T"].to_numpy() < (pd.Timestamp(key, tz="UTC") + pd.offsets.MonthBegin(1)).as_unit("ns").value)
    if only:  # just the rows the reference fix of gate 4 touched
        m = m & np.load(OUT / f"n0_{kind}.npy")
    if not m.any():
        return None
    t = A.tables()
    cut = t["end"] <= (key - int(J["post"].iloc[0]) if kind == "h35" else key - 72 * H)
    X, Xt = np.load(OUT / f"train_{which}.npy", mmap_mode="r"), np.load(OUT / f"x_{kind}_{which}.npy", mmap_mode="r")[m]
    keep = json.loads((OUT / f"keep_{which}.json").read_text())
    p = A.fit(CFG[which], np.asarray(X), t["g"]["blue_win"].to_numpy(float), t["g"]["date"], t["D"]["minor"], cut, np.array(Xt), keep)
    return which, np.flatnonzero(m), p


def predict(kind, only=""):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from run import low_priority
    J = pd.read_parquet(OUT / f"jobs_{kind}.parquet")
    keys = sorted(J["U"].unique()) if kind == "h35" else [x.value for x in pd.date_range("2024-01-01", "2026-12-01", freq="MS", tz="UTC").as_unit("ns")]
    P = {k: np.full(len(J), np.nan) for k in CFG}
    v1 = pd.read_parquet(OUT / "v1" / f"asof_{kind}.parquet") if only else None
    with ProcessPoolExecutor(8, initializer=low_priority) as ex:
        fs = [ex.submit(one_fit, kind, w, int(k), bool(only)) for w in ("lgb", "cur", "logit") for k in keys]
        for f in as_completed(fs):
            if f.result():
                w, i, p = f.result()
                P[w][i] = p
    J["p_cur"], J["p_b"] = P["cur"], mix(P["lgb"], P["logit"])  # P(blue side of game 1 wins a game)
    flip = E.data()["s"].set_index("series_id")["flip"]
    f = J["sid"].map(flip[~flip.index.duplicated()]).to_numpy(bool)
    for c in ("p_cur", "p_b"):
        J[c] = np.where(f, 1 - J[c], J[c])  # now P(team_a wins a game)
    if only:
        n0 = np.load(OUT / f"n0_{kind}.npy")
        assert (v1["sid"] == J["sid"]).all() and (v1["U"] == J["U"]).all()
        for c in ("p_cur", "p_b"):
            print(c, "changed by", np.abs(J[c][n0] - v1[c][n0]).describe()[["mean", "max"]].round(4).to_dict())
            J[c] = np.where(n0, J[c], v1[c])
    J.to_parquet(OUT / f"asof_{kind}.parquet")
    print(kind, "predictions", len(J), "missing", int(J[["p_cur", "p_b"]].isna().any(axis=1).sum()))


def slopes(pg, now, win=None):
    """Slope per best-of from predictions of series that started before `now` (or inside `win`)."""
    s = E.data()["s"]
    x = E.lg_(E.series_prob(pg, s["best_of"].to_numpy()))
    y, bo = s["a_win"].to_numpy(float), s["best_of"].to_numpy()
    ok = ~np.isnan(pg) & (s["t"] < now).to_numpy() & ((s["t"] >= win).to_numpy() if win is not None else True)
    out = {}
    for n in (1, 3, 5):
        f = ok & (bo == n)
        f = f if f.sum() >= 200 else ok
        out[n] = E.slope(x[f], y[f])
    return out


def series_level(kind="gates"):
    """As-of series probabilities, calibrated on earlier fresh predictions. One full-length array per lag and model, in the order of E.data()['s']."""
    s = E.data()["s"]
    J = pd.read_parquet(OUT / f"asof_{kind}.parquet")
    f = dict(zip(("p_cur", "p_b"), fresh_probs()))
    bo, res = s["best_of"].to_numpy(), {}
    for h, d in J.groupby("h"):
        d = d.drop_duplicates("sid").set_index("sid")
        for k in ("p_cur", "p_b"):
            pg = d[k].reindex(s["series_id"]).to_numpy(float)
            x, out, own = E.lg_(E.series_prob(pg, bo)), np.full(len(s), np.nan), np.full(len(s), np.nan)
            for a in pd.date_range("2024-01-01", "2026-12-01", freq="MS", tz="UTC"):
                m = ((s["t"] >= a) & (s["t"] < a + pd.offsets.MonthBegin(1))).to_numpy()
                b = slopes(f[k], a)
                b2 = slopes(pg, a) if (~np.isnan(pg) & (s["t"] < a).to_numpy()).sum() >= 200 else b
                for n in (1, 3, 5):
                    q = m & (bo == n)
                    out[q], own[q] = sig(b[n] * x[q]), sig(b2[n] * x[q])
            res[h, k], res[h, k, "own"] = out, own
    return res


def busy(h):
    """Did a team play another game between the update and the start?"""
    import asof as A
    J = pd.read_parquet(OUT / "jobs_gates.parquet")
    J = J[J["h"] == h].drop_duplicates("sid")
    g, th = A.tables()["g"], A.team_history()
    b = {}
    for sid, row, U, T in zip(J["sid"], J["row"], J["U"], J["T"]):
        n = 0
        for k in (g["blue_key"].iat[row], g["red_key"].iat[row]):
            z = th[k]
            i = np.searchsorted(z["start"], T)
            n += int((z["end"][:i] > U - H).sum())
        b[sid] = n > 0
    return E.data()["s"]["series_id"].map(b).fillna(False).to_numpy(bool)


def gate1():
    from report import compare
    s = E.data()["s"]
    w = (s["t"] >= E.ts("2024-01-01")) & (s["t"] < E.ts("2026-01-01"))
    R, out = series_level(), {}
    cut = lambda p, m: np.where(m, p, np.nan)
    for h in (6, 24, 48):
        c, b = cut(R[h, "p_cur"], w), cut(R[h, "p_b"], w)
        cm, sc, sb = compare(b, c), E.score(c), E.score(b)
        q = ~busy(h)
        c2, b2 = cut(c, q), cut(b, q)
        own = compare(cut(R[h, "p_b", "own"], w), cut(R[h, "p_cur", "own"], w))
        out[h] = dict(cmp=cm, cur=sc, b=sb, idle=compare(b2, c2), idle_n=E.score(c2)["n_minor"], own=own)
        print(f"{h:2d} h: minor n {sc['n_minor']}, current {sc['minor']:.4f}, B {sb['minor']:.4f}, difference {fmt(cm['minor'])} | all {sc['all']:.4f} -> {sb['all']:.4f} {fmt(cm['all'])} | "
              f"ECE minor {sc['ece_minor']:.4f} -> {sb['ece_minor']:.4f} | no game in between (n {out[h]['idle_n']}): {fmt(out[h]['idle']['minor'])} | own slopes: {fmt(own['minor'])}")
    ok = all(out[h]["cmp"]["minor"]["ci90"][1] < 0 for h in (24, 48))
    print("GATE 1:", "PASS" if ok else "FAIL")
    json.dump(dict(rows=out, passed=ok), open(OUT / "gate1.json", "w"))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"fresh": fresh, "gate2": gate2, "inputs": inputs, "predict": predict, "gate1": gate1}[sys.argv[1]](*sys.argv[2:])
