"""Part R: model B as it would have predicted each series 24 h before, 2021-07 to 2025, retrained monthly. Tables from build.py.

  python scripts/improve/harness.py <box> [tag]      e.g. base, fill      -> data/search/<box>/pred_<tag>.parquet

Tests change the assumed lineups (`rec`) or the rating step and call `predict` themselves. No 2026 data is read anywhere.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


START, END = "2021-07-01", "2026-01-01"


def setup(box):
    global START, END
    b = ROOT / "data" / "search" / box
    proc, prep = b / "proc", b / "prep"
    if box in ("b26", "b26j"):  # map chances of 2026, only as an input of the player-stats test (part C); never scored
        START, END, proc, prep = "2026-01-01", "2027-01-01", *((b.parent / "proc26", b.parent / "prep26") if box == "b26" else (proc, prep))
        b.mkdir(exist_ok=True)
    os.environ.update(LOLBOT_SEARCH_PROC=str(proc), LOLBOT_SEARCH_PREP=str(prep), LOLBOT_SEARCH_END=END)
    for p in (ROOT / "src", ROOT / "scripts" / "search"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import asof as A
    A.OUT = b  # its cache of team names
    return b


import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HOUR = 3600 * 10**9


def configs():
    f = json.loads((ROOT / "data/search/finalists.json").read_text(encoding="utf-8"))["B average"]["members"]
    return {"lgb": f[0][0], "logit": f[1][0]}


def jobs():
    """Every series from 2021-07: its first game's row and the newest update at least 24 h 15 min before the start."""
    import asof as A
    import engine as E
    s, st, u = E.data()["s"], A.tables()["start"], A.updates(str(pd.Timestamp(START) - pd.Timedelta(days=30))[:10], END)
    r = s.loc[(s["t"] >= E.ts(START)) & (s["t"] < E.ts(END)), "row"].to_numpy()
    return A.prepare(pd.DataFrame(dict(row=r, U=u[np.searchsorted(u, st[r] - 24 * HOUR - HOUR // 4, side="right") - 1])), HOUR)


def member(box, which, J, rec, mod=None):
    """P(blue side of game 1 wins a game) per job for one member. mod(X, keep, J, rec) may change the prediction inputs."""
    setup(box)
    import asof as A
    import engine as E
    import run as R
    R.low_priority()
    c = {**E.BASE, **configs()[which]}
    X, _, keep, _ = E.frames(c, "roster", END)
    Xt, k2 = A.frame(c, J, rec)
    assert keep == k2
    if mod:
        Xt = mod(Xt, keep, J, rec)
    D = E.data()
    n = len(X)
    y, dt, end = D["g"]["blue_win"].to_numpy(float)[:n], D["g"]["date"].iloc[:n], A.tables()["end"][:n]
    out = np.full(len(J), np.nan)
    ms = pd.date_range(START, END, freq="MS", tz="UTC").as_unit("ns")
    for a, b in zip(ms[:-1], ms[1:]):
        te = ((J["T"] >= a.value) & (J["T"] < b.value)).to_numpy()
        out[te] = A.fit(c, X, y, dt, D["minor"][:n], end <= a.value - 72 * HOUR, Xt[te], keep)
    return out


def series(J, pg):
    """Calibrated series probabilities (slope per best-of from earlier months only) with everything the comparisons need."""
    import engine as E
    s = E.data()["s"].set_index("row")
    d = s.loc[J["row"].to_numpy(), ["series_id", "start", "league", "best_of", "minor", "day", "flip", "a_win", "team_a", "team_b"]].reset_index()
    d["gameid"] = E.data()["g"]["gameid"].to_numpy()[d["row"]]
    d["y"] = np.where(d["flip"], 1 - d["a_win"], d["a_win"])  # the blue side of game 1 wins the series
    x = E.lg_(E.series_prob(pg, d["best_of"].to_numpy()))
    d["t"], p = pd.to_datetime(J["T"].to_numpy(), utc=True), np.full(len(d), np.nan)
    y, bo = d["y"].to_numpy(float), d["best_of"].to_numpy()
    for a in pd.date_range("2021-10-01", END, freq="MS", tz="UTC"):
        past, now = (d["t"] < a).to_numpy(), ((d["t"] >= a) & (d["t"] < a + pd.offsets.MonthBegin(1))).to_numpy()
        for n in (1, 3, 5):
            f = past & (bo == n)
            f = f if f.sum() >= 200 else past
            m = now & (bo == n)
            p[m] = 1 / (1 + np.exp(-E.slope(x[f], y[f]) * x[m]))
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return d.assign(pg=pg, p=p, loss=-(y * np.log(q) + (1 - y) * np.log(1 - q)))


def mix(a, b):
    import engine as E
    return 1 / (1 + np.exp(-(E.lg_(a) + E.lg_(b)) / 2))


def predict(box, J, rec, mod=None):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as ex:
        a, b = (ex.submit(member, box, w, J, rec, mod) for w in ("lgb", "logit"))
        return series(J, mix(a.result(), b.result()))


def compare(a, b, mask=None, level=.9):
    """b minus a on the same matches (joined by game): n, log losses, difference with its interval over match days, calibration errors."""
    import stats
    from lolbot.evaluate import ece
    m = a.merge(b[["gameid", "p", "loss"]], on="gameid", suffixes=("", "_b"))
    m = m[m["loss"].notna() & m["loss_b"].notna()]
    if mask is not None:
        m = m[m["gameid"].isin(mask)]
    if m.empty:
        return dict(n=0)
    d, lo, hi = stats.boot((m["loss_b"] - m["loss"]).to_numpy(), m["day"], level)
    return dict(n=len(m), old=m["loss"].mean(), new=m["loss_b"].mean(), diff=d, lo=lo, hi=hi, ece_old=float(ece(m["y"], m["p"])), ece_new=float(ece(m["y"], m["p_b"])))


def show(name, r):
    if not r["n"]:
        return print(f"{name:42s} none")
    print(f"{name:42s} n {r['n']:6d}  {r['old']:.4f} -> {r['new']:.4f}  {r['diff']:+.5f} [{r['lo']:+.5f}, {r['hi']:+.5f}]  ECE {r['ece_old']:.4f} -> {r['ece_new']:.4f}", flush=True)


WINDOW = {"2022-23": ("2022-01-01", "2024-01-01"), "2024-25": ("2024-01-01", "2026-01-01"), "2026": ("2026-01-01", "2027-01-01")}  # 2026: player stats only (part C)


def within(d, w):
    a, b = WINDOW[w]
    return d[(d["t"] >= pd.Timestamp(a, tz="UTC")) & (d["t"] < pd.Timestamp(b, tz="UTC"))]


if __name__ == "__main__":
    box, tag = sys.argv[1], (sys.argv[2:] or ["now"])[0]
    out = setup(box)
    import time
    t0 = time.time()
    J, rec = jobs()
    import pickle
    (out / "jobs.pkl").write_bytes(pickle.dumps((J, rec)))
    print("jobs", len(J), round(time.time() - t0), "s", flush=True)
    if box in ("b26", "b26j"):
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(2) as ex:
            p = mix(*[f.result() for f in [ex.submit(member, box, w, J, rec) for w in ("lgb", "logit")]])
        J.assign(pg=p).to_parquet(out / "pg.parquet", index=False)
        print("saved", len(J), "missing", int(np.isnan(p).sum()), flush=True)
        sys.exit()
    d = predict(box, J, rec)
    d.to_parquet(out / f"pred_{tag}.parquet", index=False)
    print(box, tag, "saved", len(d), "missing", int(d["pg"].isna().sum()), round(time.time() - t0), "s", flush=True)
