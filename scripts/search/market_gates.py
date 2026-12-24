"""Part N, gate 3 (blends against the market) and the H35 rule with B. Environment as for gates.py.

  python scripts/search/market_gates.py gate3
  python scripts/search/market_gates.py h35 minor|major cur|b     (simulate once, bets saved)
  python scripts/search/market_gates.py h35report
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "research")]
import engine as E  # noqa: E402
import gates as G  # noqa: E402

OUT, sig = G.OUT, G.sig


def model(p):
    s = E.data()["s"]
    return s[["series_id", "start", "league", "best_of", "team_a", "a_win"]].assign(p_series_a=p).dropna(subset=["p_series_a"]).drop_duplicates("series_id")


def gate3():
    from lolbot.backtest import _logit, build_rows
    from lolbot.evaluate import MAJOR_LEAGUES
    from partj_common import month_coefs
    import stats as H
    R, parts, cells = G.series_level(), [], []
    for h in (24, 6):
        r = {}
        for k in ("p_cur", "p_b"):
            with contextlib.redirect_stdout(io.StringIO()):
                x = build_rows(model(R[h, k]), "2026-01-01", h, 6, 0.11)
            r[k] = x[x["venue"].isin(["kalshi", "polyus"])].assign(month=lambda d: d["start"].dt.strftime("%Y-%m"))
        for v in ("kalshi", "polyus"):
            a, b = (r[k][r[k]["venue"] == v].sort_values("x_is_a", ascending=False).drop_duplicates("series_id").sort_values("series_id").reset_index(drop=True) for k in r)
            assert (a["market"] == b["market"]).all() and np.allclose(a["p_mkt"], b["p_mkt"])
            full = {}
            for n, d in (("cur", a), ("b", b)):
                c = month_coefs(d)
                w = np.array([c.get(m, (np.nan, np.nan)) for m in d["month"]], float)
                a[f"p_{n}"] = sig(w[:, 0] * _logit(d["p_mkt"]) + w[:, 1] * _logit(d["p_model"]))
                full[n] = H.weights(d)
            z = a[~a["league"].isin(MAJOR_LEAGUES) & a["p_cur"].notna() & a["p_b"].notna()].assign(cell=f"{v} {h} h", h=h)
            parts.append(z)
            cells.append((f"{v} {h} h", full))
    z = pd.concat(parts, ignore_index=True)
    ll = lambda p: -(z["won"] * np.log(np.clip(p, 1e-6, 1)) + (1 - z["won"]) * np.log(np.clip(1 - p, 1e-6, 1)))
    z["l_mkt"], z["l_cur"], z["l_b"] = ll(z["p_mkt"]), ll(z["p_cur"]), ll(z["p_b"])
    out = {}
    for c, d in [*z.groupby("cell"), ("pooled", z)]:
        x, lo, hi = H.boot((d["l_b"] - d["l_cur"]).to_numpy(), d["start"].dt.strftime("%Y-%m-%d"))
        out[c] = dict(n=len(d), series=int(d["series_id"].nunique()), market=d["l_mkt"].mean(), cur=d["l_cur"].mean(), b=d["l_b"].mean(), diff=x, lo=lo, hi=hi)
        print(f"{c:12s} n {len(d):5d}  market {d['l_mkt'].mean():.4f}  market+current {d['l_cur'].mean():.4f}  market+B {d['l_b'].mean():.4f}  B minus current {x:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    w = {}
    for c, f in cells:
        w[c] = f
        print(f"{c:12s} weight on price / model, whole 2026, all leagues:", " | ".join(f"{n}: {v['mkt'][0]:.2f} / {v['model'][0]:.2f} ± {1.645 * v['model'][1]:.2f} (n {v['n']})" for n, v in f.items()))
    ok = out["pooled"]["b"] <= out["pooled"]["cur"]
    print("GATE 3:", "PASS" if ok else "FAIL")
    json.dump(dict(cells=out, weights=w, passed=bool(ok)), open(OUT / "gate3.json", "w"))


def h35(scope, which):
    import lolbot.backtest as BT
    import partj_common as PC
    f = dict(zip(("cur", "b"), G.fresh_probs()))[which]
    sl = G.slopes(f, E.ts("2026-01-01"), E.ts("2024-01-01"))
    s = E.data()["s"]
    bo = s["best_of"].to_numpy()
    cal = lambda pg: sig(np.array([sl[n] for n in bo]) * E.lg_(E.series_prob(pg, bo)))
    if which == "b":  # like live_preds(): honest walk-forward, from July on made with day-old data
        d = pd.read_parquet(OUT / "asof_gates.parquet")
        d = d[d["h"] == 24].drop_duplicates("sid").set_index("sid")["p_b"].reindex(s["series_id"]).to_numpy(float)
        late = (s["start"] >= PC.W0).to_numpy()
        PC.live_preds = lambda: model(np.where(late, cal(d), cal(f)))
    J = pd.read_parquet(OUT / "asof_h35.parquet")
    si = s.drop_duplicates("series_id").set_index("series_id")["best_of"]
    n = J["sid"].map(si).to_numpy()
    J["p_series_a"] = sig(np.array([sl[x] for x in n]) * E.lg_(E.series_prob(J["p_" + which].to_numpy(), n)))
    J["asof"] = pd.to_datetime(J["U"], utc=True)
    src = (E.ROOT / "scripts/research/entry_fresh.py").read_text(encoding="utf-8").split("\nbase = simulate()")[0]
    sys.argv = ["x"] + (["--major"] if scope == "major" else [])
    ns = {"__file__": str(E.ROOT / "scripts/research/entry_fresh.py"), "__name__": "h35"}
    exec(compile(src, "entry_fresh", "exec"), ns)
    J = J.sort_values("asof")
    ns["AS"].update({k: (PC.ns(d["asof"]), d["p_series_a"].to_numpy()) for k, d in J.groupby("sid")})
    bets = ns["simulate"](prev="end", preds="asof", theta=0.11)
    bets.to_parquet(OUT / f"h35_{scope}_{which}.parquet", index=False)
    print(scope, which, {v: len(bets[bets.venue == v]) for v in ("kalshi", "polyus")}, "weights", {v: {m: np.round(w, 3).tolist() for m, w in c.items()} for v, c in ns["coef"].items()}["kalshi"]["2026-10"])


def h35report():
    from lolbot.backtest import _roi, _roi_ci
    def line(n, x):
        if len(x) < 1:
            return print(f"  {n:44s}    0 bets")
        lo, hi = _roi_ci(x)
        print(f"  {n:44s} {len(x):4d} bets  ROI {_roi(x):+6.1%} [{lo:+.1%}, {hi:+.1%}]  units {(x.won - x.cost).sum():+6.2f}  CLV {100 * (x.close_mid - x.cost).mean():+.1f}c")
    old = pd.read_parquet(E.ROOT / "data/processed/entry_fresh_corrected.parquet")
    for sc in ("minor", "major"):
        c, b = (pd.read_parquet(OUT / f"h35_{sc}_{k}.parquet") for k in ("cur", "b"))
        for v in ("kalshi", "polyus"):
            x, y = c[c.venue == v], b[b.venue == v]
            print(f"\n{sc}, {v}")
            if sc == "minor":
                line("current, published (part L)", old[old.venue == v])
            line("current, this code", x)
            line("B", y)
            j = x.merge(y, on="series_id", suffixes=("", "_b"))
            same = j[(j.market == j.market_b) & (j.side == j.side_b)]
            other = j[~j.series_id.isin(same.series_id)]
            print(f"  both models bet {len(j)} series: same contract {len(same)}, other contract {len(other)}")
            bs = y[y.series_id.isin(same.series_id)]
            line("series both bet, same contract: current entry", x[x.series_id.isin(same.series_id)])
            line("series both bet, same contract: B entry", bs)
            line("only the current model bets", x[~x.series_id.isin(j.series_id)])
            line("only B bets", y[~y.series_id.isin(j.series_id)])


if __name__ == "__main__":
    {"gate3": gate3, "h35": h35, "h35report": h35report}[sys.argv[1]](*sys.argv[2:])
