"""Run after: . logs/gates/env.sh
Week replay, step 3: what the backtest saw every 10 minutes for the matches of the week: price, model chance, weights, edge. It uses the backtest's own
code and data (market_gates.py h35 minor b) and must give the same bets again. No result, return or closing price is written.

    python scripts/replay/trace.py               -> data/replay/trace.parquet
"""
import contextlib, io, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/search"), str(ROOT / "scripts/research")]
import market_gates as M
A, Z = pd.Timestamp("2026-08-01", tz="UTC"), pd.Timestamp("2026-08-12", tz="UTC")
got = {}
# The backtest was made on the tables of December 23 (before double-listed teams were joined): read those.
OLD, rd = ROOT / "data/search/proc26", pd.read_parquet
def old(f, *a, **k):
    f = Path(f)
    return rd(OLD / f.name if "processed" in f.parts and (OLD / f.name).exists() else f, *a, **k)
pd.read_parquet = old


def capture(ns):
    H, MIN, sig, lg = 3600 * 10**9, 60 * 10**9, ns["sig"], ns["_logit"]
    rows, out = ns["rows"], []
    rows = rows[(rows.start >= A) & (rows.start < Z) & rows.venue.isin(["kalshi", "polyus"])]
    for (sid, v), x in rows.groupby(["series_id", "venue"]):
        r0 = x.iloc[0]; T = r0.start.as_unit("ns").value
        t = np.arange(-(-(T - 48 * H) // (10 * MIN)) * 10 * MIN, T - 30 * MIN + 1, 10 * MIN)
        d0, e0 = ns["PREV"][sid]
        ok = t > e0.as_unit("ns").value if pd.notna(e0) else np.ones(len(t), bool)
        have = sid in ns["AS"]
        ta, pa = ns["AS"].get(sid, (np.array([0]), np.array([np.nan])))
        i = np.searchsorted(ta, t, side="right") - 1; pa = np.where(i >= 0, pa[np.maximum(i, 0)], np.nan)
        c = ns["coef"][v][r0.month]
        fee = ns["kalshi_fee"] if v == "kalshi" else (lambda q: ns["taker_fee"](q, .11))
        for y in x.itertuples(index=False):
            if y.market not in ns["BK"]:
                continue
            q, qe = ns["BK"][y.market].at(t), ns["BK"][y.market].at(t + 2 * MIN)
            pm = np.where(bool(y.x_is_a), pa, 1 - pa); k = v == "kalshi"
            mid = (q[:, 0] + q[:, 1]) / 2 if k else (q[:, 0] + 1 - q[:, 1]) / 2
            p = sig(c[0] * np.asarray(lg(mid)) + c[1] * np.asarray(lg(pm)))
            for side, pp, m, md, a, ae in [("yes", p, pm, mid, q[:, 1] if k else q[:, 0], qe[:, 1] if k else qe[:, 0])] + ([] if k else [("no", 1 - p, 1 - pm, 1 - mid, q[:, 1], qe[:, 1])]):
                out.append(pd.DataFrame(dict(sid=sid, venue=v, league=r0.league, T=r0.start, market=y.market, side=side, t=pd.to_datetime(t, utc=True), played_before=~ok, has_pred=have, p_model=m, mid=md, ask=a,
                                             cost=a + fee(np.nan_to_num(a, nan=.5)), p=pp, ask_2m=ae, w_market=c[0], w_model=c[1])))
    d = pd.concat(out, ignore_index=True); d["edge"] = d["p"] - d["cost"]
    d.to_parquet(ROOT / "data/replay/trace.parquet", index=False); got["d"] = d


src = (ROOT / "scripts/search/market_gates.py").read_text(encoding="utf-8")
a, z = src.index("def h35("), src.index("def h35report")
body = src[a:z].split('    bets = ns["simulate"]')[0] + "    capture(ns)\n"
M.__dict__["capture"] = capture; exec(compile(body, "h35", "exec"), M.__dict__)
with contextlib.redirect_stdout(io.StringIO()):
    M.h35("minor", "b")
d = got["d"]
b = pd.read_parquet(ROOT / "data/search/gates/h35_minor_b.parquet", columns=["series_id", "venue", "T", "market", "side", "p", "sig_ask", "t"])
b = b[(b["T"] >= A) & (b["T"] < Z)]
s = d[~d["played_before"] & (d["edge"] >= .06) & d["cost"].between(.02, .98)].sort_values("t", kind="stable").drop_duplicates(["sid", "venue"])
m = b.merge(s, left_on=["series_id", "venue"], right_on=["sid", "venue"], how="outer", suffixes=("", "_x"), indicator=True)
print(len(d), "rows", d.sid.nunique(), "matches; bets", len(b), "again", int((m._merge == "both").sum()), "same time", int((m.t == m.t_x).sum()), "only once", m._merge.ne("both").sum())
