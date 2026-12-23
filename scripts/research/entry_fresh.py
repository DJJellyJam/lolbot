"""Part L (review items A4, B5, C): the H35 rule re-scored with corrections. Research only, no orders.

Same mechanics as entry_check.py (checks from T-48 h to T-30 min, +2 min, +1c, first edge >= 6c, blend
weights from earlier months), on arrays so every variant takes seconds. Variants:
  prev=end    the previous series of either team must have ENDED (last game start + length + 5 min)
  preds=asof  predictions rebuilt at each real update time from finished games only (asof_preds.py)
  theta       Polymarket US taker fee coefficient
  every       minutes between checks
  ready       function of (previous end) -> when the data holds that match (freshness guard)

    python scripts/research/entry_fresh.py --asof <dir with part*.parquet> [--only A4 B5 C]
"""
import argparse, glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from partj_common import Book, MIN, W0, W1, live_preds, month_coefs, ns, sig
from lolbot.backtest import _logit, _roi, _roi_ci, build_rows, kalshi_fee
from lolbot.evaluate import MAJOR_LEAGUES
from lolbot.polyus import taker_fee

H = 3600 * 10**9
ap = argparse.ArgumentParser(); ap.add_argument("--asof"); ap.add_argument("--only", nargs="*", default=["A4", "B5", "C"])
ap.add_argument("--major", action="store_true"); a = ap.parse_args()
m = live_preds()
rows = build_rows(m, "2026-01-01", 6, 6, 0.0695)
rows = rows[rows.venue.isin(["kalshi", "polyus"])].assign(month=lambda d: d.start.dt.strftime("%Y-%m"))
coef = {v: month_coefs(g) for v, g in rows.groupby("venue")}
rows = rows[(rows.start >= W0) & (rows.start < W1) & (rows.league.isin(MAJOR_LEAGUES) == a.major)]
rows = rows[[mo in coef[v] for v, mo in zip(rows.venue, rows.month)]]
g = pd.read_parquet("data/processed/games.parquet", columns=["date", "series_id", "gamelength", "blue_key", "red_key"])
g["end"] = g.date + pd.to_timedelta(g.gamelength.fillna(2400), unit="s") + pd.Timedelta(minutes=5)
lg = pd.concat([g[["date", "end", "series_id", k]].rename(columns={k: "team"}) for k in ("blue_key", "red_key")])
LG = {k: d.sort_values("date") for k, d in lg[lg.date > W0 - pd.Timedelta(days=40)].groupby("team")}
TEAMS = pd.read_parquet("data/processed/series.parquet").set_index("series_id")[["team_a", "team_b"]]
PREV = {}
for sid, T in rows.drop_duplicates("series_id")[["series_id", "start"]].itertuples(index=False):
    c = [LG[k][(LG[k].date < T) & (LG[k].series_id != sid)].iloc[-1:] for k in TEAMS.loc[sid] if k in LG]
    c = pd.concat(c) if c else pd.DataFrame(columns=["date", "end"])
    PREV[sid] = (c.date.max(), c.end.max()) if len(c) else (pd.NaT, pd.NaT)
kc = pd.read_parquet("data/markets/kalshi_game_minute.parquet").rename(columns={"ticker": "market"})
up = pd.read_parquet("data/markets/polyus_prices.parquet")
kc, up = kc[kc.market.isin(set(rows.market))], up[up.market.isin(set(rows.market))]
kc.loc[~((kc.ask - kc.bid <= 0.15) & (kc.ask > 0) & (kc.bid < 1)), ["bid", "ask"]] = np.nan
up.loc[~((up.yes_ask > 0) & (up.yes_ask < 1) & (up.no_ask > 0) & (up.no_ask < 1) & (up.yes_ask + up.no_ask - 1 <= 0.15)), ["yes_ask", "no_ask"]] = np.nan
BK = {**{k: Book(d, ["bid", "ask"]) for k, d in kc.groupby("market")}, **{k: Book(d, ["yes_ask", "no_ask"]) for k, d in up.groupby("market")}}
CB = {k: (b.t[ok], b.v[ok]) for k, b in BK.items() for ok in [~np.isnan(b.v).any(1)]}
AS = {}
if a.asof:
    q = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{a.asof}/part*.parquet")]).sort_values("asof")
    AS = {k: (ns(d["asof"]), d.p_series_a.to_numpy()) for k, d in q.groupby("series_id")}


def close(mk, T):
    t, v = CB[mk]; i = np.searchsorted(t, T - MIN, side="right") - 1
    return v[i] if i >= 0 and T - MIN - t[i] <= 60 * MIN else np.array([np.nan, np.nan])


def simulate(prev="start", preds="replay", theta=0.0695, every=10, delay=2, slip=0.01, start_h=48, ready=None, venues=("kalshi", "polyus")):
    out = []
    for (sid, venue), x in rows[rows.venue.isin(venues)].groupby(["series_id", "venue"]):
        r0 = x.iloc[0]; T0 = r0.start; T = T0.value if T0.unit == "ns" else T0.as_unit("ns").value
        step = every * MIN; t = np.arange(-(-(T - int(start_h * H)) // step) * step, T - 30 * MIN + 1, step)
        d0, e0 = PREV[sid]
        if pd.notna(d0):
            t = t[t > (d0 if prev == "start" else e0).as_unit("ns").value]
            if ready is not None:
                t = t[t >= ready(e0).as_unit("ns").value]
        if not len(t):
            continue
        if preds == "asof":
            if sid not in AS:
                continue
            ta, pa = AS[sid]; i = np.searchsorted(ta, t, side="right") - 1
            t, i = t[i >= 0], i[i >= 0]; pa = pa[i]
            if not len(t):
                continue
        c, fee = coef[venue][r0.month], kalshi_fee if venue == "kalshi" else (lambda v: taker_fee(v, theta))
        best = None
        for y in x.itertuples(index=False):
            if y.market not in BK:
                continue
            q, qe = BK[y.market].at(t), BK[y.market].at(t + delay * MIN)
            pm = y.p_model if preds == "replay" else np.where(bool(y.x_is_a), pa, 1 - pa)
            mid = (q[:, 0] + q[:, 1]) / 2 if venue == "kalshi" else (q[:, 0] + 1 - q[:, 1]) / 2
            p = sig(c[0] * np.asarray(_logit(mid)) + c[1] * np.asarray(_logit(pm)))
            cm = close(y.market, T); cl = (cm[0] + cm[1]) / 2 if venue == "kalshi" else (cm[0] + 1 - cm[1]) / 2
            legs = [(p, q[:, 1], qe[:, 1], y.won, mid, cl, "yes")] if venue == "kalshi" else [
                (p, q[:, 0], qe[:, 0], y.won, mid, cl, "yes"), (1 - p, q[:, 1], qe[:, 1], 1 - y.won, 1 - mid, 1 - cl, "no")]
            for pp, ask, ae, won, md, clo, side in legs:
                sc = ask + fee(np.nan_to_num(ask, nan=0.5))
                with np.errstate(invalid="ignore"):
                    ok = (pp - sc >= 0.06) & (sc > 0.02) & (sc < 0.98)
                if not ok.any():
                    continue
                i = int(np.argmax(ok))
                if best is not None and t[i] >= best["tn"]:
                    continue
                ea = ae[i] + slip
                best = {"tn": t[i], "skip": bool(np.isnan(ea) or not 0 < ea < 1)}
                if not best["skip"]:
                    best.update(series_id=sid, venue=venue, league=r0.league, month=r0.month, T=T0, market=y.market, side=side, won=won, p=float(pp[i]),
                                sig_ask=float(ask[i]), cost=float(ea + fee(np.array([ea]))[0]), h=(T - t[i]) / H, close_mid=float(clo), prev_end=e0)
        if best and not best["skip"]:
            out.append(best)
    d = pd.DataFrame(out); d["t"] = pd.to_datetime(d.tn, utc=True); d["prev_end"] = pd.to_datetime(d.prev_end, utc=True)
    return d


def show(n, x):
    if not len(x):
        print(f"  {n:46s}    0 bets"); return
    lo, hi = _roi_ci(x)
    print(f"  {n:46s} {len(x):4d} bets  ROI {_roi(x):+6.1%} [{lo:+.1%}, {hi:+.1%}]  units {(x.won - x.cost).sum():+6.2f}  CLV {100 * (x.close_mid - x.cost).mean():+.1f}c")


def both(n, d, split=True):
    for v in ("kalshi", "polyus"):
        x = d[d.venue == v]; show(f"{n} | {v}", x)
        if split:
            show(f"    entered 24-48 h before", x[x.h > 24])


base = simulate()
ref = pd.read_parquet(f"data/processed/entry_check_{'major2' if a.major else 'h35'}.parquet"); ref = ref[ref.rule == "timing"]
if not a.major:
    j = base.merge(ref, on=["series_id", "venue"], suffixes=("", "_r"))
    print(f"reproduces entry_check_h35: {len(base)} vs {len(ref)} bets, {len(j)} shared, max cost difference {(j.cost - j.cost_r).abs().max():.1e}")
both("as published", base)

if "C" in a.only:
    print("\nC. corrections, one at a time and together")
    both("C2 previous match ended + 5 min", simulate(prev="end"))
    both("C1 predictions from finished games", simulate(preds="asof"))
    both("C3 fee 0.11", simulate(theta=0.11, venues=("polyus",)), False) if False else show("C3 fee 0.11 | polyus", simulate(theta=0.11, venues=("polyus",)))
    al = simulate(prev="end", preds="asof", theta=0.11); both("C1 + C2 + C3", al)
    al.to_parquet("data/processed/entry_fresh_corrected.parquet", index=False)
    # The same bets, old and new prediction: how far did they move?
    x = base[(base.h > 24)]; pn = []
    for r in x.itertuples():
        i = np.searchsorted(AS[r.series_id][0], r.tn, side="right") - 1 if r.series_id in AS else -1
        pn.append(AS[r.series_id][1][i] if i >= 0 else np.nan)
    o = m.drop_duplicates("series_id").set_index("series_id").p_series_a.reindex(x.series_id).to_numpy(); d = np.abs(np.array(pn) - o)
    print(f"  24-48 h bets: prediction moved by {np.nanmedian(d):.4f} (median), {np.nanquantile(d, .9):.4f} (90%), {np.nanmax(d):.3f} (max); no as-of prediction for {int(np.isnan(d).sum())}")

if "A4" in a.only:
    print("\nA4. bets the per-team freshness guard would have blocked at entry (previous match over, not in the data yet)")
    U = [pd.Timedelta(hours=0.5), pd.Timedelta(hours=12.5)]  # 19:30 and 07:30 Central in summer

    def twice_daily(lag_h, work_min=15):
        def f(e):
            e = e + pd.Timedelta(hours=lag_h); d = e.floor("D")
            return min(x for k in (0, 1) for u in U for x in [d + pd.Timedelta(days=k) + u] if x >= e) + pd.Timedelta(minutes=work_min)
        return f
    event = lambda lag_h: (lambda e: e + pd.Timedelta(hours=lag_h, minutes=45))
    e0 = simulate(prev="end")
    for nm, fn in (("twice-daily updates", twice_daily), ("after each match (45 min)", event)):
        for lag in (0, 1, 3):
            rd = [pd.notna(e) and t < fn(lag)(e) for t, e in zip(e0.t, e0.prev_end)]
            s = {v: f"{np.mean(np.array(rd)[(e0.venue == v).to_numpy()]):.1%}" for v in ("kalshi", "polyus")}
            print(f"  {nm:27s} scoreboard posted {lag} h after the match: blocked {np.mean(rd):5.1%} of {len(e0)} {s}")
    both("twice daily, 1 h: blocked bets wait", simulate(prev="end", ready=twice_daily(1)), False)
    both("after each match, 1 h: blocked bets wait", simulate(prev="end", ready=event(1)), False)

if "B5" in a.only:
    print("\nB5. faster polling, Polymarket US (same +2 min and +1c after the signal)")
    ref2 = pd.read_parquet("data/processed/early_listing_h35.parquet").set_index("series_id").kalshi_live
    x = base[base.venue == "polyus"].copy(); x["live"] = x.series_id.map(ref2)
    e = x[~x.live.astype(bool)]
    ask10 = np.array([BK[r.market].at(np.array([r.tn + 10 * MIN]))[0][0 if r.side == "yes" else 1] for r in e.itertuples()])
    gone, worse = np.isnan(ask10), ask10 > e.sig_ask.to_numpy() + 0.02 + 1e-9
    print(f"  early entries: {len(e)}; 10 minutes later the ask was gone in {gone.mean():.1%}, more than 2c higher in {worse.mean():.1%}, either {(gone | worse).mean():.1%}")
    for ev in (10, 2, 1):
        for dl in ((2,) if ev == 10 else (2, 1)):
            d = simulate(every=ev, delay=dl, venues=("polyus",)); lv = d.series_id.map(ref2)
            show(f"check every {ev:2d} min, enter +{dl} min | all", d); show("    series in the early group", d[lv.eq(False)])
            if ev < 10:
                k = d.merge(x, on="series_id", suffixes=("", "_b")); s = k[k.side == k.side_b]
                print(f"      same side as at 10 min: {len(s)} series, cost {100 * (s.cost - s.cost_b).mean():+.2f}c each; other side {len(k) - len(s)}; only here {len(d) - len(k)}, lost {len(x) - len(k)}")
