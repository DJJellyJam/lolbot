"""Part H checks on H27 entry timing (first edge >= 6c from T-24h, 10-minute checks, minor
leagues, Jul-Oct 2026). Research only; no orders.

    python scripts/research/entry_check.py --tag base
        [--preds data/processed/live_replay_preds.parquet]   live-code predictions
        [--sched]          entry only after the last Leaguepedia-SCHEDULED match of either team (+3 h)
        [--delay 2]        enter at the ask this many minutes after the signal
        [--slip 0.01]      add this to the entry ask
Writes data/processed/entry_check_<tag>.parquet (one row per bet, with CLV fields).
"""
import argparse, json
import numpy as np, pandas as pd
from lolbot.backtest import (build_rows, load_model, kalshi_fee, _fit_blend, _roi, _roi_ci, _logit,
                             _last_game_before_series)
from lolbot.evaluate import MAJOR_LEAGUES
from lolbot.polyus import taker_fee

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--theta", type=float, default=0.0695)
ap.add_argument("--edge", type=float, default=0.06)
ap.add_argument("--preds", default=None)
ap.add_argument("--sched", action="store_true")
ap.add_argument("--delay", type=int, default=0)
ap.add_argument("--slip", type=float, default=0.0)
ap.add_argument("--start-h", type=float, default=24)
ap.add_argument("--major", action="store_true", help="major leagues instead of minor (diagnostic)")
ap.add_argument("--from", dest="w0", default="2026-07-01")
ap.add_argument("--baseline", choices=["underdog", "calib"], default=None,
                help="H31 no-model rules: buy the underdog at the first usable quote, or the side the "
                     "out-of-sample calibration curve calls >= edge underpriced")
ap.add_argument("--old-quotes", action="store_true", help="pre-fix quote carry-forward (for comparison)")
ap.add_argument("--to", dest="w1", default="2026-11-01")
ap.add_argument("--no-openers", action="store_true", help="skip a league's first 28 days of the year (live guard)")
a = ap.parse_args()
MAXAGE = pd.Timedelta(minutes=10)
W0, W1 = pd.Timestamp(a.w0, tz="UTC"), pd.Timestamp(a.w1, tz="UTC")
sig = lambda z: 1 / (1 + np.exp(-z))

m = load_model("trprroster")
if a.preds:
    alt = pd.read_parquet(a.preds).drop_duplicates("series_id").set_index("series_id")
    j = m.series_id.isin(alt.index)
    same = alt.reindex(m.series_id[j]).team_a.to_numpy() == m.loc[j, "team_a"].to_numpy()
    pa = alt.reindex(m.series_id[j]).p_series_a.to_numpy()
    m.loc[j, "p_series_a"] = np.where(same, pa, 1 - pa)
    late = (m.start >= W0) & ~j
    print(f"--preds: replaced {int(j.sum())} predictions; dropped {int(late.sum())} Jul+ series without one")
    m = m[~late]
rows = build_rows(m, "2026-01-01", 6, 6, a.theta)
rows = rows[rows.venue.isin(["kalshi", "polyus"])].copy()
rows["month"] = rows.start.dt.strftime("%Y-%m")
coef = {}
for venue, g in rows.groupby("venue"):
    for mo in sorted(g.month.unique()):
        hist = g[g.month < mo]
        if hist.series_id.nunique() >= 150:
            coef[(venue, mo)] = _fit_blend(hist).coef_[0]
rows = rows[(rows.start >= W0) & (rows.start < W1) & (rows.league.isin(MAJOR_LEAGUES) if a.major else ~rows.league.isin(MAJOR_LEAGUES))]
rows = rows[[(v, mo) in coef for v, mo in zip(rows.venue, rows.month)]]
if a.no_openers:
    sp = load_model("trprroster")
    first = sp[sp.start.dt.year == 2026].groupby("league").start.min()
    rows = rows[(rows.start - rows.league.map(first)) >= pd.Timedelta(days=28)]
print("series by month:", rows.drop_duplicates(["series_id", "venue"]).groupby(["venue", "month"]).size().to_dict())
last = _last_game_before_series()

# Schedule-only rule: last Leaguepedia-scheduled match of either team before the series.
sched_last = {}
if a.sched:
    from lolbot.matching import norm
    sc = pd.read_parquet("data/leaguepedia/schedule.parquet")
    sc["start"] = pd.to_datetime(sc.start, utc=True)
    tm = json.loads(open("data/leaguepedia/bridge_maps.json", encoding="utf-8").read())["team"]
    tg = pd.read_parquet("data/processed/team_games.parquet", columns=["team_key", "teamname"]).dropna()
    by_name = tg.assign(n=tg.teamname.map(norm)).groupby("n").team_key.agg(lambda s: s.value_counts().index[0]).to_dict()
    key = lambda n: tm.get(n) or by_name.get(norm(n)) if isinstance(n, str) else None
    sc["k1"], sc["k2"] = sc.Team1.map(key), sc.Team2.map(key)
    print(f"schedule rows {len(sc)}; both teams mapped {(sc.k1.notna() & sc.k2.notna()).mean():.1%}")
    ser = pd.read_parquet("data/processed/series.parquet")[["series_id", "team_a", "team_b"]].set_index("series_id")
    by_team = {}
    for r in sc.dropna(subset=["start"]).itertuples(index=False):
        for k in (r.k1, r.k2):
            if k:
                by_team.setdefault(k, []).append((r.start, frozenset((r.k1, r.k2))))
    for sid, T in rows.drop_duplicates("series_id")[["series_id", "start"]].itertuples(index=False):
        if sid not in ser.index:
            continue
        ta, tb = ser.loc[sid, "team_a"], ser.loc[sid, "team_b"]
        cand = [s for k in (ta, tb) for s, pr in by_team.get(k, [])
                if s < T - pd.Timedelta(hours=1) and s > T - pd.Timedelta(hours=48)
                and not (pr == frozenset((ta, tb)) and abs((s - T).total_seconds()) < 12 * 3600)]
        sched_last[sid] = max(cand) + pd.Timedelta(hours=3) if cand else pd.NaT

kc = pd.read_parquet("data/markets/kalshi_game_minute.parquet").rename(columns={"ticker": "market"})
up = pd.read_parquet("data/markets/polyus_prices.parquet")
kv = (kc.ask - kc.bid <= 0.15) & (kc.ask > 0) & (kc.bid < 1)
uv = (up.yes_ask > 0) & (up.yes_ask < 1) & (up.no_ask > 0) & (up.no_ask < 1) & (up.yes_ask + up.no_ask - 1 <= 0.15)
if a.old_quotes:  # before the fix: drop unusable points, so an older good quote is carried past them
    kc, up = kc[kv], up[uv]
else:  # fixed (longshot audit): a newer unusable point (empty / wide / one-sided book) voids the old quote
    kc.loc[~kv, ["bid", "ask"]] = np.nan
    up.loc[~uv, ["yes_ask", "no_ask"]] = np.nan
kc, up = kc.sort_values("ts"), up.sort_values("ts")
kg, ug = dict(tuple(kc.groupby("market"))), dict(tuple(up.groupby("market")))

calib = {}
if a.baseline == "calib":
    # H31 (b): outcome vs logit(mid at the first usable quote at or after T - 24 h), minor leagues,
    # both venues pooled, mirrored (each series from both sides, so the curve is side-neutral, no
    # intercept); for each month fitted on earlier months only (>= 150 series).
    allr = build_rows(m, "2026-01-01", 6, 6, a.theta)
    allr = allr[allr.venue.isin(["kalshi", "polyus"]) & ~allr.league.isin(MAJOR_LEAGUES)]
    allr = allr.sort_values("x_is_a", ascending=False).drop_duplicates(["series_id", "venue"])
    cr = []
    for x in allr.itertuples(index=False):
        P = kg.get(x.market) if x.venue == "kalshi" else ug.get(x.market)
        if P is None:
            continue
        cols = ["bid", "ask"] if x.venue == "kalshi" else ["yes_ask", "no_ask"]
        w = P[(P.ts >= x.start - pd.Timedelta(hours=24)) & (P.ts < x.start)].dropna(subset=cols)
        if w.empty:
            continue
        q = w.iloc[0]
        mid = (q.bid + q.ask) / 2 if x.venue == "kalshi" else (q.yes_ask + 1 - q.no_ask) / 2
        cr.append({"month": x.start.strftime("%Y-%m"), "mid": mid, "won": x.won, "venue": x.venue})
    cr = pd.DataFrame(cr)
    cr = pd.concat([cr, cr.assign(mid=1 - cr.mid, won=1 - cr.won)])
    for mo in sorted(cr.month.unique()):
        h = cr[cr.month < mo]
        if len(h) // 2 >= 150:
            z, y, b = np.asarray(_logit(h.mid.clip(0.01, 0.99))), h.won.to_numpy(float), 1.0
            for _ in range(50):  # Newton steps for won ~ sigmoid(b * z), no intercept
                pz = sig(b * z)
                b -= np.sum((pz - y) * z) / max(np.sum(pz * (1 - pz) * z * z), 1e-9)
            calib[mo] = float(b)
    print("calibration slope by month (fitted on earlier months; >1 = favourites underpriced):",
          {k: round(v, 3) for k, v in calib.items()})


def quotes(df, cols, times, maxage=MAXAGE):
    g = pd.merge_asof(pd.DataFrame({"t": times}), df[["ts"] + cols], left_on="t", right_on="ts")
    g.loc[(g.t - g.ts) > maxage, cols] = np.nan
    return g.reset_index(drop=True)


out, n_blocked = [], 0
for (sid, venue), g in rows.groupby(["series_id", "venue"]):
    r0 = g.iloc[0]
    T, c = r0.start, coef[(venue, r0.month)]
    lg = last.get(sid)
    times = pd.date_range((T - pd.Timedelta(hours=a.start_h)).ceil("10min"), T - pd.Timedelta(minutes=30), freq="10min")
    if a.sched:
        sl = sched_last.get(sid, pd.NaT)
        times = times[times > sl] if pd.notna(sl) else times
    elif pd.notna(lg):
        times = times[times > lg]
    t6 = pd.DatetimeIndex([T - pd.Timedelta(hours=6)])
    times6 = t6[t6 > (sched_last.get(sid, pd.NaT) if a.sched else lg)] if pd.notna(sched_last.get(sid, pd.NaT) if a.sched else lg) else t6
    if len(times) == 0:
        continue
    def evaluate(times):
        etimes = times + pd.Timedelta(minutes=a.delay)
        best = None
        for x in g.itertuples(index=False):
            if venue == "kalshi":
                if x.market not in kg:
                    continue
                P = kg[x.market]
                q, qe = quotes(P, ["bid", "ask"], times), quotes(P, ["bid", "ask"], etimes)
                mid = (q.bid + q.ask) / 2
                p = pd.Series(sig(c[0] * _logit(mid) + c[1] * _logit(x.p_model)))
                legs = [(p, q.ask, qe.ask, x.won, mid, "yes")]
            else:
                if x.market not in ug:
                    continue
                P = ug[x.market]
                q, qe = quotes(P, ["yes_ask", "no_ask"], times), quotes(P, ["yes_ask", "no_ask"], etimes)
                mid = (q.yes_ask + 1 - q.no_ask) / 2
                p = pd.Series(sig(c[0] * _logit(mid) + c[1] * _logit(x.p_model)))
                legs = [(p, q.yes_ask, qe.yes_ask, x.won, mid, "yes"), (1 - p, q.no_ask, qe.no_ask, 1 - x.won, 1 - mid, "no")]
            fee = kalshi_fee if venue == "kalshi" else (lambda v: taker_fee(v, a.theta))
            for pp, ask, ask_e, won, md, side in legs:
                sig_cost = ask + fee(ask.fillna(0.5).to_numpy())
                if a.baseline == "underdog":
                    pp = md.copy()
                    ok = (md < 0.5) & ask.notna() & (sig_cost > 0.02) & (sig_cost < 0.98)
                    first = int(np.argmax(ask.notna().to_numpy())) if ask.notna().any() else None
                    ok = ok & (pd.Series(np.arange(len(ok))) == first)  # only the first usable check
                elif a.baseline == "calib":
                    b = calib.get(r0.month)
                    if b is None:
                        continue
                    pp = pd.Series(sig(b * _logit(md.clip(0.01, 0.99))))
                    ok = ((pp - sig_cost) >= a.edge) & (sig_cost > 0.02) & (sig_cost < 0.98)
                else:
                    ok = ((pp - sig_cost) >= a.edge) & (sig_cost > 0.02) & (sig_cost < 0.98)
                if not ok.any():
                    continue
                i = int(np.argmax(ok.to_numpy()))
                if best is not None and times[i] >= best["t"]:
                    continue
                ea = ask_e.iloc[i] + a.slip
                if np.isnan(ea) or not (0 < ea < 1):
                    best = {"t": times[i], "skip": True}
                    continue
                cost = float(ea + fee(np.array([ea]))[0])
                # Closing prices for our side: last quote before the start (at most 60 min old).
                cq = quotes(P.dropna(subset=["bid", "ask"] if venue == "kalshi" else ["yes_ask", "no_ask"]),
                            list(P.columns.drop(["market", "ts"], errors="ignore")), pd.DatetimeIndex([T - pd.Timedelta(minutes=1)]),
                            pd.Timedelta(minutes=60)).iloc[0]
                if venue == "kalshi":
                    cmid, cbid = (cq.bid + cq.ask) / 2, cq.bid
                else:
                    cm = (cq.yes_ask + 1 - cq.no_ask) / 2
                    cmid, cbid = (cm, 1 - cq.no_ask) if side == "yes" else (1 - cm, 1 - cq.yes_ask)
                best = {"t": times[i], "skip": False, "series_id": sid, "venue": venue, "league": r0.league,
                        "month": r0.month, "T": T, "market": x.market, "side": side, "p": float(pp.iloc[i]),
                        "mid": float(md.iloc[i]), "sig_cost": float(sig_cost.iloc[i]), "cost": cost, "won": won,
                        "h": (T - times[i]).total_seconds() / 3600, "close_mid": cmid, "close_bid": cbid,
                        "blocked_by_actual": bool(pd.notna(lg) and times[i] <= lg)}
        return best
    for rule, tt in (("timing", times), ("fixed6", times6)):
        if len(tt) == 0:
            continue
        best = evaluate(tt)
        if best and not best["skip"]:
            out.append({**best, "rule": rule})
d = pd.DataFrame(out)
if d.empty:
    print(f"\n[{a.tag}] no bets"); raise SystemExit(0)
d["edge"] = d.p - d.sig_cost
d.to_parquet(f"data/processed/entry_check_{a.tag}.parquet", index=False)


def show(name, x):
    lo, hi = _roi_ci(x)
    clv = (x.close_mid - x.cost).mean() * 100
    clvb = (x.close_bid - x.cost).mean() * 100
    print(f"  {name:28s} {len(x):4d} bets  ROI {_roi(x):+6.1%} [{lo:+.1%}, {hi:+.1%}]  units {(x.won - x.cost).sum():+6.2f}"
          f"  CLV vs close mid {clv:+.1f}c, vs close bid {clvb:+.1f}c")


print(f"\n[{a.tag}] preds={'live replay' if a.preds else 'backtest'} sched={a.sched} delay={a.delay} min slip={a.slip} "
      f"window {a.w0}..{a.w1} {'major' if a.major else 'minor'} openers={'skipped' if a.no_openers else 'kept'}")
f6 = d[d.rule == "fixed6"]
d = d[d.rule == "timing"]
for v in ("kalshi", "polyus"):
    if len(d[d.venue == v]):
        show(v, d[d.venue == v])
        show(f"  {v} fixed 6 h", f6[f6.venue == v])
        for mo, x in d[d.venue == v].groupby("month"):
            show(f"    {mo}", x)
if a.sched:
    b = d[d.blocked_by_actual]
    print(f"  entries the actual-games rule would have blocked: {len(b)}")
    for v in ("kalshi", "polyus"):
        if len(b[b.venue == v]):
            show(f"  of which {v}", b[b.venue == v])
