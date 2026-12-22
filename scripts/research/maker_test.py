"""H41 (part J): rest a bid at blend - 6c when a series' best edge is in [3c, 6c). Research only."""
import json
from pathlib import Path
from partj_common import *
from partj_common import _last_game_before_series, _logit, _roi, _roi_ci

m = live_preds()
rows = build_rows(m, "2026-01-01", 6, 6, 0.0695)
rows = rows[rows.venue == "kalshi"].copy()
rows["month"] = rows.start.dt.strftime("%Y-%m")
coef = month_coefs(rows)
rows = rows[(rows.start >= W0) & (rows.start < W1) & ~rows.league.isin(MAJOR_LEAGUES) & rows.month.isin(coef)]
last = _last_game_before_series()
kc = pd.read_parquet("data/markets/kalshi_game_minute.parquet")
kc = kc[kc.ticker.isin(set(rows.market))].copy()
kc.loc[~((kc.ask - kc.bid <= 0.15) & (kc.ask > 0) & (kc.bid < 1)), ["bid", "ask"]] = np.nan
books = {k: Book(g, ["bid", "ask"]) for k, g in kc.groupby("ticker")}
good = {k: Book(g.dropna(subset=["bid", "ask"]), ["bid", "ask"]) for k, g in kc.groupby("ticker")}


def lows(tk):
    f = Path("data/markets/cache/kalshi_game_minute") / f"{tk}.json"
    t, v = [], []
    for c in json.loads(f.read_text(encoding="utf-8")).get("candlesticks", []):
        vol = float(c.get("volume_fp", c.get("volume")) or 0)
        px = c.get("price") or {}
        lo = px.get("low_dollars", px.get("low"))
        if vol > 0 and lo is not None:
            lo = float(lo)
            t.append(c["end_period_ts"] * 10**9); v.append(lo / 100 if lo > 1 else lo)
    o = np.argsort(t)
    return np.array(t, dtype="int64")[o], np.array(v)[o]


def fill(L, bid, t0, t1):
    """First minute lying fully after t0 and ending by t1 with a trade strictly below the bid."""
    w = (L[0] >= t0 + MIN) & (L[0] <= t1) & (L[1] < bid - 1e-9)
    return int(L[0][np.argmax(w)]) if w.any() else None


taker, orders, fills2, sids = [], [], [], []
for sid, g in rows.groupby("series_id"):
    r0 = g.iloc[0]; T = r0.start; c = coef[r0.month]
    tt = grid(T, last.get(sid)); X = [x for x in g.itertuples() if x.market in books]
    if not len(tt) or not X:
        continue
    sids.append(sid); t = ns(tt); Tn = pd.Timestamp(T).value; end = Tn - 30 * MIN
    P, E, SC, EA = [], [], [], []
    for x in X:
        q, qe = books[x.market].at(t), books[x.market].at(t + 2 * MIN)
        p = sig(c[0] * _logit(q.mean(1)) + c[1] * _logit(x.p_model))
        sc = q[:, 1] + kalshi_fee(np.nan_to_num(q[:, 1], nan=0.5))
        P.append(p); SC.append(sc); EA.append(qe[:, 1])
        E.append(np.where((sc > 0.02) & (sc < 0.98) & ~np.isnan(q).any(1), p - sc, -9))
    P, E, SC, EA = map(np.array, (P, E, SC, EA))
    k = E.argmax(0); best = E.max(0)

    def closing(x):
        return good[x.market].at([Tn - MIN], 60)[0].mean()
    base = lambda x: {"series_id": sid, "league": r0.league, "month": r0.month, "market": x.market,
                      "won": float(x.won), "close_mid": closing(x)}
    hit = np.flatnonzero((E >= 0.06).any(0)); ti = hit[0] if len(hit) else len(t)
    if len(hit):
        s = int(np.argmax(E[:, ti] >= 0.06)); ea = EA[s, ti] + 0.01
        if 0 < ea < 1:
            taker.append({**base(X[s]), "p": P[s, ti], "cost": ea + kalshi_fee(np.array([ea]))[0], "t": t[ti]})
    tcancel = min(end, t[ti] if ti < len(t) else end)
    mk = np.flatnonzero((best[:ti] >= 0.03) & (best[:ti] < 0.06))
    if not len(mk):
        continue
    L = {}
    def order(i):
        s = int(k[i]); a = EA[s, i]
        if np.isnan(a):
            return None
        b = min(np.floor((P[s, i] - 0.06) * 100 + 1e-9) / 100, round(a - 0.01, 2))
        return (s, b) if b >= 0.02 else None
    o = order(mk[0])
    if o:
        x = X[o[0]]; L[o[0]] = lows(x.market)
        f = fill(L[o[0]], o[1], t[mk[0]] + 2 * MIN, tcancel)
        r = {**base(x), "p": P[o[0], mk[0]], "cost": o[1], "ask": EA[o[0], mk[0]], "t": t[mk[0]], "fill": f}
        if f:
            r["mid60"] = books[x.market].at([f + 60 * MIN], 60)[0].mean() if f + 60 * MIN < Tn else np.nan
            r["mid0"] = books[x.market].at([f], 10)[0].mean()
        orders.append(r)
    for i in mk:  # second version: re-priced at every check
        o = order(i)
        if o:
            if o[0] not in L:
                L[o[0]] = lows(X[o[0]].market)
            f = fill(L[o[0]], o[1], t[i] + 2 * MIN, min(tcancel, t[i] + 12 * MIN))
            if f:
                fills2.append({**base(X[o[0]]), "p": P[o[0], i], "cost": o[1], "fill": f}); break

tk, od, f2 = pd.DataFrame(taker), pd.DataFrame(orders), pd.DataFrame(fills2)
od.to_parquet("data/processed/maker_h41.parquet", index=False)
print(f"H41 Kalshi minor Jul-Oct: {len(sids)} series")
show("taker only (check: 135 / +15.45)", tk)
fl = od[od.fill.notna()]
print(f"static bid: {len(od)} orders, {len(fl)} filled ({len(fl) / len(od):.0%}); median bid below ask {100 * (od.ask - od.cost).median():.1f}c")


def combined(f, name):
    u = pd.Series(0.0, sids); tu = (tk.won - tk.cost).groupby(tk.series_id).sum(); u0 = u.add(tu, fill_value=0)
    mu = (f.won - f.cost).groupby(f.series_id).sum(); u1 = u0.copy(); u1[mu.index] = mu
    d = (u1 - u0).to_numpy(); rng = np.random.default_rng(0)
    bs = np.array([d[rng.integers(0, len(d), len(d))].sum() for _ in range(4000)])
    print(f"  {name}: taker {u0.sum():+.2f} units, combined {u1.sum():+.2f}; difference {d.sum():+.2f} "
          f"[{np.quantile(bs, .05):+.2f}, {np.quantile(bs, .95):+.2f}]; takers replaced {f.series_id.isin(tk.series_id).sum()}")


show("static fills", fl); show("  with live guards", fl[guards(fl)])
for mo, x in fl.groupby("month"):
    show("    " + mo, x)
un = od[od.fill.isna()]
print(f"  win minus blend p: filled {(fl.won - fl.p).mean():+.3f}, unfilled {(un.won - un.p).mean():+.3f}")
print(f"  mid 60 min after fill minus bid {100 * (fl.mid60 - fl.cost).mean():+.1f}c; mid at fill minus bid {100 * (fl.mid0 - fl.cost).mean():+.1f}c")
combined(fl, "static"); show("re-priced fills", f2); combined(f2, "re-priced")
