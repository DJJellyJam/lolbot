"""H39 (part J): first-edge entry timing on Kalshi games totals, both sides. Research only."""
import json
from pathlib import Path
from partj_common import *
from partj_common import _last_game_before_series, _logit
import lolbot.live as L
from lolbot.ext_backtest import _event_maps, _series_info, kalshi_total_rows
from lolbot.ratings import series_prob
from lolbot.series_shape import score_labels, score_probs

platt, shape = L.calibrators()
info = _series_info("trprroster")
lp = live_preds().set_index("series_id").p_series_a
info = info[info.series_id.isin(lp.index)].reset_index(drop=True)
j = (info.start >= W0).to_numpy()
gr = np.linspace(0.002, 0.998, 4000)
for bo in (3, 5):  # live per-game probability = inverse of (Platt of series_prob(p_game))
    w = j & (info.best_of == bo).to_numpy()
    p = lp.loc[info.series_id[w]].to_numpy()
    raw = sig(_logit(p) / platt[bo].coef_[0][0])
    pg = np.interp(raw, series_prob(gr, np.full(len(gr), bo)), gr)
    info.loc[w, [f"a_{x}_{y}" for x, y in score_labels(bo)]] = score_probs(pg, bo, *shape[bo])
rows = kalshi_total_rows(info, _event_maps()[0], 6, 6)
rows["month"] = rows.start.dt.strftime("%Y-%m")
coef = month_coefs(rows)
print("blend weights (mid, model):", {k: v.round(2).tolist() for k, v in coef.items() if k >= "2026-07"})
# markets to test come from the listing, not from having a 6 h quote
from lolbot.ext_backtest import _p_total_over, MK
km = pd.read_parquet(MK / "kalshi_markets.parquet"); km = km[km.series == "KXLOLTOTALMAPS"].copy()
km["series_id"] = km.event.str.split("-", n=1).str[1].map(_event_maps()[0])
km["line"] = km.title.str.extract(r"over (\d+\.5)", flags=2)[0].astype(float)
d = km.merge(info, on="series_id"); d["p_yes"] = _p_total_over(d, d.line); d["yes"] = (d.n_games > d.line).astype(float)
d["month"] = d.start.dt.strftime("%Y-%m")
d = d[(d.start >= W0) & (d.start < W1) & ~d.league.isin(MAJOR_LEAGUES) & d.month.isin(coef)]
last = _last_game_before_series()


def book(tk):
    f = Path("data/markets/cache/kalshi_total_minute") / f"{tk}.json"
    if not f.exists():
        return None, None
    r = []
    for c in json.loads(f.read_text(encoding="utf-8")).get("candlesticks", []):
        b, a = c.get("yes_bid") or {}, c.get("yes_ask") or {}
        r.append((c["end_period_ts"], b.get("close_dollars", b.get("close")), a.get("close_dollars", a.get("close"))))
    if not r:
        return None, None
    q = pd.DataFrame(r, columns=["ts", "bid", "ask"]).astype(float)
    if q[["bid", "ask"]].max().max() > 1:
        q[["bid", "ask"]] /= 100
    q["ts"] = pd.to_datetime(q.ts, unit="s", utc=True)
    q.loc[~((q.ask - q.bid <= 0.15) & (q.ask > 0) & (q.bid < 1)), ["bid", "ask"]] = np.nan
    return Book(q, ["bid", "ask"]), Book(q.dropna(), ["bid", "ask"])


out, n, usable, spreads = [], 0, 0, []
for sid, g in d.groupby("series_id"):
    r0 = g.iloc[0]; T = r0.start; c = coef[r0.month]; tt = grid(T, last.get(sid))
    if not len(tt):
        continue
    n += 1; t = ns(tt); best = None; any_q = False
    for x in g.itertuples():
        B, G = book(x.ticker)
        if B is None:
            continue
        q, qe = B.at(t), B.at(t + 2 * MIN); mid = q.mean(1)
        any_q |= (~np.isnan(mid)).any(); spreads.append(np.nanmedian(q[:, 1] - q[:, 0]) if (~np.isnan(mid)).any() else np.nan)
        pb = sig(c[0] * _logit(mid) + c[1] * _logit(x.p_yes))
        cm = G.at([pd.Timestamp(T).value - MIN], 60)[0].mean()
        for side, p, a, ae, won, cl in (("over", pb, q[:, 1], qe[:, 1], x.yes, cm), ("under", 1 - pb, 1 - q[:, 0], 1 - qe[:, 0], 1 - x.yes, 1 - cm)):
            sc = a + kalshi_fee(np.nan_to_num(a, nan=0.5)); e = p - sc
            ok = np.flatnonzero((e >= 0.06) & (sc > 0.02) & (sc < 0.98))
            if len(ok) and (best is None or (ok[0], -e[ok[0]]) < best[0]):
                i = ok[0]; ea = ae[i] + 0.01
                best = ((i, -e[i]), None if not 0 < ea < 1 else
                        {"series_id": sid, "league": r0.league, "month": r0.month, "market": x.ticker, "line": x.line, "side": side,
                         "p": p[i], "cost": ea + kalshi_fee(np.array([ea]))[0], "won": won, "close_mid": cl,
                         "h": (pd.Timestamp(T).value - t[i]) / 3.6e12})
    usable += any_q
    if best and best[1]:
        out.append(best[1])
b = pd.DataFrame(out); b.to_parquet("data/processed/totals_h39.parquet", index=False)
print(f"H39 Kalshi totals, minor, Jul-Oct: {n} series, {usable} with a usable quote; median spread {100 * np.nanmedian(spreads):.0f}c")
show("ALL", b); show("  with live guards", b[guards(b)])
for k, x in b.groupby(["line", "side"]):
    show(f"    line {k[0]} {k[1]}", x)
for k, x in b.groupby("month"):
    show("    " + k, x)
show("    entered 24-48 h", b[b.h > 24]); show("    entered 0.5-24 h", b[b.h <= 24])
