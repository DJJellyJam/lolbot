"""M1 (part M): repricing of the series winner between games. Pre-registered in docs/research_log.md.

  python scripts/research/between_games.py            counts and quote quality only, no results
  python scripts/research/between_games.py --results  the 10 registered looks
"""
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from lolbot.evaluate import MAJOR_LEAGUES as MAJOR

ROOT = Path(__file__).resolve().parents[2]
MK = ROOT / "data" / "markets"
PRE_MIN, HORIZONS, MAX_AGE, MAX_SPREAD, MIN_EDGE = 15, (2, 5, 10), 30, 0.10, 0.05


def at(q, t, max_age=MAX_AGE):
    """Quote in force at t: last candle that had ended by t. -> bid, ask, age in minutes"""
    i = q[0].searchsorted(np.datetime64(t.tz_convert("UTC").tz_localize(None)), side="right") - 1
    if i < 0:
        return np.nan, np.nan, np.nan
    age = (np.datetime64(t.tz_convert("UTC").tz_localize(None)) - q[0][i]) / np.timedelta64(1, "m")
    return (q[1][i], q[2][i], age) if age <= max_age else (np.nan, np.nan, age)


def series_p(g, a, b, need):
    """P(team wins the series) from per-game probability g with a wins and b losses so far."""
    n, m = need - a, need - b
    return 1.0 if n <= 0 else 0.0 if m <= 0 else sum(comb(n - 1 + k, k) * g ** n * (1 - g) ** k for k in range(m))


def game_p(p, need):
    lo, hi = 1e-4, 1 - 1e-4
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if series_p(mid, 0, 0, need) < p else (lo, mid)
    return (lo + hi) / 2


def quotes(df):
    df = df.sort_values(["k", "ts"])
    ts = df["ts"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]")
    b, a, k = df["bid"].to_numpy(), df["ask"].to_numpy(), df["k"].to_numpy()
    cut = np.flatnonzero(np.r_[True, k[1:] != k[:-1], True])
    return {k[i]: (ts[i:j], b[i:j], a[i:j]) for i, j in zip(cut[:-1], cut[1:])}


def build():
    m = pd.read_parquet(MK / "matched.parquet")
    m = m[m["series_id"].notna() & ~m["ambiguous"].fillna(True).astype(bool) & m["oe_team_key"].notna()]
    m = m[pd.to_datetime(m["oe_start"], utc=True) >= "2026-01-01"]
    s = pd.read_parquet(ROOT / "data" / "processed" / "series.parquet", columns=["series_id", "best_of"])
    bo = {i: {3: 2, 5: 3}.get(b) for i, b in zip(s["series_id"], s["best_of"])}  # wins needed; the format is known live
    mp = m[(m["venue"] == "kalshi_map") & m["game_num"].notna()]
    km = pd.read_parquet(MK / "kalshi_map_minute.parquet", columns=["ticker", "ts", "bid"])
    km = km[km["ticker"].isin(set(mp["market"])) & (km["bid"] >= 0.97)].groupby("ticker")["ts"].min()
    mp = mp.assign(hit=mp["market"].map(km)).dropna(subset=["hit"]).sort_values("hit").drop_duplicates(["series_id", "game_num"])
    sig = {s: d.sort_values("game_num") for s, d in mp.groupby("series_id")}
    out = []
    for venue, f in (("kalshi", "kalshi_game_minute.parquet"), ("polyus", "polyus_prices.parquet")):
        x = m[(m["venue"] == venue) & m["series_id"].isin(sig)].sort_values("market").drop_duplicates("series_id")
        col = "ticker" if venue == "kalshi" else "market"
        q = pd.read_parquet(MK / f, filters=[(col, "in", list(x["market"]))]).rename(columns={col: "k"})
        if venue == "polyus":
            q = q.rename(columns={"yes_ask": "ask"}).assign(bid=lambda d: 1 - d["no_ask"])
        q = quotes(q[["k", "ts", "bid", "ask"]])
        for r in x.itertuples(index=False):
            need = bo.get(r.series_id)
            if r.market not in q or need not in (2, 3):
                continue
            t0 = pd.Timestamp(r.oe_start)
            t0 = t0 if t0.tzinfo else t0.tz_localize("UTC")
            b0, a0, age0 = at(q[r.market], t0 - pd.Timedelta(minutes=PRE_MIN))
            w = l = 0
            for g in sig[r.series_id].itertuples(index=False):
                if g.game_num != w + l + 1:  # an earlier game's end was never seen: the score is not known live
                    break
                won = g.oe_team_key == r.oe_team_key
                w, l = w + won, l + (not won)
                if max(w, l) >= need:
                    break
                d = dict(venue=venue, series_id=r.series_id, market=r.market, league=r.oe_league, need=need, n=w + l, w=w, l=l,
                         t=g.hit, day=str(t0.date()), pre_bid=b0, pre_ask=a0, pre_age=age0, y=r.oe_team_won)
                for h in HORIZONS:
                    d[f"bid{h}"], d[f"ask{h}"], d[f"age{h}"] = at(q[r.market], g.hit + pd.Timedelta(minutes=h), 5)
                out.append(d)
    d = pd.DataFrame(out)
    d["major"] = d["league"].isin(MAJOR)
    ok = lambda b, a: d[b].gt(0) & d[a].lt(1) & (d[a] - d[b]).between(0, MAX_SPREAD + 1e-9)
    d["ok0"] = ok("pre_bid", "pre_ask")
    for h in HORIZONS:
        d[f"ok{h}"] = d["ok0"] & ok(f"bid{h}", f"ask{h}")
    return d


def counts(d):
    print("states after a game (series still open), usable = both sides quoted within 10c, pre-match too, quote at most 5 min old")
    for (v, mj), x in d.groupby(["venue", "major"]):
        for need, z in [("Bo3", x[x.need == 2]), ("Bo5", x[x.need == 3])]:
            print(f"  {v:7s} {'major' if mj else 'minor'} {need}: {len(z):4d} states, {z.series_id.nunique():4d} series; pre ok {z.ok0.sum():4d}; "
                  + "; ".join(f"+{h}m {z[f'ok{h}'].sum()} (age med {z.loc[z[f'ok{h}'], f'age{h}'].median():.0f}, >5m {(z.loc[z[f'ok{h}'], f'age{h}'] > 5).mean():.0%})" for h in HORIZONS))
    print("states by game number:", d.groupby(["venue", "n"]).size().to_dict())


lg = lambda p: np.log(p / (1 - p))


def fit(X, y, w=None, it=25):
    b, w = np.zeros(X.shape[1]), np.ones(len(y)) if w is None else w
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ b))
        b = b + np.linalg.solve((X * (w * p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(len(b)), X.T @ (w * (y - p)))
    return b


def regress(d, h, nb=1000):
    x = d[d[f"ok{h}"] & d["y"].notna()]
    X = np.column_stack([lg((x[f"bid{h}"] + x[f"ask{h}"]) / 2), lg((x["pre_bid"] + x["pre_ask"]) / 2)])
    y, k = x["y"].to_numpy(float), pd.factorize(x["day"])[0]
    rng = np.random.default_rng(42)
    B = np.array([fit(X, y, np.bincount(rng.integers(0, k.max() + 1, k.max() + 1), minlength=k.max() + 1)[k].astype(float)) for _ in range(nb)])
    b, lo, hi = fit(X, y), *np.quantile(B, [.025, .975], axis=0)
    return len(x), b, lo, hi, B[:, 1].std()


def bets(d, venue):
    from lolbot.backtest import kalshi_fee
    from lolbot.polyus import taker_fee
    fee = (lambda p: kalshi_fee(np.asarray(p, float))) if venue == "kalshi" else (lambda p: taker_fee(p, 0.11))
    x = d[(d["venue"] == venue) & d["ok2"] & d["y"].notna()].copy()
    x["fair"] = [series_p(game_p((b + a) / 2, n), w, l, n) for b, a, n, w, l in zip(x.pre_bid, x.pre_ask, x.need, x.w, x.l)]
    ca, cb = x["ask2"] + fee(x["ask2"]), (1 - x["bid2"]) + fee(1 - x["bid2"])
    ea, eb = x["fair"] - ca, 1 - x["fair"] - cb
    x["edge"], x["cost"], x["won"] = np.maximum(ea, eb), np.where(ea >= eb, ca, cb), np.where(ea >= eb, x["y"], 1 - x["y"])
    x["mkt"] = np.where(ea >= eb, (x.bid2 + x.ask2) / 2, 1 - (x.bid2 + x.ask2) / 2)
    x["losing"] = np.where(ea >= eb, x.w < x.l, x.l < x.w)
    return x[x["edge"] >= MIN_EDGE].sort_values("t").drop_duplicates("series_id")


def results(d):
    from lolbot.h42 import boot_mean
    k = d[d["venue"] == "kalshi"]
    print("\nresult ~ logit(after) + logit(before), no intercept [95%, match days]")
    est = {}
    for h in HORIZONS:
        g = {"major": k[k.major], "minor": k[~k.major]} | ({"Bo3": k[k.need == 2], "Bo5": k[k.need == 3]} if h == 2 else {})
        for n, x in g.items():
            N, b, lo, hi, se = regress(x, h)
            est[h, n] = b[1], se
            print(f"  +{h:2d} min {n:5s} n {N:4d}: after {b[0]:.2f} [{lo[0]:.2f}, {hi[0]:.2f}]  before {b[1]:+.2f} [{lo[1]:+.2f}, {hi[1]:+.2f}]")
    b, s = np.array([est[2, "major"], est[2, "minor"]]).T
    w = 1 / s ** 2
    m, se = (b * w).sum() / w.sum(), w.sum() ** -.5
    print(f"  VERDICT +2 min, combined: before {m:+.3f} [{m - 1.96 * se:+.3f}, {m + 1.96 * se:+.3f}]")
    for v in ("kalshi", "polyus"):
        b = bets(d, v)
        if b.empty:
            print(f"  rule {v}: no bets")
            continue
        m, lo, hi = boot_mean(b["won"] / b["cost"] - 1, np.ones(len(b)), b["day"], 0.95)
        print(f"  RULE {v}: {len(b)} bets on {b.day.nunique()} days, return {m:+.1%} [{lo:+.1%}, {hi:+.1%}], won {b.won.mean():.1%}, mean cost {b.cost.mean():.3f}, "
              f"market mid {b.mkt.mean():.3f}, claimed edge {b.edge.mean():.3f}, on the side that is behind {b.losing.mean():.0%} -> {'PASS' if len(b) >= 50 and lo > 0 else 'NO PASS'}")


if __name__ == "__main__":
    d = build()
    counts(d)
    if "--results" in sys.argv:
        results(d)
