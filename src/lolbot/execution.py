"""Limit-order (maker) execution simulation on Kalshi hourly candles.

Paying the ask plus the taker fee costs 2-6c per contract in thin LoL markets, which is
most of the model's edge. A maker instead posts a buy at its own price and waits.

Simulation, per buyable side (team YES, or totals YES/NO):
  * at the decision time T (= start - lead) post a buy at
        L = min(p - min_edge, own_ask(T) - 0.01)        (never crosses the spread)
  * it fills only if, in an hourly candle lying entirely inside [T, start), a trade went
    through strictly better than L: YES trade below L (buying YES), or YES trade above
    1 - L (buying NO = selling YES at 1 - L). Partial candles are ignored and the order
    is cancelled at the start, so no in-match fills.
  * maker fee assumed ceil(0.0175 * L * (1 - L)) per contract (conservative: many Kalshi
    markets charge makers nothing).
Adverse selection is in the backtest because outcomes are real: if fills mostly happen
when informed traders take the other side, ROI shows it.

    python -m lolbot.execution [--model gbm] [--lead 6]
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from lolbot.backtest import MK, PROC, _roi, _roi_ci, build_rows, load_model
from lolbot.evaluate import MAJOR_LEAGUES

MAKER_FEE_RATE = 0.0175


def maker_fee(p):
    return np.ceil(MAKER_FEE_RATE * p * (1 - p) * 100 - 1e-9) / 100


def _own_quotes(rows: pd.DataFrame) -> pd.DataFrame:
    r = rows.copy()
    yes = r["side"] == "yes"
    r["own_bid"] = np.where(yes, r["bid"], 1 - r["ask"])
    r["own_ask"] = np.where(yes, r["ask"], 1 - r["bid"])
    return r


def simulate(rows: pd.DataFrame, candles: pd.DataFrame, prob_col: str, min_edge: float) -> pd.DataFrame:
    """rows: one per buyable side with market, side ('yes'/'no'), cutoff, start, bid, ask
    (YES quotes at T), won (this side), prob_col. Returns rows with limit, filled, cost."""
    r = _own_quotes(rows)
    r["limit"] = np.minimum(np.floor((r[prob_col] - min_edge) * 100) / 100, r["own_ask"] - 0.01)
    r = r[(r["limit"] >= 0.02) & (r["limit"] <= 0.98)].copy()
    if r.empty:
        return r.assign(filled=False, cost=np.nan)
    c = candles[candles["market"].isin(r["market"].unique())][["market", "ts", "trade_high", "trade_low"]]
    c = c.dropna(subset=["trade_high", "trade_low"])
    m = r[["market", "side", "cutoff", "start", "limit"]].reset_index().merge(c, on="market")
    # whole candle inside [T, start): candle covers [ts - 1h, ts)
    inside = (m["ts"] - pd.Timedelta(hours=1) >= m["cutoff"]) & (m["ts"] <= m["start"])
    m = m[inside]
    hit = np.where(m["side"] == "yes", m["trade_low"] < m["limit"] - 1e-9,
                   m["trade_high"] > (1 - m["limit"]) + 1e-9)
    filled_idx = set(m.loc[hit, "index"])
    r["filled"] = r.index.isin(filled_idx)
    r["cost"] = r["limit"] + maker_fee(r["limit"].to_numpy())
    return r


def kalshi_series_sides(model: str, lead: float) -> pd.DataFrame:
    rows = build_rows(load_model(model), "2026-01-01", lead, 6.0)
    k = rows[rows["venue"] == "kalshi"].copy()
    k["side"] = "yes"   # each team's market: buy YES on the team we like
    return k


def kalshi_total_sides(model: str, lead: float) -> pd.DataFrame:
    from lolbot.ext_backtest import build
    rows = build(model, ["kalshi_total"], "2026-01-01", lead, 6.0)
    rows = rows.copy()
    rows["side"] = np.where(rows["x_is_a"].astype(bool), "yes", "no")
    # build() stored the NO row's p_mkt flipped; bid/ask stay as YES quotes.
    return rows


def report(name: str, sides: pd.DataFrame, candles: pd.DataFrame) -> pd.DataFrame:
    print(f"\n=== {name}: {sides['series_id'].nunique()} series, {len(sides)} buyable sides ===")
    print(f"  {'min edge':>8} {'posted':>7} {'filled':>7} {'fill%':>6} {'ROI':>7} {'90% CI':>17} "
          f"{'avg px':>7} | taker same bets: {'n':>5} {'ROI':>7}")
    out = {}
    for me in (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15):
        s = simulate(sides, candles, "p_model", me)
        # one order per series: the side with the biggest edge vs our limit
        s["edge"] = s["p_model"] - s["cost"]
        s = s.sort_values("edge", ascending=False).drop_duplicates("series_id")
        f = s[s["filled"]]
        lo, hi = _roi_ci(f)
        tk = s[(s["p_model"] - s["buy_cost"]) >= me]
        print(f"  {me:>8.2f} {len(s):>7} {len(f):>7} {len(f) / max(len(s), 1):>6.1%} {_roi(f):>+7.1%} "
              f"[{lo:+.1%}..{hi:+.1%}] {f['cost'].mean():>7.3f} | {len(tk):>22} "
              f"{((tk['won'] - tk['buy_cost']).sum() / tk['buy_cost'].sum() if len(tk) else np.nan):>+7.1%}")
        out[me] = f
    return out


def rolling_maker(sides: pd.DataFrame, candles: pd.DataFrame, name: str, min_months: int = 3,
                  min_fills: int = 30) -> pd.DataFrame:
    """Each month's min-edge and league scope are chosen from earlier months' maker results."""
    grid = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15)
    sims = {}
    for me in grid:
        s = simulate(sides, candles, "p_model", me)
        s["edge"] = s["p_model"] - s["cost"]
        s = s.sort_values("edge", ascending=False).drop_duplicates("series_id")
        s["month"] = s["start"].dt.strftime("%Y-%m")
        s["minor"] = ~s["league"].isin(MAJOR_LEAGUES)
        sims[me] = s[s["filled"]]
    months = sorted(pd.concat(sims.values())["month"].unique())
    picks = []
    for i, mo in enumerate(months):
        if i < min_months:
            continue
        best = None
        for me, f in sims.items():
            for scope in ("all", "minor"):
                h = f[f["month"] < mo]
                if scope == "minor":
                    h = h[h["minor"]]
                if len(h) >= min_fills and (best is None or _roi(h) > best[2]):
                    best = (me, scope, _roi(h))
        if best is None:
            continue
        me, scope, _ = best
        cur = sims[me][sims[me]["month"] == mo]
        if scope == "minor":
            cur = cur[cur["minor"]]
        picks.append(cur.assign(min_edge=me, scope=scope))
    if not picks:
        print(f"{name}: not enough history for the rolling test")
        return pd.DataFrame()
    b = pd.concat(picks).sort_values("start")
    lo, hi = _roi_ci(b)
    print(f"\n{name} ROLLING maker: {len(b)} fills over {b['month'].nunique()} months, ROI {_roi(b):+.1%} "
          f"[90% CI {lo:+.1%} .. {hi:+.1%}], avg price {b['cost'].mean():.3f}")
    print(b.groupby("month").apply(lambda d: pd.Series({"fills": len(d), "roi%": round(100 * _roi(d), 1),
                                                        "min_edge": d["min_edge"].iloc[0], "scope": d["scope"].iloc[0]}),
                                   include_groups=False).to_string())
    return b


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gbm")
    ap.add_argument("--lead", type=float, default=6.0)
    ap.add_argument("--which", default="series,totals")
    a = ap.parse_args(argv)
    candles = pd.read_parquet(MK / "kalshi_candles.parquet").rename(columns={"ticker": "market"})
    if "trade_high" not in candles:
        print("rebuild candles first: python -m lolbot.market_history build")
        return 1
    if "series" in a.which:
        s = kalshi_series_sides(a.model, a.lead)
        report(f"Kalshi series winner, lead {a.lead}h", s, candles)
        rolling_maker(s, candles, "series winner")
    if "totals" in a.which:
        t = kalshi_total_sides(a.model, a.lead)
        report(f"Kalshi games total, lead {a.lead}h", t, candles)
        rolling_maker(t, candles, "games total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
