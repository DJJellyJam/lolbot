"""Part C section A: checks on the adopted model's Kalshi backtest that could make January
worse than the backtest. Diagnostics only: nothing here chooses a rule or threshold.

  decay       by quarter of 2026: rolling-bet ROI, CLV, model vs market log loss
  clv         CLV against executable prices (sell at the closing bid, net of fees) by
              favourite/underdog, price bucket, league tier
  integrity   late moves against us (robustness.integrity on this model's bets)
  rule        fixed rules (scope x threshold) on an out-of-sample monthly blend
  all         everything

    python -m lolbot.checks all [--model trprroster] [--lead 6]
Nothing here places orders.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from lolbot.backtest import (PROC, _blend, _fit_blend, _roi, _roi_ci, build_rows, kalshi_fee, last_before,
                             load_model, make_bets)
from lolbot.evaluate import MAJOR_LEAGUES
from lolbot.robustness import integrity, kalshi_prices, oos_blend


def _ll(y, p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _quarter(ts: pd.Series) -> pd.Series:
    return ts.dt.year.astype(str) + "Q" + ts.dt.quarter.astype(str)


def _close_quotes(b: pd.DataFrame, kp: pd.DataFrame, max_stale_h: float = 3.0) -> pd.DataFrame:
    """Last bid/ask of each bet's market strictly before the OE start."""
    k = b[["market", "start"]].copy()
    k["cutoff"] = k["start"]
    k["_i"] = np.arange(len(k))
    m = last_before(kp[["market", "ts", "bid", "ask"]], "market", k, pd.Timedelta(hours=max_stale_h))
    out = b.copy()
    out["bid_close"], out["ask_close"] = np.nan, np.nan
    out.iloc[m["_i"].to_numpy(), out.columns.get_loc("bid_close")] = m["bid"].to_numpy()
    out.iloc[m["_i"].to_numpy(), out.columns.get_loc("ask_close")] = m["ask"].to_numpy()
    return out


def _row(x: pd.DataFrame, extra: dict | None = None) -> dict:
    lo, hi = _roi_ci(x) if len(x) >= 10 else (np.nan, np.nan)
    d = {"bets": len(x), "roi": _roi(x), "lo90": lo, "hi90": hi, "units": (x["won"] - x["cost"]).sum()}
    d.update(extra or {})
    return d


def _fmt(df: pd.DataFrame) -> str:
    f = df.copy()
    for c in f.columns:
        if c in ("roi", "lo90", "hi90"):
            f[c] = (f[c] * 100).map(lambda v: f"{v:+.1f}%" if pd.notna(v) else "")
        elif f[c].dtype.kind == "f":
            f[c] = f[c].map(lambda v: f"{v:+.4f}" if pd.notna(v) else "")
    return f.to_string()


def decay(bets: pd.DataFrame, rows: pd.DataFrame) -> None:
    print("\n=== A1 edge decay by quarter (Kalshi) ===")
    k = bets[bets["venue"] == "kalshi"].copy()
    k["q"] = _quarter(k["start"])
    t = pd.DataFrame({q: _row(x, {"clv_mid": x["clv_mid"].mean(),
                                  "clv_t": x["clv_mid"].mean() / (x["clv_mid"].std() / np.sqrt(x["clv_mid"].notna().sum()))})
                      for q, x in k.groupby("q")}).T
    print("rolling bets:\n" + _fmt(t))
    r = rows[rows["venue"] == "kalshi"].sort_values("x_is_a", ascending=False).drop_duplicates("series_id").copy()
    r["q"] = _quarter(r["start"])
    r["ll_mkt"], r["ll_model"] = _ll(r["won"], r["p_mkt"]), _ll(r["won"], r["p_model"])
    r["minor"] = ~r["league"].isin(MAJOR_LEAGUES)
    g = r.groupby(["q", "minor"]).agg(n=("won", "size"), market=("ll_mkt", "mean"), model=("ll_model", "mean"))
    g["model_minus_market"] = g["model"] - g["market"]
    a = r.groupby("q").agg(n=("won", "size"), market=("ll_mkt", "mean"), model=("ll_model", "mean"))
    a["model_minus_market"] = a["model"] - a["market"]
    # paired SE of the difference
    a["se"] = r.groupby("q").apply(lambda d: (d["ll_model"] - d["ll_mkt"]).std() / np.sqrt(len(d)), include_groups=False)
    print("\nseries log loss at the lead (all series with a price), model - market < 0 = model better:\n" + _fmt(a))
    print("\nby tier:\n" + _fmt(g))


def clv_exec(bets: pd.DataFrame, kp: pd.DataFrame) -> pd.DataFrame:
    print("\n=== A2 CLV against executable prices (Kalshi) ===")
    k = _close_quotes(bets[bets["venue"] == "kalshi"].copy(), kp)
    k = k[k["bid_close"].notna()].copy()
    fee_sell = kalshi_fee(k["bid_close"].to_numpy())
    k["exit_net"] = k["bid_close"] - fee_sell             # sell our YES at the closing bid, taker fee
    k["clv_exec"] = k["exit_net"] - k["cost"]             # cost = entry ask + entry fee
    k["round_trip_cost"] = (k["cost"] - k["mid"]) + (k["close"] - k["exit_net"])
    k["fav"] = np.where(k["mid"] >= 0.5, "favourite", "underdog")
    k["bucket"] = pd.cut(k["mid"], [0, .2, .35, .5, .65, .8, 1.0])
    k["tier"] = np.where(k["league"].isin(MAJOR_LEAGUES), "major", "minor")
    print(f"{len(k)} bets with a closing quote; mean entry spread+fee {(k['cost'] - k['mid']).mean():.4f}, "
          f"mean exit spread+fee {(k['close'] - k['exit_net']).mean():.4f}")

    def stats(x):
        n = len(x)
        return pd.Series({"bets": n, "clv_mid": x["clv_mid"].mean(),
                          "t_mid": x["clv_mid"].mean() / (x["clv_mid"].std() / np.sqrt(n)) if n > 2 else np.nan,
                          "clv_vs_cost": x["clv_cost"].mean(), "clv_exec": x["clv_exec"].mean(),
                          "t_exec": x["clv_exec"].mean() / (x["clv_exec"].std() / np.sqrt(n)) if n > 2 else np.nan,
                          "exec>0": (x["clv_exec"] > 0).mean(), "roi": _roi(x)})
    print("all:\n" + _fmt(stats(k).to_frame("all").T))
    for by in ("fav", "bucket", "tier"):
        print(f"\nby {by}:\n" + _fmt(k.groupby(by, observed=True).apply(stats, include_groups=False)))
    return k


def rule_sensitivity(rows: pd.DataFrame) -> None:
    print("\n=== A4 rule sensitivity (Kalshi; blend refitted monthly on earlier months, fixed rule) ===")
    o = oos_blend(rows[rows["venue"] == "kalshi"], _fit_blend, _blend)
    b = make_bets(o.assign(p_blend=o["p_oos"]), 0.01, 0.0, "p_blend")
    b["minor"] = ~b["league"].isin(MAJOR_LEAGUES)
    print(f"months scored: {sorted(o['start'].dt.strftime('%Y-%m').unique())}")
    out = []
    for scope in ("minor", "all", "major"):
        pool = b if scope == "all" else b[b["minor"] == (scope == "minor")]
        for th in (0.02, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12):
            x = pool[pool["edge"] >= th].sort_values("edge", ascending=False).drop_duplicates("series_id")
            out.append({"scope": scope, "min_edge": th, **_row(x)})
    t = pd.DataFrame(out).set_index(["scope", "min_edge"])
    print(_fmt(t))
    cur = b[b["minor"]]
    x = cur[cur["edge"] >= 0.06].sort_values("edge", ascending=False).drop_duplicates("series_id").copy()
    x["q"] = _quarter(x["start"])
    print("\ncurrent rule (minor, edge >= 6c) by quarter:\n" +
          _fmt(pd.DataFrame({q: _row(y) for q, y in x.groupby("q")}).T))
    print("current rule without its best month / best two months / best league: " + ", ".join(
        f"{lab} {v:+.2f}u" for lab, v in (
            ("all", (x["won"] - x["cost"]).sum()),
            ("-best month", (x["won"] - x["cost"]).sum() - x.assign(u=x["won"] - x["cost"]).groupby(x["start"].dt.month)["u"].sum().nlargest(1).sum()),
            ("-best 2 months", (x["won"] - x["cost"]).sum() - x.assign(u=x["won"] - x["cost"]).groupby(x["start"].dt.month)["u"].sum().nlargest(2).sum()),
            ("-best league", (x["won"] - x["cost"]).sum() - x.assign(u=x["won"] - x["cost"]).groupby("league")["u"].sum().nlargest(1).sum()))))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["all", "decay", "clv", "integrity", "rule"])
    ap.add_argument("--model", default="trprroster")
    ap.add_argument("--lead", type=float, default=6.0)
    a = ap.parse_args(argv)
    rows = build_rows(load_model(a.model), "2026-01-01", a.lead, 6.0)
    kp = kalshi_prices()
    bets = pd.read_parquet(PROC / f"robust_bets_{a.model}_{a.lead:g}h.parquet")
    print(f"{a.model}, lead {a.lead}h: {len(bets[bets['venue'] == 'kalshi'])} Kalshi rolling bets "
          f"(robustness run), ROI {_roi(bets[bets['venue'] == 'kalshi']):+.1%}")
    if a.what in ("all", "decay"):
        decay(bets, rows)
    if a.what in ("all", "clv"):
        clv_exec(bets, kp)
    if a.what in ("all", "integrity"):
        integrity(bets, rows, kp)
    if a.what in ("all", "rule"):
        rule_sensitivity(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
