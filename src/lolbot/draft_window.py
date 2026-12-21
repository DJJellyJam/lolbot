"""H14: how Kalshi per-map (KXLOLMAP) prices move around the draft, and whether the
post-draft model beats the price in that window.

Timeline per map, relative to the OE game start t0 (the draft ends a few minutes before
t0; picks and bans are public on the broadcast as they happen):
  pre   last 1-minute candle ending at or before t0 - 15 min  (draft not started/early)
  lock  last candle ending at or before t0 - 1 min            (draft complete)
  live  t0 + 3 min                                            (game under way)

Reports: price moves |mid(lock) - mid(pre)| vs a quiet baseline (t0-45 -> t0-30); log loss
of the outcome for mid(pre), mid(lock), the pre-draft model and the post-draft model; a
regression of logit(mid at t0+3) on logit(mid at lock) and logit(model); a taker
simulation buying at the lock ask when the post-draft model's edge exceeds a threshold
(Kalshi fee ceil(0.07 P (1-P)) in cents).

    python -m lolbot.draft_window
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from lolbot.ratings import PROC, ROOT

MK = ROOT / "data" / "markets"


def _logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def _ll(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _at(c: pd.DataFrame, t: pd.Series, name: str, stale_min: float = 10) -> pd.DataFrame:
    q = pd.DataFrame({"market": t.index, "t": t.to_numpy()}).sort_values("t")
    m = pd.merge_asof(q, c.rename(columns={"ts": "t"}).sort_values("t")[["market", "t", "mid", "bid", "ask", "ts_c"]],
                      on="t", by="market", direction="backward")
    m.loc[(m["t"] - m["ts_c"]) > pd.Timedelta(minutes=stale_min), ["mid", "bid", "ask"]] = np.nan
    return m.set_index("market")[["mid", "bid", "ask"]].add_suffix(f"_{name}")


def frame() -> pd.DataFrame:
    c = pd.read_parquet(MK / "kalshi_map_minute.parquet").rename(columns={"ticker": "market"})
    c = c[c["bid"].notna() & c["ask"].notna() & (c["ask"] > c["bid"]) & (c["ask"] - c["bid"] <= 0.15)]
    c["mid"] = (c["bid"] + c["ask"]) / 2
    c["ts_c"] = c["ts"]
    mt = pd.read_parquet(MK / "matched.parquet")
    mt = mt[(mt["venue"] == "kalshi_map") & mt["series_id"].notna() & ~mt["ambiguous"].fillna(True).astype(bool)]
    g = pd.read_parquet(PROC / "games.parquet", columns=["gameid", "series_id", "game", "date", "blue_key", "blue_win"])
    mt = mt.merge(g.rename(columns={"game": "game_num"}), on=["series_id", "game_num"])
    mt["team_blue"] = mt["oe_team_key"] == mt["blue_key"]
    mt["won"] = np.where(mt["team_blue"], mt["blue_win"], 1 - mt["blue_win"]).astype(float)
    pp = pd.read_parquet(PROC / "postdraft_game_preds.parquet")[["gameid", "p_post", "p_pre_recal"]]
    mt = mt.merge(pp, on="gameid", how="left")
    for col in ("p_post", "p_pre_recal"):
        mt[col] = np.where(mt["team_blue"], mt[col], 1 - mt[col])
    mt = mt.set_index("market")
    t0 = mt["date"]
    parts = [_at(c, t0 - pd.Timedelta(minutes=k), n) for k, n in ((45, "q0"), (30, "q1"), (15, "pre"), (1, "lock"))]
    parts.append(_at(c, t0 + pd.Timedelta(minutes=3), "live", stale_min=3))
    return mt.join(parts)


def fee(p):
    return np.ceil(0.07 * p * (1 - p) * 100 - 1e-9) / 100


def report(f: pd.DataFrame) -> None:
    f = f[f["mid_pre"].notna() & f["mid_lock"].notna()]
    one = f.groupby("gameid").head(1)  # one side per map for move statistics
    print(f"maps with prices at pre and lock: {one['gameid'].nunique():,} "
          f"(game 1: {(one['game_num'] == 1).sum():,}); yes-rows {len(f):,}")
    q = one.dropna(subset=["mid_q0", "mid_q1"])
    print(f"mean |move| quiet t0-45 -> t0-30: {(q['mid_q1'] - q['mid_q0']).abs().mean():.4f} (n {len(q)})")
    print(f"mean |move| draft t0-15 -> t0-1:  {(one['mid_lock'] - one['mid_pre']).abs().mean():.4f}")
    lv = one.dropna(subset=["mid_live"])
    print(f"mean |move| t0-1 -> t0+3:         {(lv['mid_live'] - lv['mid_lock']).abs().mean():.4f} (n {len(lv)})")
    e = one.dropna(subset=["p_post"])
    e = e[e["date"].dt.year >= 2024]
    print(f"\noutcome log loss (n {len(e):,} maps with model and prices):")
    for name, col in (("price t0-15", "mid_pre"), ("price at lock", "mid_lock"), ("pre-draft model", "p_pre_recal"),
                      ("post-draft model", "p_post")):
        print(f"  {name:18s} {_ll(e['won'], e[col]).mean():.4f}")
    # does the model predict the price move across the draft, and after it?
    try:
        import statsmodels.api as sm  # noqa
        have_sm = True
    except ImportError:
        have_sm = False
    for lab, y_col, x_col in (("draft move", "mid_lock", "mid_pre"), ("after lock", "mid_live", "mid_lock")):
        z = e.dropna(subset=[y_col, x_col])
        X = np.column_stack([np.ones(len(z)), _logit(z[x_col]), _logit(z["p_post"])])
        y = _logit(z[y_col].to_numpy())
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ beta
        XtXi = np.linalg.inv(X.T @ X)
        hc1 = XtXi @ (X.T * res ** 2) @ X @ XtXi * len(z) / (len(z) - 3)
        print(f"  {lab}: logit({y_col}) ~ logit({x_col}) {beta[1]:.3f} + model {beta[2]:.3f} "
              f"(t {beta[2] / np.sqrt(hc1[2, 2]):.1f}), n {len(z)}")
    # taker simulation at the lock ask, both sides considered, at most one bet per map
    print("\ntaker at lock ask (fee incl.), post-draft model edge = p - ask - fee:")
    s = f[f["date"].dt.year >= 2024].dropna(subset=["p_post", "ask_lock"]).copy()
    s["cost"] = s["ask_lock"] + fee(s["ask_lock"])
    s["edge"] = s["p_post"] - s["cost"]
    for yr in ((2024, 2025), (2026,)):
        x = s[s["date"].dt.year.isin(yr)]
        for th in (0.02, 0.04, 0.06, 0.08):
            b = x[x["edge"] >= th].sort_values("edge").groupby("gameid").tail(1)
            if len(b):
                roi = (b["won"] - b["cost"]).sum() / b["cost"].sum()
                print(f"  {'-'.join(map(str, yr))} edge>={th:.2f}: {len(b):4d} bets, ROI {roi:+.1%}")


def main() -> int:
    report(frame())
    return 0


if __name__ == "__main__":
    sys.exit(main())
