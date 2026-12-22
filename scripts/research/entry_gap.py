"""Part H item 2: where H27's excess return (realized vs implied) sits. Reads
data/processed/entry_check_<tag>.parquet. Research only."""
import sys
import numpy as np, pandas as pd
from lolbot.backtest import _roi

d = pd.read_parquet(f"data/processed/entry_check_{sys.argv[1] if len(sys.argv) > 1 else 'base'}.parquet")
if "rule" in d.columns:
    d = d[d.rule == "timing"]
d["edge_b"] = pd.cut(d.edge, [0.06, 0.08, 0.12, 1], right=False, labels=["6-8c", "8-12c", ">=12c"])
d["price_b"] = pd.cut(d.cost, [0, 0.3, 0.5, 0.7, 1], right=False, labels=["<0.30", "0.30-0.50", "0.50-0.70", ">=0.70"])
d["h_b"] = pd.cut(d.h, [0.5, 6, 12, 24.01], right=False, labels=["0.5-6h", "6-12h", "12-24h"])
pd.set_option("display.width", 220)


def tab(g):
    return pd.Series({"bets": len(g), "ROI": _roi(g), "win_rate": g.won.mean(), "blend_p": g.p.mean(), "entry_mid": g.mid.mean(),
                      "close_mid": g.close_mid.mean(), "cost": g.cost.mean(),
                      "excess_vs_blend": g.won.mean() - g.p.mean(), "excess_vs_close": g.won.mean() - g.close_mid.mean()})


for v in ("kalshi", "polyus"):
    x = d[d.venue == v]
    print(f"\n===== {v}: {len(x)} bets =====")
    print(tab(x).round(3).to_frame("all").T.to_string())
    for col in ("edge_b", "price_b", "h_b"):
        print(x.groupby(col, observed=True).apply(tab, include_groups=False).round(3).to_string()); print()
    top = x.league.value_counts().head(10).index
    print(x[x.league.isin(top)].groupby("league").apply(tab, include_groups=False).sort_values("bets", ascending=False).round(3).to_string())
    # Side: favourite vs underdog by entry mid; and blend calibration deciles on the bets taken.
    x = x.assign(fav=np.where(x.mid >= 0.5, "favourite", "underdog"))
    print(); print(x.groupby("fav").apply(tab, include_groups=False).round(3).to_string())
