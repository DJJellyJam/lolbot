"""Part I item 1 (diagnostic): Kalshi market regime by month of 2026 for minor vs major
leagues: markets listed and matched, usable quotes T-24h..T-30min, spread, volume.
Research only."""
import numpy as np, pandas as pd
from lolbot.evaluate import MAJOR_LEAGUES

km = pd.read_parquet("data/markets/kalshi_markets.parquet")
km = km[km.series == "KXLOLGAME"]
km["mo"] = pd.to_datetime(km.occurrence.fillna(km.close_time), utc=True).dt.strftime("%Y-%m")
mt = pd.read_parquet("data/markets/matched.parquet")
mt = mt[(mt.venue == "kalshi") & mt.series_id.notna()].drop_duplicates("market")
mt["mo"] = pd.to_datetime(mt.oe_start, utc=True).dt.strftime("%Y-%m")
mt["minor"] = ~mt.oe_league.isin(MAJOR_LEAGUES)
kc = pd.read_parquet("data/markets/kalshi_game_minute.parquet").rename(columns={"ticker": "market"})
kc = kc.merge(mt[["market", "oe_start", "mo", "minor"]], on="market")
kc["lead_h"] = (kc.oe_start - kc.ts).dt.total_seconds() / 3600
w = kc[(kc.lead_h >= 0.5) & (kc.lead_h <= 24)].copy()
w["spread"] = w.ask - w.bid
w["usable"] = (w.spread <= 0.15) & (w.ask > 0) & (w.bid < 1)
w10 = w[w.ts.dt.minute % 10 == 0]
per = w10.groupby(["market", "mo", "minor"]).agg(usable_share=("usable", "mean"), any_usable=("usable", "max"),
                                                  spread=("spread", "median")).reset_index()
vol = w.groupby("market").volume.sum().rename("contracts")
dv = (w.volume.fillna(0) * (w.bid + w.ask) / 2).groupby(w.market).sum().rename("dollars")
per = per.join(vol, on="market").join(dv, on="market")
listed = km.groupby("mo").ticker.nunique().rename("listed")
g = per.groupby(["mo", "minor"]).agg(markets=("market", "size"), any_usable=("any_usable", "mean"),
                                     usable_checks=("usable_share", "mean"), med_spread=("spread", "median"),
                                     med_contracts=("contracts", "median"), med_dollars=("dollars", "median")).reset_index()
g = g.merge(listed, left_on="mo", right_index=True, how="left")
pd.set_option("display.width", 220)
for mi in (True, False):
    print(f"\n{'MINOR' if mi else 'MAJOR'} leagues (Kalshi KXLOLGAME, matched markets, T-24h..T-30min)")
    print(g[g.minor == mi].drop(columns="minor").round(3).to_string(index=False))
