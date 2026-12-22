"""Part J downloads (public, read-only, cached and resumable).
    python scripts/research/fetch_partj.py totals   1-min candles, minor KXLOLTOTALMAPS, Jul-Oct 2026
    python scripts/research/fetch_partj.py bo2      Polymarket US three-way prices + settlements"""
import json, sys
import pandas as pd
from lolbot.market_history import CACHE, KALSHI, _cache_path, get
import lolbot.polyus as U


def totals():
    from lolbot.evaluate import MAJOR_LEAGUES
    from lolbot.ext_backtest import _event_maps
    ks, _ = _event_maps()
    raw = json.loads((CACHE / "kalshi_markets_KXLOLTOTALMAPS.json").read_text(encoding="utf-8"))
    src = {m["ticker"]: m.get("_source") for m in raw}
    k = pd.DataFrame({"ticker": list(src)})
    k["series_id"] = k.ticker.map({m["ticker"]: ks.get(m["event_ticker"].split("-", 1)[1]) for m in raw})
    s = pd.read_parquet("data/processed/series.parquet", columns=["series_id", "start", "league"])
    d = k.merge(s, on="series_id")
    d = d[(d.start >= "2026-07-01") & (d.start < "2026-11-01") & ~d.league.isin(MAJOR_LEAGUES)]
    (CACHE / "kalshi_total_minute").mkdir(parents=True, exist_ok=True)
    todo = [r for r in d.itertuples() if not _cache_path("kalshi_total_minute", r.ticker).exists()]
    print(f"{len(d)} markets, {len(todo)} to fetch", flush=True)
    for i, r in enumerate(todo, 1):
        p = {"start_ts": int((r.start - pd.Timedelta(hours=48)).timestamp()),
             "end_ts": int((r.start + pd.Timedelta(hours=1)).timestamp()), "period_interval": 1}
        base = f"{KALSHI}/historical/markets" if src[r.ticker] == "historical" else f"{KALSHI}/series/KXLOLTOTALMAPS/markets"
        try:
            c = get(f"{base}/{r.ticker}/candlesticks", p)
        except RuntimeError as e:
            print(r.ticker, e, flush=True)
            continue
        _cache_path("kalshi_total_minute", r.ticker).write_text(json.dumps(c or {}), encoding="utf-8")
        if i % 100 == 0:
            print(i, flush=True)
    print("done", flush=True)


def bo2():
    ev = json.loads((U.CACHE / "events.json").read_text(encoding="utf-8"))
    n = 0
    for e in ev:
        for m in e.get("markets") or []:
            if "DRAWABLE" not in str(m.get("sportsMarketTypeV2")):
                continue
            t0 = U._ts(m.get("gameStartTime") or e["startTime"])
            U._cached("settlement_bo2", m["slug"], f"{U.BASE}/v1/markets/{m['slug']}/settlement", None)
            for a, b in U.WINDOWS:
                U._cached("history_bo2", f"{m['slug']}_{a}", f"{U.BASE}/v1/price-history",
                          {"symbol": m["slug"], "fidelity": 1, "timestamp.startTimestamp": t0 + a * 3600,
                           "timestamp.endTimestamp": t0 + b * 3600})
            n += 1
    print("bo2 markets", n)


{"totals": totals, "bo2": bo2}[sys.argv[1]]()
