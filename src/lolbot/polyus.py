"""Polymarket US (CFTC-regulated venue): LoL match markets and price history.

Public, keyless gateway: https://gateway.polymarket.us (docs.polymarket.us).
  * GET /v1/events?seriesId=33  -> League of Legends events (series "league-of-legends"),
    each with its markets (sportsMarketType esports_match_winner / moneyline / futures).
  * GET /v1/price-history?symbol=<market slug>&fidelity=1&timestamp.startTimestamp=..
    &timestamp.endTimestamp=..  -> about 1-minute points for windows up to 24 h.
    longPrice  = display price of YES (the "long" side's team), normally the best ASK;
    shortPrice = display price of NO (the other team), normally 1 - best BID.
    So both are executable buy prices (before fees), not mids.
  * GET /v1/markets/{slug}/settlement -> {"settlement": 1.0 | 0.0 | 0.5}.

Fee (docs.polymarket.us/fees): taker fee = theta * C * p * (1 - p); theta 0.11 for app
users below $10k monthly volume (0.0695 for API takers). Makers pay none.

Outputs (data/markets/):
  polyus_markets.parquet  one row per match-winner market
  polyus_prices.parquet   market, ts, yes_ask, no_ask (UTC; ts = end of the source minute)

Usage:
    python -m lolbot.polyus fetch     # events + settlements + price windows (cached, resumable)
    python -m lolbot.polyus build     # cached JSON -> parquet

Research only: reads public data, never trades.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from lolbot.market_history import get

ROOT = Path(__file__).resolve().parents[2]
MK = ROOT / "data" / "markets"
CACHE = MK / "cache" / "polyus"
BASE = "https://gateway.polymarket.us"
LOL_SERIES_ID = 33
TAKER_THETA = 0.11     # app/web users below $10k 30-day taker volume (docs.polymarket.us/fees)
API_TAKER_THETA = 0.0695  # "flat ... for all API taker trades, with no minimum volume" (checked 2026-12-21)
# Price windows relative to the listed game start (hours): two <= 24 h requests.
WINDOWS = ((-48, -24), (-24, 2))
PAUSE = 0.12  # seconds between requests (public limit is about 20 req/s per IP)


def taker_fee(p, theta: float | None = None):
    return (TAKER_THETA if theta is None else theta) * p * (1 - p)


def _ts(s: str | None) -> int | None:
    if not s:
        return None
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def fetch_events() -> list[dict]:
    ev, off = [], 0
    while True:
        d = get(f"{BASE}/v1/events", {"seriesId": LOL_SERIES_ID, "limit": 50, "offset": off})
        page = (d or {}).get("events", [])
        ev += page
        off += 50
        if len(page) < 50 or off > 50000:
            break
        time.sleep(PAUSE)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "events.json").write_text(json.dumps(ev), encoding="utf-8")
    return ev


def match_markets(ev: list[dict]) -> list[dict]:
    out = []
    for e in ev:
        for m in e.get("markets") or []:
            if m.get("sportsMarketType") not in ("esports_match_winner", "moneyline"):
                continue
            sides = m.get("marketSides") or []
            lo = [s for s in sides if s.get("long")]
            sh = [s for s in sides if not s.get("long")]
            if not lo or not sh:
                continue
            out.append({
                "market": m["slug"], "market_id": str(m.get("id")), "event_slug": e.get("slug"),
                "event_title": e.get("title"), "team_0": lo[0].get("description"),
                "team_1": sh[0].get("description"),
                "game_start": m.get("gameStartTime") or e.get("startTime") or e.get("startDate"),
                "event_start": e.get("startTime") or e.get("startDate"),
                "closed": bool(m.get("closed")), "status": m.get("status"),
                "score": e.get("score"), "finished": e.get("finishedTimestamp"),
                "volume": m.get("volume"),
            })
    return out


def _cached(kind: str, key: str, url: str, params: dict | None):
    p = CACHE / kind / f"{key}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    d = get(url, params)
    if d is None:
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d), encoding="utf-8")
    time.sleep(PAUSE)
    return d


def fetch(limit: int | None = None) -> None:
    ev = fetch_events()
    mk = match_markets(ev)
    print(f"{len(ev)} events, {len(mk)} match-winner markets")
    now = int(time.time())
    for i, m in enumerate(mk[:limit] if limit else mk):
        try:
            _fetch_one(m, now)
        except RuntimeError as e:  # one bad market must not stop the backfill
            print(f"  skip {m['market']}: {e}", flush=True)
        if i % 100 == 0:
            print(f"  {i}/{len(mk)} {m['market']}", flush=True)


def _fetch_one(m: dict, now: int) -> None:
    if True:
        if m["closed"]:
            _cached("settlement", m["market"], f"{BASE}/v1/markets/{m['market']}/settlement", None)
        t0 = _ts(m["game_start"]) or _ts(m["event_start"])
        if t0 is None:
            return
        # The listed start can be early or late; anchor on the later of market/event start.
        t0 = max(t0, _ts(m["event_start"]) or t0)
        for a, b in WINDOWS:
            s, e = t0 + a * 3600, min(t0 + b * 3600, now)
            if e <= s:
                continue
            _cached("history", f"{m['market']}_{a}", f"{BASE}/v1/price-history",
                    {"symbol": m["market"], "fidelity": 1,
                     "timestamp.startTimestamp": s, "timestamp.endTimestamp": e})


def build() -> None:
    ev = json.loads((CACHE / "events.json").read_text(encoding="utf-8"))
    mk = pd.DataFrame(match_markets(ev))
    st = {}
    for p in (CACHE / "settlement").glob("*.json"):
        st[p.stem] = json.loads(p.read_text(encoding="utf-8")).get("settlement")
    mk["settlement"] = mk["market"].map(st)
    for c in ("game_start", "event_start", "finished"):
        mk[c] = pd.to_datetime(mk[c], utc=True, errors="coerce")
    mk.to_parquet(MK / "polyus_markets.parquet", index=False)
    rows = []
    for p in (CACHE / "history").glob("*.json"):
        slug = p.stem.rsplit("_", 1)[0]
        for h in json.loads(p.read_text(encoding="utf-8")).get("history", []):
            rows.append((slug, h.get("timestamp"), h.get("longPrice"), h.get("shortPrice")))
    pr = pd.DataFrame(rows, columns=["market", "ts", "yes_ask", "no_ask"]).dropna()
    # A point stamped s shows the quote at the END of the minute [s, s+60): its changes line up
    # with Kalshi 1-minute candles stamped (at their end) s+60 (corr 0.61 vs 0.16 at s; part H,
    # 2026-12-22). Store the time the quote was actually standing, so no backtest sees it early.
    pr["ts"] = pd.to_datetime(pr["ts"], unit="s", utc=True) + pd.Timedelta(seconds=60)
    pr = pr.drop_duplicates(["market", "ts"]).sort_values(["market", "ts"])
    pr.to_parquet(MK / "polyus_prices.parquet", index=False)
    sp = pr["yes_ask"] + pr["no_ask"] - 1
    print(f"wrote {len(mk)} markets ({mk['settlement'].notna().sum()} settled), "
          f"{len(pr)} price points for {pr['market'].nunique()} markets; "
          f"spread (yes_ask + no_ask - 1) median {sp.median():.3f}, p90 {sp.quantile(.9):.3f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fetch", "build"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        fetch(a.limit)
    build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
