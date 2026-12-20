"""Snapshot Kalshi and Polymarket League of Legends match prices.

Each run fetches the currently open LoL match markets from both venues using
their public, read-only APIs (no account, no key) and appends one JSON line
per market to data/prices/YYYY-MM-DD.jsonl (UTC date). Schedule it every
10 minutes with Windows Task Scheduler (see scripts/run_price_logger.ps1).

This script only reads prices. It never places orders.

Usage:
    python -m lolbot.price_logger            # one snapshot
    python -m lolbot.price_logger --dry-run  # print counts, write nothing
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

UA = {"User-Agent": "lolbot-research/0.1", "Accept": "application/json"}
ROOT = Path(__file__).resolve().parents[2]
PRICES_DIR = ROOT / "data" / "prices"

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"
# Match winner (KXLOLGAME) and per-map winner (KXLOLMAP) series.
KALSHI_SERIES = ["KXLOLGAME", "KXLOLMAP"]

GAMMA_API = "https://gamma-api.polymarket.com"
POLY_LOL_TAG_ID = 65  # "league-of-legends"
# Skip events whose end date passed this long ago (stale listings that never closed).
POLY_STALE_AFTER = timedelta(days=2)
MATCH_TITLE_RE = re.compile(r"^LoL:\s.+\svs\.?\s.+", re.I)


def get_json(url: str, params: dict | None = None, retries: int = 2):
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:  # network blip, 429, 5xx
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed: {last}")


def _f(x):
    """Parse a price/size string to float, or None."""
    try:
        return None if x is None or x == "" else float(x)
    except (TypeError, ValueError):
        return None


def kalshi_snapshot(ts: str) -> list[dict]:
    rows = []
    for series in KALSHI_SERIES:
        cursor = None
        while True:
            params = {"series_ticker": series, "status": "open", "limit": 1000}
            if cursor:
                params["cursor"] = cursor
            d = get_json(f"{KALSHI_API}/markets", params)
            for m in d.get("markets", []):
                rows.append({
                    "ts": ts,
                    "venue": "kalshi",
                    "series": series,
                    "event": m.get("event_ticker"),
                    "market": m.get("ticker"),
                    "title": m.get("title"),
                    "outcome": m.get("yes_sub_title"),
                    "opponent": m.get("no_sub_title"),
                    "yes_bid": _f(m.get("yes_bid_dollars")),
                    "yes_ask": _f(m.get("yes_ask_dollars")),
                    "yes_bid_size": _f(m.get("yes_bid_size_fp")),
                    "yes_ask_size": _f(m.get("yes_ask_size_fp")),
                    "last": _f(m.get("last_price_dollars")),
                    "volume": _f(m.get("volume_fp")),
                    "open_interest": _f(m.get("open_interest_fp")),
                    "start_time": m.get("occurrence_datetime") or m.get("expected_expiration_time"),
                    "close_time": m.get("close_time"),
                    "status": m.get("status"),
                })
            cursor = d.get("cursor")
            if not cursor:
                break
    return rows


def _parse_dt(s):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None
    except ValueError:
        return None


def _jlist(x):
    if isinstance(x, list):
        return x
    try:
        return json.loads(x) if x else []
    except (TypeError, ValueError):
        return []


def polymarket_snapshot(ts: str, include_props: bool = False) -> list[dict]:
    now = datetime.now(timezone.utc)
    rows, offset, limit = [], 0, 50  # Gamma rejects limit > 50 with HTTP 406
    while True:
        events = get_json(f"{GAMMA_API}/events", {
            "tag_id": POLY_LOL_TAG_ID, "closed": "false", "active": "true",
            "limit": limit, "offset": offset,
        })
        for e in events:
            slug = e.get("slug") or ""
            # Match events are titled "LoL: A vs B (BO3) - League ..."; futures and
            # roster props ("LoL Offseason: ...", "LCK 2027 Season Winner") are not.
            is_match = bool(MATCH_TITLE_RE.match(e.get("title") or ""))
            if not (is_match or include_props):
                continue
            end = _parse_dt(e.get("endDate"))
            if end and now - end > POLY_STALE_AFTER:
                continue
            for m in e.get("markets", []):
                if m.get("closed") or not m.get("active"):
                    continue
                outcomes = _jlist(m.get("outcomes"))
                prices = [_f(p) for p in _jlist(m.get("outcomePrices"))]
                rows.append({
                    "ts": ts,
                    "venue": "polymarket",
                    "event": slug,
                    "event_title": e.get("title"),
                    "market": m.get("slug"),
                    "market_id": m.get("id"),
                    "title": m.get("question"),
                    "market_type": m.get("sportsMarketType"),
                    "outcomes": outcomes,
                    "prices": prices,          # mid/indicative price per outcome
                    "best_bid": _f(m.get("bestBid")),  # for outcomes[0]
                    "best_ask": _f(m.get("bestAsk")),
                    "last": _f(m.get("lastTradePrice")),
                    "volume": _f(m.get("volume")),
                    "liquidity": _f(m.get("liquidity")),
                    "start_time": m.get("gameStartTime") or e.get("startTime"),
                    "end_time": e.get("endDate"),
                    "accepting_orders": m.get("acceptingOrders"),
                })
        if len(events) < limit or offset >= 2000:  # safety cap
            break
        offset += limit
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="fetch and print counts, write nothing")
    ap.add_argument("--include-props", action="store_true",
                    help="also log non-match Polymarket LoL markets (futures, novelty)")
    args = ap.parse_args(argv)

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows, errors = [], 0
    for name, fn in (("kalshi", lambda: kalshi_snapshot(ts)),
                     ("polymarket", lambda: polymarket_snapshot(ts, args.include_props))):
        try:
            got = fn()
            rows.extend(got)
            print(f"{ts} {name}: {len(got)} markets")
        except Exception as e:  # one venue failing must not stop the other
            errors += 1
            print(f"{ts} {name}: ERROR {e}", file=sys.stderr)

    if not args.dry_run and rows:
        PRICES_DIR.mkdir(parents=True, exist_ok=True)
        out = PRICES_DIR / f"{ts[:10]}.jsonl"
        with open(out, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{ts} wrote {len(rows)} rows -> {out}")
    # Exit non-zero only if both venues failed.
    return 1 if errors == 2 else 0


if __name__ == "__main__":
    sys.exit(main())
