"""Snapshot Kalshi, Polymarket and Polymarket US League of Legends match prices.

Each run fetches the currently open LoL match markets from the three venues using
their public, read-only APIs (no account, no key) and appends one JSON line
per market to data/prices/YYYY-MM-DD.jsonl (UTC date). Schedule it every
10 minutes with Windows Task Scheduler (see scripts/run_price_logger.ps1).

Order-book depth:
  Kalshi        GET /markets/orderbooks?tickers=..  every level of every open match market, from
                the first run that sees it (100 markets per request; YES asks = 1 - NO bids)
  Polymarket US GET gateway.polymarket.us/v1/markets/{slug}/book  the same, one request per market
  Polymarket    GET clob.polymarket.com/book?token_id=  top DEPTH_LEVELS levels (outcome 0 token),
                only for markets starting within DEPTH_HOURS (not a venue the user can trade)

data/prices/market_index.json keeps, per Kalshi and Polymarket US match market, the time this logger
first saw it (first_seen) and first saw both sides quoted (first_two_sided); each row repeats them.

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

from lolbot.fsio import write_json

UA = {"User-Agent": "lolbot-research/0.1", "Accept": "application/json"}
ROOT = Path(__file__).resolve().parents[2]
PRICES_DIR = ROOT / "data" / "prices"

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"
# Match winner (KXLOLGAME), per-map winner (KXLOLMAP) and total maps (KXLOLTOTALMAPS).
KALSHI_SERIES = ["KXLOLGAME", "KXLOLMAP", "KXLOLTOTALMAPS"]
DEPTH_HOURS = 48
DEPTH_LEVELS = 10
DEPTH_PAUSE = 0.15  # seconds between order-book requests
CLOB_API = "https://clob.polymarket.com"
PMUS_API = "https://gateway.polymarket.us"
PMUS_LOL_SERIES_ID = 33

GAMMA_API = "https://gamma-api.polymarket.com"
POLY_LOL_TAG_ID = 65  # "league-of-legends"
# Skip events whose end date passed this long ago (stale listings that never closed).
POLY_STALE_AFTER = timedelta(days=2)
MATCH_TITLE_RE = re.compile(r"^LoL:\s.+\svs\.?\s.+", re.I)


_RULES_RE = re.compile(r"(?:wins|in) the (?P<league>.+?): (?P<a>.+?) vs\.? (?P<b>.+?) League of Legends match originally "
                       r"scheduled for (?P<when>[A-Z][a-z]{2} \d{1,2}, \d{4} at \d{1,2}:\d{2} [AP]M) (?P<tz>E[DS]T)")
_TOTAL_RE = re.compile(r"scheduled for (?P<when>[A-Z][a-z]{2} \d{1,2}, \d{4} at \d{1,2}:\d{2} [AP]M) (?P<tz>E[DS]T)")
OCCURRENCE_LAG_H = 3.85  # Kalshi's occurrence_datetime is this long after the actual start (2026 median)


def kalshi_start(m: dict) -> tuple[datetime | None, str]:
    """(scheduled start UTC, source) of a Kalshi LoL market. The rules text states it (right to
    within an hour on 86% of 2026 markets); occurrence_datetime is about the expected END, so it is
    only a fallback, minus the usual lag."""
    mm = _TOTAL_RE.search(m.get("rules_primary") or "")
    if mm:
        t = datetime.strptime(mm["when"], "%b %d, %Y at %I:%M %p") + timedelta(hours=4 if mm["tz"] == "EDT" else 5)
        return t.replace(tzinfo=timezone.utc), "rules"
    t = _parse_dt(m.get("occurrence_datetime") or m.get("expected_expiration_time"))
    return (t - timedelta(hours=OCCURRENCE_LAG_H), "estimated") if t else (None, "none")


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


def _soon(start: str | None) -> bool:
    """True when a market starts within DEPTH_HOURS (or started up to 6 h ago)."""
    t = _parse_dt(start)
    if t is None:
        return False
    h = (t - datetime.now(timezone.utc)).total_seconds() / 3600
    return -6 <= h <= DEPTH_HOURS


def _levels(xs, price_key=None, size_key=None):
    out = []
    for x in xs or []:
        if price_key:
            p, q = x.get(price_key), x.get(size_key)
            p = p.get("value") if isinstance(p, dict) else p
        else:
            p, q = x[0], x[1]
        out.append([_f(p), _f(q)])
    return out


def _side(xs, best_high: bool, **keys) -> list:
    lv = [x for x in _levels(xs, **keys) if x[0] is not None]
    return sorted(lv, key=lambda x: -x[0] if best_high else x[0])


def parse_kalshi_book(d: dict) -> dict:
    """Every level, best first. Prices in dollars, sizes in contracts."""
    ob = d.get("orderbook_fp") or d.get("orderbook") or {}
    return {"yes_bids": _side(ob.get("yes_dollars"), True), "no_bids": _side(ob.get("no_dollars"), True)}


def parse_polyus_book(d: dict) -> dict:
    """Every level of the long side, best first."""
    b = d.get("marketData") or {}
    k = {"price_key": "px", "size_key": "qty"}
    return {"bids": _side(b.get("bids"), True, **k), "asks": _side(b.get("offers"), False, **k), "state": b.get("state")}


def kalshi_books(tickers: list[str]) -> dict[str, dict]:
    """Full books of many markets, 100 per request; a failed request leaves an error, never a crash."""
    out = {}
    for i in range(0, len(tickers), 100):
        part = tickers[i:i + 100]
        try:
            time.sleep(DEPTH_PAUSE)
            url = f"{KALSHI_API}/markets/orderbooks?" + urllib.parse.urlencode([("tickers", x) for x in part])
            got = {b.get("ticker"): parse_kalshi_book(b) for b in get_json(url, retries=1).get("orderbooks", [])}
        except Exception as e:  # depth is optional
            got = {x: {"error": str(e)[:200]} for x in part}
        out.update({x: got.get(x, {"error": "not in the response"}) for x in part})
    return out


def update_index(rows: list[dict], index: dict, ts: str) -> dict:
    """Adds first_seen / first_two_sided to the index and to each Kalshi / Polymarket US match row."""
    for r in rows:
        if r["venue"] not in ("kalshi", "polymarket_us") or r.get("market_type") == "futures":
            continue
        bid, ask = (r.get("yes_bid"), r.get("yes_ask")) if r["venue"] == "kalshi" else (r.get("best_bid"), r.get("best_ask"))
        d = index.setdefault(f"{r['venue']}|{r['market']}", {"first_seen": ts, "first_two_sided": None})
        if d["first_two_sided"] is None and bid and ask and 0 < bid and ask < 1:
            d["first_two_sided"] = ts
        r["first_seen"], r["first_two_sided"] = d["first_seen"], d["first_two_sided"]
    return index


def kalshi_snapshot(ts: str) -> list[dict]:
    rows = []
    try:
        from lolbot.market_types import plan
        todo = plan(int(ts[14:16]))
    except Exception:  # the match markets matter most
        todo = [(s, False) for s in KALSHI_SERIES]
    for series, long in todo:
        try:
            if series not in KALSHI_SERIES:
                time.sleep(0.1)
            rows += _kalshi_series(series, long, ts)
        except Exception as e:
            if series in KALSHI_SERIES:
                raise
            print(f"{ts} kalshi {series}: ERROR {e}", file=sys.stderr)
    books = kalshi_books([r["market"] for r in rows])
    for r in rows:
        r["depth"] = books[r["market"]]
    return rows


def _kalshi_series(series: str, long: bool, ts: str) -> list[dict]:
    """Open markets of one series; long = tournament-long (marked as futures, never a match market)."""
    rows, cursor = [], None
    while True:
        params = {"series_ticker": series, "status": "open", "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        d = get_json(f"{KALSHI_API}/markets", params)
        for m in d.get("markets", []):
            start, how = kalshi_start(m)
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
                "start_time": start.isoformat() if start else None,
                "start_source": how,
                "occurrence": m.get("occurrence_datetime") or m.get("expected_expiration_time"),
                "close_time": m.get("close_time"),
                "status": m.get("status"),
            })
            rows[-1]["open_time"] = m.get("open_time")
            if long:
                rows[-1]["market_type"] = "futures"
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


def _clob_depth(token_id: str) -> dict | None:
    try:
        time.sleep(DEPTH_PAUSE)
        b = get_json(f"{CLOB_API}/book", {"token_id": token_id}, retries=1)
        bids = sorted(_levels(b.get("bids"), "price", "size"), key=lambda x: -(x[0] or 0))[:DEPTH_LEVELS]
        asks = sorted(_levels(b.get("asks"), "price", "size"), key=lambda x: (x[0] or 9))[:DEPTH_LEVELS]
        return {"token": token_id, "bids": bids, "asks": asks}
    except Exception as e:
        return {"error": str(e)[:200]}


def polymarket_us_snapshot(ts: str, include_props: bool = False) -> list[dict]:
    """Polymarket US (CFTC venue): open LoL events of series 33 and their markets."""
    try:
        from lolbot.market_types import polyus_series
        ids = polyus_series()
    except Exception:
        ids = [PMUS_LOL_SERIES_ID]
    return [r for i in ids for r in _polyus_series(i, ts, include_props)]


def _polyus_series(series_id: int, ts: str, include_props: bool) -> list[dict]:
    rows, offset = [], 0
    while True:
        d = get_json(f"{PMUS_API}/v1/events", {"seriesId": series_id, "closed": "false",
                                               "limit": 50, "offset": offset})
        events = d.get("events", []) if isinstance(d, dict) else []
        for e in events:
            for m in e.get("markets") or []:
                mt = m.get("sportsMarketType")
                if m.get("closed") or (mt == "futures" and not include_props):
                    continue
                sides = m.get("marketSides") or []
                lo = [x.get("description") for x in sides if x.get("long")]
                sh = [x.get("description") for x in sides if not x.get("long")]
                q = lambda k: (m.get(k) or {}).get("value") if isinstance(m.get(k), dict) else m.get(k)
                row = {
                    "ts": ts, "venue": "polymarket_us", "event": e.get("slug"),
                    "event_title": e.get("title"), "market": m.get("slug"), "market_id": m.get("id"),
                    "title": m.get("question"), "market_type": mt,
                    "outcome": lo[0] if lo else None, "opponent": sh[0] if sh else None,
                    "best_bid": _f(q("bestBidQuote")), "best_ask": _f(q("bestAskQuote")),
                    "volume": _f(m.get("volume")), "status": m.get("status"),
                    "start_time": m.get("gameStartTime") or e.get("startTime") or e.get("startDate"),
                }
                row["open_time"] = m.get("createdAt") or e.get("createdAt")
                row["fee_coefficient"] = _f(m.get("feeCoefficient"))
                if mt != "futures":  # every match market, whenever it starts
                    try:
                        time.sleep(DEPTH_PAUSE)
                        row["depth"] = parse_polyus_book(get_json(f"{PMUS_API}/v1/markets/{m.get('slug')}/book", retries=1))
                    except Exception as ex:
                        row["depth"] = {"error": str(ex)[:200]}
                rows.append(row)
        if len(events) < 50 or offset >= 5000:
            break
        offset += 50
    return rows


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
                toks = _jlist(m.get("clobTokenIds"))
                if is_match and toks and _soon(rows[-1]["start_time"]):
                    rows[-1]["depth"] = _clob_depth(toks[0])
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
    sources = (("kalshi", lambda: kalshi_snapshot(ts)),
               ("polymarket", lambda: polymarket_snapshot(ts, args.include_props)),
               ("polymarket_us", lambda: polymarket_us_snapshot(ts, args.include_props)))
    for name, fn in sources:
        try:
            got = fn()
            rows.extend(got)
            print(f"{ts} {name}: {len(got)} markets")
        except Exception as e:  # one venue failing must not stop the other
            errors += 1
            print(f"{ts} {name}: ERROR {e}", file=sys.stderr)

    if rows:
        ix = PRICES_DIR / "market_index.json"
        try:
            index = json.loads(ix.read_text(encoding="utf-8")) if ix.exists() else {}
            index = update_index(rows, index, ts)
            if not args.dry_run:
                write_json(index, ix)
        except Exception as e:  # the snapshot matters more than the index
            print(f"{ts} market index: ERROR {e}", file=sys.stderr)
    if not args.dry_run and rows:
        PRICES_DIR.mkdir(parents=True, exist_ok=True)
        out = PRICES_DIR / f"{ts[:10]}.jsonl"
        with open(out, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{ts} wrote {len(rows)} rows -> {out}")
    # Exit non-zero only if every venue failed.
    return 1 if errors == len(sources) else 0


if __name__ == "__main__":
    from lolbot.daily import online, wait_for_network
    from lolbot.runs import track
    if "--dry-run" in sys.argv:
        sys.exit(main())
    with track("price-logger"):
        # a laptop that has just woken has no network for a while
        wait_for_network(120, lambda: online(("api.elections.kalshi.com",)))
        sys.exit(main())
