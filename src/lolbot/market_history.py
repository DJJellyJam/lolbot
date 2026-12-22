"""Backfill historical LoL match prices from Kalshi and Polymarket (read-only).

Kalshi:     settled markets from /historical/markets (archive) and /markets?status=settled
            (recent), plus hourly candlesticks (yes bid/ask/last) for each market.
Polymarket: closed "A vs B" LoL events (tag 65), their moneyline markets, and
            15-minute price history (72h before start to 4h after) from
            data-api /v2/prices-history. Prices are mid/last, not bid/ask.

Output (data/markets/):
    kalshi_markets.parquet, kalshi_candles.parquet
    poly_markets.parquet,   poly_prices.parquet
Raw responses are cached per market in data/markets/cache/ so the backfill is
resumable: re-running only fetches what is missing.

Usage:
    python -m lolbot.market_history kalshi   [--series KXLOLGAME] [--limit N]
    python -m lolbot.market_history polymarket [--limit N]
    python -m lolbot.market_history build      # rebuild parquet from cache
"""
from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "markets"
CACHE = OUT / "cache"
UA = {"User-Agent": "lolbot-research/0.1", "Accept": "application/json"}
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
GAMMA = "https://gamma-api.polymarket.com"
PRICES_V2 = "https://data-api.polymarket.com/v2/prices-history"
MIN_INTERVAL = 0.25  # seconds between requests (~4 req/s)

_last = [0.0]


def get(url: str, params: dict | None = None, retries: int = 4):
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries + 1):
        wait = MIN_INTERVAL - (time.monotonic() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.monotonic()
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2 ** attempt * 2)
                continue
            raise RuntimeError(f"HTTP {e.code} for {url}: {e.read()[:200]!r}")
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as e:
            if attempt < retries:
                time.sleep(2 ** attempt * 2)
                continue
            raise RuntimeError(f"{e} for {url}")


def _ts(s: str | None) -> int | None:
    if not s:
        return None
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def _cache_path(kind: str, key: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in key)
    return CACHE / kind / f"{safe}.json"


# ----------------------------------------------------------------------------- Kalshi

def kalshi_list_markets(series: str) -> list[dict]:
    markets = []
    for path, extra in (("/historical/markets", {}), ("/markets", {"status": "settled"})):
        cursor = None
        while True:
            p = {"series_ticker": series, "limit": 1000, **extra}
            if cursor:
                p["cursor"] = cursor
            d = get(KALSHI + path, p) or {}
            ms = d.get("markets", [])
            for m in ms:
                m["_source"] = "historical" if path.startswith("/historical") else "live"
            markets.extend(ms)
            cursor = d.get("cursor")
            if not cursor or not ms:
                break
    # The archive and the live endpoint can overlap; keep one per ticker.
    seen, uniq = set(), []
    for m in markets:
        if m["ticker"] not in seen:
            seen.add(m["ticker"])
            uniq.append(m)
    return uniq


def kalshi_backfill(series: str, limit: int | None) -> None:
    (CACHE / "kalshi").mkdir(parents=True, exist_ok=True)
    markets = kalshi_list_markets(series)
    print(f"kalshi {series}: {len(markets)} settled markets listed")
    (CACHE / f"kalshi_markets_{series}.json").write_text(json.dumps(markets), encoding="utf-8")
    todo = [m for m in markets if not _cache_path("kalshi", m["ticker"]).exists()]
    if limit:
        todo = todo[:limit]
    print(f"kalshi {series}: fetching candles for {len(todo)} markets")
    for i, m in enumerate(todo, 1):
        start, end = _ts(m.get("open_time")), _ts(m.get("close_time"))
        if not start or not end:
            continue
        params = {"start_ts": start, "end_ts": end, "period_interval": 60}
        if m["_source"] == "historical":
            d = get(f"{KALSHI}/historical/markets/{m['ticker']}/candlesticks", params)
        else:
            d = get(f"{KALSHI}/series/{series}/markets/{m['ticker']}/candlesticks", params)
        _cache_path("kalshi", m["ticker"]).write_text(json.dumps(d or {}), encoding="utf-8")
        if i % 200 == 0:
            print(f"  {i}/{len(todo)}")


def _read_cache(path: Path):
    """Cached JSON, or None if missing / unreadable (e.g. being written right now)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _f(x):
    try:
        return None if x in (None, "") else float(x)
    except (TypeError, ValueError):
        return None


def kalshi_build() -> None:
    mrows, crows = [], []
    for f in sorted(CACHE.glob("kalshi_markets_*.json")):
        series = f.stem.replace("kalshi_markets_", "")
        for m in json.loads(f.read_text(encoding="utf-8")):
            mrows.append({
                "series": series, "ticker": m["ticker"], "event": m.get("event_ticker"),
                "team": m.get("yes_sub_title"), "opponent": m.get("no_sub_title"),
                "title": m.get("title"), "result": m.get("result"),
                "open_time": m.get("open_time"), "close_time": m.get("close_time"),
                "occurrence": m.get("occurrence_datetime") or m.get("expected_expiration_time"),
                "volume": _f(m.get("volume_fp")), "rules": m.get("rules_primary"),
            })
            cached = _read_cache(_cache_path("kalshi", m["ticker"]))
            for c in (cached or {}).get("candlesticks", []):
                bid, ask, px = c.get("yes_bid") or {}, c.get("yes_ask") or {}, c.get("price") or {}
                # Live candles use *_dollars / volume_fp; archived (/historical) ones use
                # close / volume. Accept both.
                close = lambda d: _f(d.get("close_dollars", d.get("close")))
                hi = lambda d: _f(d.get("high_dollars", d.get("high")))
                lo = lambda d: _f(d.get("low_dollars", d.get("low")))
                crows.append({
                    "ticker": m["ticker"], "ts": c.get("end_period_ts"),
                    "bid": close(bid), "ask": close(ask), "last": close(px),
                    # Traded price range within the candle (for limit-order fill checks).
                    "trade_high": hi(px), "trade_low": lo(px),
                    "volume": _f(c.get("volume_fp", c.get("volume"))),
                })
    if not mrows:
        print("kalshi: nothing cached yet")
        return
    mk = pd.DataFrame(mrows)
    for col in ("open_time", "close_time", "occurrence"):
        mk[col] = pd.to_datetime(mk[col], utc=True, errors="coerce")
    cd = pd.DataFrame(crows)
    if len(cd):
        cd["ts"] = pd.to_datetime(cd["ts"], unit="s", utc=True)
    OUT.mkdir(parents=True, exist_ok=True)
    mk.to_parquet(OUT / "kalshi_markets.parquet", index=False)
    cd.to_parquet(OUT / "kalshi_candles.parquet", index=False)
    print(f"kalshi: {len(mk)} markets, {len(cd)} hourly candles -> {OUT}")


def kalshi_minute_backfill(series: str = "KXLOLMAP", before_min: int = 60, after_min: int = 10) -> None:
    """1-minute candles around each matched per-map market's game: from `before_min`
    minutes before the OE game start to `after_min` after the game ended (covers the draft,
    which ends just before the game starts). Cached under cache/kalshi_minute/."""
    (CACHE / "kalshi_minute").mkdir(parents=True, exist_ok=True)
    src = {m["ticker"]: m.get("_source") for m in
           json.loads((CACHE / f"kalshi_markets_{series}.json").read_text(encoding="utf-8"))}
    mt = pd.read_parquet(OUT / "matched.parquet")
    mt = mt[(mt["venue"] == "kalshi_map") & mt["series_id"].notna() & ~mt["ambiguous"].fillna(True).astype(bool)]
    proc = ROOT / "data" / "processed"
    g = pd.read_parquet(proc / "games.parquet", columns=["series_id", "game", "date", "gamelength"])
    mt = mt.merge(g.rename(columns={"game": "game_num"}), on=["series_id", "game_num"], how="inner")
    todo = [r for r in mt.itertuples(index=False) if not _cache_path("kalshi_minute", r.market).exists()]
    print(f"kalshi minute {series}: {len(mt)} matched markets, {len(todo)} to fetch", flush=True)
    for i, r in enumerate(todo, 1):
        start = int((r.date - pd.Timedelta(minutes=before_min)).timestamp())
        end = int((r.date + pd.Timedelta(seconds=float(r.gamelength or 2400)) + pd.Timedelta(minutes=after_min)).timestamp())
        params = {"start_ts": start, "end_ts": end, "period_interval": 1}
        try:
            if src.get(r.market) == "historical":
                d = get(f"{KALSHI}/historical/markets/{r.market}/candlesticks", params)
            else:
                d = get(f"{KALSHI}/series/{series}/markets/{r.market}/candlesticks", params)
        except RuntimeError as e:
            print(f"  {r.market}: {e}", file=sys.stderr)
            continue
        _cache_path("kalshi_minute", r.market).write_text(json.dumps(d or {}), encoding="utf-8")
        if i % 500 == 0:
            print(f"  {i}/{len(todo)}", flush=True)


def kalshi_game_minute_backfill(before_h: float = 48, after_h: float = 2, all_markets: bool = False) -> None:
    """1-minute candles for KXLOLGAME (series winner) markets whose series also has a
    matched Polymarket US market, from `before_h` hours before the OE start to `after_h`
    after it (the same span as the Polymarket US history). For cross-venue tests (H19/H20).
    all_markets=True (part H follow-up): every matched KXLOLGAME market, for entry timing in
    January-June. Cached under cache/kalshi_game_minute/."""
    series = "KXLOLGAME"
    (CACHE / "kalshi_game_minute").mkdir(parents=True, exist_ok=True)
    src = {m["ticker"]: m.get("_source") for m in
           json.loads((CACHE / f"kalshi_markets_{series}.json").read_text(encoding="utf-8"))}
    mt = pd.read_parquet(OUT / "matched.parquet")
    mt = mt[mt["series_id"].notna() & ~mt["ambiguous"].fillna(True).astype(bool)]
    both = set(mt.loc[mt["venue"] == "polyus", "series_id"])
    k = mt[(mt["venue"] == "kalshi") & (mt["series_id"].isin(both) | all_markets)]
    todo = [r for r in k.itertuples(index=False) if not _cache_path("kalshi_game_minute", r.market).exists()]
    print(f"kalshi game minute: {len(k)} markets{'' if all_markets else ' on series Polymarket US also listed'}, {len(todo)} to fetch", flush=True)
    for i, r in enumerate(todo, 1):
        t0 = pd.Timestamp(r.oe_start)
        params = {"start_ts": int((t0 - pd.Timedelta(hours=before_h)).timestamp()),
                  "end_ts": int((t0 + pd.Timedelta(hours=after_h)).timestamp()), "period_interval": 1}
        try:
            if src.get(r.market) == "historical":
                d = get(f"{KALSHI}/historical/markets/{r.market}/candlesticks", params)
            else:
                d = get(f"{KALSHI}/series/{series}/markets/{r.market}/candlesticks", params)
        except RuntimeError as e:
            print(f"  {r.market}: {e}", file=sys.stderr)
            continue
        _cache_path("kalshi_game_minute", r.market).write_text(json.dumps(d or {}), encoding="utf-8")
        if i % 250 == 0:
            print(f"  {i}/{len(todo)}", flush=True)


def kalshi_minute_build(kind: str = "kalshi_minute", out: str = "kalshi_map_minute.parquet") -> None:
    rows = []
    for f in (CACHE / kind).glob("*.json"):
        d = _read_cache(f) or {}
        tk = f.stem
        for c in d.get("candlesticks", []):
            bid, ask, px = c.get("yes_bid") or {}, c.get("yes_ask") or {}, c.get("price") or {}
            close = lambda x: _f(x.get("close_dollars", x.get("close")))
            rows.append({"ticker": tk, "ts": c.get("end_period_ts"), "bid": close(bid), "ask": close(ask),
                         "last": close(px), "volume": _f(c.get("volume_fp", c.get("volume")))})
    cd = pd.DataFrame(rows)
    if len(cd):
        cd["ts"] = pd.to_datetime(cd["ts"], unit="s", utc=True)
        # archived candles quote cents as integers in some fields: normalise to dollars
        for col in ("bid", "ask", "last"):
            big = cd[col] > 1.0
            cd.loc[big, col] = cd.loc[big, col] / 100.0
    cd.to_parquet(OUT / out, index=False)
    print(f"kalshi minute: {len(cd):,} 1-min candles for {cd['ticker'].nunique() if len(cd) else 0} markets")


# ------------------------------------------------------------------------- Polymarket

VS_RE = re.compile(r"\svs\.?\s", re.I)


def _is_team_outcomes(m: dict) -> bool:
    try:
        outs = json.loads(m.get("outcomes") or "[]")
    except ValueError:
        return False
    return len(outs) == 2 and not {o.strip().lower() for o in outs} & {"yes", "no", "over", "under"}


def poly_list_markets(types: set[str] | None = None) -> list[dict]:
    """All closed LoL match-winner markets (or, with `types`, the markets of those
    sportsMarketTypes, e.g. child_moneyline, map_handicap, totals, kill_over_under_game).
    Gamma's offset paging stops at ~2000, so this walks /events/keyset (limit <= 50,
    cursor param `after_cursor`)."""
    out, cursor = [], None
    while True:
        p = {"tag_id": 65, "closed": "true", "limit": 50}
        if cursor:
            p["after_cursor"] = cursor
        d = get(f"{GAMMA}/events/keyset", p) or {}
        ev = d.get("events", [])
        for e in ev:
            title = e.get("title") or ""
            if not VS_RE.search(title):
                continue
            ms = e.get("markets", [])
            if types:
                winners = [m for m in ms if m.get("sportsMarketType") in types]
            else:
                winners = [m for m in ms if m.get("sportsMarketType") == "moneyline"]
                if not winners and len(ms) == 1 and _is_team_outcomes(ms[0]):
                    winners = ms  # older single-market events without sportsMarketType
            for m in winners:
                out.append({
                    "market_type": m.get("sportsMarketType"), "line": m.get("line"),
                    "group_title": m.get("groupItemTitle"),
                    "event_slug": e.get("slug"), "event_title": title,
                    "event_start": e.get("startTime") or e.get("startDate"),
                    "event_end": e.get("endDate"),
                    "market_id": m.get("id"), "slug": m.get("slug"),
                    "question": m.get("question"),
                    "game_start": m.get("gameStartTime"),
                    "outcomes": m.get("outcomes"), "outcome_prices": m.get("outcomePrices"),
                    "token_ids": m.get("clobTokenIds"), "volume": m.get("volume"),
                    "created": m.get("createdAt"), "closed_time": m.get("closedTime"),
                })
        cursor = d.get("next_cursor")
        if not cursor or not ev:
            break
    return out


def poly_backfill(limit: int | None, types: list[str] | None = None) -> None:
    """Price history for closed match-winner markets, or (types given) for other market
    types, listed in poly_markets_ext.json. Types are fetched in the order given."""
    (CACHE / "poly").mkdir(parents=True, exist_ok=True)
    markets = poly_list_markets(set(types) if types else None)
    if types:
        order = {t: i for i, t in enumerate(types)}
        markets.sort(key=lambda m: order.get(m["market_type"], 99))
        print(f"polymarket: {len(markets)} closed markets of types {types}")
        (CACHE / "poly_markets_ext.json").write_text(json.dumps(markets), encoding="utf-8")
    else:
        print(f"polymarket: {len(markets)} closed LoL moneyline markets listed")
        (CACHE / "poly_markets.json").write_text(json.dumps(markets), encoding="utf-8")
    todo = [m for m in markets if not _cache_path("poly", str(m["market_id"])).exists()]
    if types:
        # Never-traded markets have no price history worth fetching.
        todo = [m for m in todo if (_f(m.get("volume")) or 0) > 0]
    if limit:
        todo = todo[:limit]
    print(f"polymarket: fetching price history for {len(todo)} markets")
    # Prop / per-game markets only keep coarse (3h) history: 15-min requests come back empty.
    buckets = (None,) if types else (900, None)
    for i, m in enumerate(todo, 1):
        toks = json.loads(m["token_ids"] or "[]")
        if not toks:
            continue
        # v2 prices-history: start..end must span <= 15 days; bucket_seconds 300/900 work
        # (3600 returns nothing). Fetch 72h before scheduled start to 4h after, 15-min buckets.
        gs = _ts(m.get("game_start")) or _ts(m.get("event_end"))
        if not gs:
            continue
        created = _ts(m.get("created")) or (gs - 72 * 3600)
        start, end = max(created, gs - 72 * 3600), gs + 4 * 3600
        if start >= end:  # listed after its scheduled start (e.g. a later game's market)
            start = end - 24 * 3600
        # Older markets only keep coarse history: fall back to the API's own resolution.
        for bucket in buckets:
            points, cursor, seen = [], None, set()
            while len(seen) < 100:
                p = {"token_id": toks[0], "start": start, "end": end}
                if bucket:
                    p["bucket_seconds"] = bucket
                if cursor:
                    p["cursor"] = cursor
                try:
                    d = get(PRICES_V2, p) or {}
                except RuntimeError as e:  # one bad market must not stop the backfill
                    print(f"  skip market {m['market_id']}: {e}", file=sys.stderr, flush=True)
                    d = {}
                points.extend(d.get("data", []))
                cursor = (d.get("pagination") or {}).get("next_cursor")
                if not cursor or not d.get("data") or cursor in seen:
                    break
                seen.add(cursor)
            if any(pt.get("resolution_seconds") for pt in points):
                break
        _cache_path("poly", str(m["market_id"])).write_text(json.dumps(points), encoding="utf-8")
        if i % 200 == 0:
            print(f"  {i}/{len(todo)}")


def poly_build() -> None:
    for src, name in (("poly_markets.json", "poly"), ("poly_markets_ext.json", "poly_ext")):
        if (CACHE / src).exists():
            _poly_build(CACHE / src, name)
        elif name == "poly":
            print("polymarket: nothing cached yet")


def _poly_build(f: Path, name: str) -> None:
    markets = json.loads(f.read_text(encoding="utf-8"))
    mrows, prows = [], []
    for m in markets:
        outs = json.loads(m.get("outcomes") or "[]")
        final = [_f(x) for x in json.loads(m.get("outcome_prices") or "[]")]
        mrows.append({**{k: m.get(k) for k in ("market_type", "line", "group_title", "question",
                                                "event_slug", "event_title", "event_start",
                                                "event_end", "market_id", "slug", "game_start",
                                                "created", "closed_time")},
                      "team_0": outs[0] if outs else None, "team_1": outs[1] if len(outs) > 1 else None,
                      "final_0": final[0] if final else None, "volume": _f(m.get("volume"))})
        cached = _read_cache(_cache_path("poly", str(m["market_id"])))
        if cached:
            for pt in cached:
                if not pt.get("resolution_seconds"):
                    continue  # resolution 0 = settlement value, not a tradable price
                prows.append({"market_id": m["market_id"], "ts": pt.get("timestamp"),
                              "price_0": _f(pt.get("price")),
                              "resolution_s": pt.get("resolution_seconds")})
    mk = pd.DataFrame(mrows)
    for col in ("event_start", "event_end", "game_start", "created", "closed_time"):
        mk[col] = pd.to_datetime(mk[col], utc=True, errors="coerce", format="mixed")
    pr = pd.DataFrame(prows)
    if len(pr):
        pr["ts"] = pd.to_datetime(pr["ts"], unit="s", utc=True)
    mk["line"] = pd.to_numeric(mk["line"], errors="coerce")
    OUT.mkdir(parents=True, exist_ok=True)
    mk.to_parquet(OUT / f"{name}_markets.parquet", index=False)
    pr.to_parquet(OUT / f"{name}_prices.parquet", index=False)
    print(f"{name}: {len(mk)} markets, {len(pr)} price points -> {OUT}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["kalshi", "polymarket", "build", "kalshi-minute", "kalshi-game-minute"])
    ap.add_argument("--series", default="KXLOLGAME")
    ap.add_argument("--limit", type=int, default=None, help="max markets to fetch this run")
    ap.add_argument("--all-kalshi", action="store_true", help="kalshi-game-minute: every matched market")
    ap.add_argument("--types", default=None,
                    help="Polymarket sportsMarketTypes to fetch instead of match winners, comma "
                         "separated, e.g. child_moneyline,map_handicap,totals,kill_over_under_game")
    a = ap.parse_args(argv)
    if a.what == "kalshi-game-minute":
        kalshi_game_minute_backfill(all_markets=a.all_kalshi)
        kalshi_minute_build("kalshi_game_minute", "kalshi_game_minute.parquet")
    elif a.what == "kalshi-minute":
        kalshi_minute_backfill()
        kalshi_minute_build()
    elif a.what == "kalshi":
        kalshi_backfill(a.series, a.limit)
        kalshi_build()
    elif a.what == "polymarket":
        poly_backfill(a.limit, a.types.split(",") if a.types else None)
        poly_build()
    else:
        kalshi_build()
        poly_build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
