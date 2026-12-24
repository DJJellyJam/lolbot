"""Which TYPES of LoL markets do Kalshi and Polymarket US list? Daily check; read-only, no model and no picks.

A Kalshi type is a market series (KXLOLKILLS, ...); a Polymarket US type is its `sportsMarketType`. State in data/status/market_types.json:
when each type was first listed and first had an open market. The first scan is the baseline. After it an alert is raised when
  - a type is listed that wasn't there before, or
  - a type that had no open market since the baseline gets its first one.
Player kills, deaths, assists, KDA and team kills are marked IMPORTANT. Alerts go to data/reports/NEW_MARKET_TYPES.md, to the top of the
weekly summary and, for 7 days, to ERRORS.txt.

The price logger reads the series to follow from the same file (`plan`), so a new type is logged from the first scan that sees it.

    python -m lolbot.market_types          # scan now
"""
from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from lolbot.fsio import write_json
from lolbot.price_logger import KALSHI_API, KALSHI_SERIES, PMUS_API, PMUS_LOL_SERIES_ID, get_json

ROOT = Path(__file__).resolve().parents[2]
LOL = re.compile(r"league of legends|\blol\b|KXLOL|LEAGUEOFLEGENDS|KXLEAGUEWORLDS|KXWORLDSMVP|KXCHOVY", re.I)
OTHER = re.compile(r"cs2|csgo|counter.?strike|dota|valorant|\bvct\b|call of duty|warzone|\bcod|rocket league|overwatch|rainbow|mobile legends|honor of kings|chess|teamfight|starcraft|pubg", re.I)
PROPS = re.compile(r"kill|death|assist|\bkda\b|player|fantasy", re.I)                      # player or team statistics
LONG = re.compile(r"^KXLOL$|QUALIF|AWARD|MVP|TOUR|MPC|MBC|REGION|1STTIME|WORLDS|EWC|LEAGUE|CHOVY|TEEMO|UNIQUE", re.I)  # tournament-long: once an hour is enough
ALERT_DAYS = 7


def state_file(root: Path | None = None) -> Path:
    return (root or ROOT) / "data" / "status" / "market_types.json"


def note_file(root: Path | None = None) -> Path:
    return (root or ROOT) / "data" / "reports" / "NEW_MARKET_TYPES.md"


def load(root: Path | None = None) -> dict:
    f = state_file(root)
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except ValueError:
        return {}


def is_lol(s: dict) -> bool:
    """A Kalshi series about League of Legends; an e-sports player-statistics series that names no other game counts too."""
    txt = " ".join(str(s.get(k)) for k in ("ticker", "title", "tags"))
    return bool(LOL.search(txt)) or ("Esports" in (s.get("tags") or []) and bool(PROPS.search(txt)) and not OTHER.search(txt))


def kalshi_types() -> dict[str, dict]:
    out = {}
    for s in get_json(f"{KALSHI_API}/series", {"category": "Sports"}).get("series") or []:
        if not is_lol(s):
            continue
        time.sleep(0.1)
        m = get_json(f"{KALSHI_API}/markets", {"series_ticker": s["ticker"], "status": "open", "limit": 1000}).get("markets", [])
        out[f"kalshi|{s['ticker']}"] = {"title": s.get("title"), "open": len(m), "example": m[0].get("title") if m else None}
    return out


def polyus_types() -> tuple[dict[str, dict], list[int]]:
    ids = {PMUS_LOL_SERIES_ID} | {int(s["id"]) for s in get_json(f"{PMUS_API}/v1/series", {"limit": 500}).get("series", [])
                                  if LOL.search(f"{s.get('title')} {str(s.get('slug')).replace('-', ' ')}")}
    out = {}
    for i in sorted(ids):
        for off in range(0, 5000, 50):
            ev = get_json(f"{PMUS_API}/v1/events", {"seriesId": i, "closed": "false", "limit": 50, "offset": off}).get("events", [])
            for e in ev:
                for m in e.get("markets") or []:
                    if m.get("closed"):
                        continue
                    k = f"polyus|{m.get('sportsMarketType')}"
                    # a statistics market filed under a general type is a type of its own
                    if (w := PROPS.search(str(m.get("question")))) and not PROPS.search(k):
                        k += f" ({w.group(0).lower()})"
                    d = out.setdefault(k, {"title": m.get("sportsMarketType"), "open": 0, "example": m.get("question")})
                    d["open"] += 1
            if len(ev) < 50:
                break
    return out, sorted(ids)


def update(state: dict, seen: dict[str, dict], venues: set[str], ts: str) -> list[dict]:
    """Merges a scan into the state; returns the new alerts. A venue that couldn't be read is left alone; a venue's first scan is its baseline."""
    types, alerts = state.setdefault("types", {}), []
    base = state.setdefault("baseline", {})
    for v in venues:
        first = v not in base
        base.setdefault(v, ts)
        for k, d in {k: d for k, d in seen.items() if k.startswith(v + "|")}.items():
            t = types.get(k)
            why = "new type" if t is None else None
            if t is None:
                t = types[k] = {"first_listed": ts, "first_open": None}
            if d["open"] and not t["first_open"]:
                t["first_open"] = ts
                why = why or "first open market of a known type"
            t.update(title=d["title"], open=d["open"], example=d["example"] or t.get("example"))
            if why and not first:
                alerts.append({"ts": ts, "type": k, "why": why, "title": d["title"], "open": d["open"], "example": d["example"],
                               "important": bool(PROPS.search(f"{k} {d['title']} {d['example']}"))})
        for k, t in types.items():
            if k.startswith(v + "|") and k not in seen:
                t["open"] = 0
    state["alerts"] = [*state.get("alerts", []), *alerts]
    state["scanned"] = ts
    return alerts


def line(a: dict) -> str:
    return (f"{'IMPORTANT: ' if a['important'] else ''}{a['type'].replace('|', ' ')}: {a['why']}, {a['ts'][:10]}, {a['open']} open"
            + (f" (\"{a['example']}\")" if a.get("example") else f" (\"{a['title']}\")"))


def recent(root: Path | None = None, now: datetime | None = None) -> list[dict]:
    lim = (now or datetime.now(timezone.utc)) - timedelta(days=ALERT_DAYS)
    a = [x for x in load(root).get("alerts", []) if datetime.fromisoformat(x["ts"].replace("Z", "+00:00")) >= lim]
    return sorted(a, key=lambda x: not x["important"])


def plan(minute: int, root: Path | None = None) -> list[tuple[str, bool]]:
    """Kalshi series for one run of the price logger: (series, tournament-long). The three match series and every match type with an open
    market each run; the rest on the first run of each hour."""
    out = [(s, False) for s in KALSHI_SERIES]
    for k, t in load(root).get("types", {}).items():
        v, s = k.split("|", 1)
        if v == "kalshi" and s not in KALSHI_SERIES:
            long = bool(LONG.search(s)) and not PROPS.search(f"{s} {t.get('title')}")
            if minute < 10 or (t.get("open") and not long):
                out.append((s, long))
    return out


def polyus_series(root: Path | None = None) -> list[int]:
    return load(root).get("polyus_series") or [PMUS_LOL_SERIES_ID]


def check(root: Path | None = None) -> dict:
    """For the daily update."""
    s, a = load(root), recent(root)
    old = not s.get("scanned") or datetime.now(timezone.utc) - datetime.fromisoformat(s["scanned"].replace("Z", "+00:00")) > timedelta(hours=30)
    return {"check": "LoL market types", "value": "last scan " + str(s.get("scanned")) if old else f"{len(s['types'])} known, {len(a)} new in {ALERT_DAYS} days",
            "ok": not a and not old, "level": "warn", "note": "; ".join(line(x) for x in a[:6])}


def main() -> int:
    ts = f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"
    state, seen, ok = load(), {}, set()
    for v, fn in (("kalshi", kalshi_types), ("polyus", polyus_types)):
        try:
            got = fn()
            if v == "polyus":
                got, state["polyus_series"] = got
            if v == "kalshi" and "kalshi|KXLOLGAME" not in got:
                raise ValueError("KXLOLGAME isn't in the series list; scan ignored")
            seen.update(got)
            ok.add(v)
        except Exception as e:  # one venue failing must not stop the other
            print(f"{v}: ERROR {e}", file=sys.stderr)
    new = update(state, seen, ok, ts)
    write_json(state, state_file(), indent=1)
    if state["alerts"]:
        note_file().parent.mkdir(parents=True, exist_ok=True)
        note_file().write_text("# New LoL market types\n\n" + "\n".join(f"- {line(a)}" for a in reversed(state["alerts"])) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(state['types'])} types, open: {({k: t['open'] for k, t in state['types'].items() if t['open']})}; new: {[line(a) for a in new]}")
    return 0 if ok == {"kalshi", "polyus"} else 1


if __name__ == "__main__":
    sys.exit(main())
