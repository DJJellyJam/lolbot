"""Checks the whole live path on the first real LoL match market of each venue (part M, B2). Read-only.

Run by lolbot.watch every 10 minutes until both stages are written for Kalshi and Polymarket US:
  stage 1  once a match starting within 48 h has both sides quoted: logger row, full book, start time
           (against Leaguepedia), team mapping, model price, cost, guards
  stage 2  from 12 h after that match's start: its all-series row, pick and shadow rows, result
Writes data/status/first_market.json and data/reports/FIRST_MARKET.md (PASS / FAIL per check); the weekly
summary repeats the note at its top. A failed stage 1 is tried again every run for 24 h, then stands.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lolbot import live as L
from lolbot.fsio import read_jsonl, write_json
from lolbot.season_report import MATCH_KINDS, VENUE, condense

ROOT = Path(__file__).resolve().parents[2]
LOG = {v: k for k, v in VENUE.items()} | {"kalshi": "kalshi"}  # venue names in the price log


def state_file() -> Path:
    return ROOT / "data" / "status" / "first_market.json"


def latest_rows(prices: Path, now: pd.Timestamp, minutes: int = 25) -> list[dict]:
    """Match rows of the newest snapshot, if it is recent."""
    f = prices / f"{now:%Y-%m-%d}.jsonl"
    if not f.exists():
        return []
    rows = [r for r in read_jsonl(f) if r.get("venue") in ("kalshi", "polymarket_us") and (r.get("series") if r["venue"] == "kalshi" else r.get("market_type")) in MATCH_KINDS]
    if not rows:
        return []
    ts = max(r["ts"] for r in rows)
    return [r for r in rows if r["ts"] == ts] if now - pd.Timestamp(ts) <= pd.Timedelta(minutes=minutes) else []


def stage1(venue: str, rows: list[dict], res: pd.DataFrame, sched: pd.DataFrame, now: pd.Timestamp, key) -> dict | None:
    """Checks on the first usable market of a venue; None when there is no such market yet.
    res: output of live.picks(log=False); key: Leaguepedia team name -> team key."""
    mine = []
    for r in rows:
        c = condense(r) if r["venue"] == LOG[venue] else None
        t = pd.to_datetime(c["start"], utc=True, errors="coerce") if c else pd.NaT
        if c and pd.notna(t) and pd.Timedelta(minutes=30) < t - now <= pd.Timedelta(hours=48) and L.usable(c["bid"] or np.nan, c["ask"] or np.nan):
            mine.append((r, c, t))
    if not mine:
        return None
    # one that reached the pick code if there is any: an unmapped team is reported, not chosen
    have = set(res["market"]) if len(res) else set()
    r, c, t = next((x for x in mine if x[1]["market"] in have), mine[0])
    out = []
    add = lambda n, ok, info="": out.append({"check": n, "ok": bool(ok), "info": str(info)})
    d = r.get("depth") or {}
    add("price logger wrote the market", True, f"{c['market']} at {r['ts']}, first seen {r.get('first_seen')}")
    lv = (len(d.get("yes_bids") or []), len(d.get("no_bids") or [])) if venue == "kalshi" else (len(d.get("bids") or []), len(d.get("asks") or []))
    best = (1 - d["no_bids"][0][0] if venue == "kalshi" else d["asks"][0][0]) if min(lv) else None
    add("full order book", min(lv) > 0, d.get("error") or f"{lv[0]} and {lv[1]} levels")
    add("best offer equals the quoted ask", best is not None and abs(best - c["ask"]) < 0.0101, f"book {best}, quote {c['ask']}")
    m = res[res["market"] == c["market"]] if len(res) else res
    names = sorted({x["market"] for x, *_ in mine} - have)
    add("teams mapped, match priced", len(m) > 0, "" if len(m) else "the market did not reach the pick code")
    add("at least 90% of usable markets reached the pick code (the rest: unknown team names, skipped)", len(names) <= 0.1 * len({x[1]["market"] for x in mine}), f"{len(mine) - len(names)} of {len(mine)}" + (f"; not: {names[:6]}" if names else ""))
    if len(m):
        x = m.iloc[0]
        s = sched[(sched["start"] - t).abs() <= pd.Timedelta(hours=12)]
        s = s[[{key(a), key(b)} == {x["team_key"], x["opp_key"]} for a, b in zip(s["Team1"], s["Team2"])]]
        off = (s["start"] - t).abs().min().total_seconds() / 60 if len(s) else None
        add("start time agrees with Leaguepedia (1 h)", off is not None and off <= 60, "match not on the schedule" if off is None else f"{off:.0f} min apart; {x['team']} - {x['vs']}, {x['league']}")
        add("model probability", 0.01 < x["p_model"] < 0.99, f"{x['p_model']} vs market {x['market_mid']}")
        from lolbot.backtest import kalshi_fee
        from lolbot.polyus import taker_fee
        ask = x["ask"] if x["outcome_index"] == 0 else 1 - x["bid"]
        want = ask + (float(kalshi_fee(np.array([ask]))[0]) if venue == "kalshi" else taker_fee(ask))
        add("cost = ask + fee", abs(want - x["yes_cost"]) < 2e-3, f"{x['yes_cost']} vs {want:.4f}")
        g = [k for k in ("opener", "reg_bo5", "busy_team", "stale_team", "bo2", "unconfirmed", "major") if m[k].any()]
        add("guards respected", not (g and m["pick"].any()), f"active: {g or 'none'}; pick: {bool(m['pick'].any())}; shadow: {bool(m['shadow'].any())}")
        add("Kalshi quoting is recorded", m["kalshi_live"].notna().all(), f"kalshi_live {x['kalshi_live']}, Kalshi mid {x['kalshi_mid']}")
    return {"market": c["market"], "event": c["event"], "start": t.isoformat(), "at": now.isoformat(timespec="seconds"), "checks": out,
            "shadow_expected": bool(len(m) and m["shadow"].any()), "pick_expected": bool(len(m) and m["pick"].any()), "pass": all(x["ok"] for x in out)}


def stage2(s1: dict, venue: str, now: pd.Timestamp, picks_running: pd.Timestamp) -> dict | None:
    t = pd.Timestamp(s1["start"])
    if now < t + pd.Timedelta(hours=12):
        return None
    mine = lambda n: [d for d in read_jsonl(L.PAPER / f"{n}.jsonl") if d.get("market") == s1["market"] or d.get("event") == s1["event"]]
    cons, done = [d for d in mine("considered") if d.get("kind") == "all_series"], mine("considered_settled")
    pk, sh = mine("picks"), mine("shadow_picks")
    out = []
    add = lambda n, ok, info="": out.append({"check": n, "ok": bool(ok), "info": str(info)})
    if t - pd.Timedelta(hours=6.5) < picks_running:
        add("pick logging", True, "not checked: the match was before the paper-pick task started (January 2)")
    else:
        add("all-series row 6 h before the start", len(cons) >= 1, f"{len(cons)} rows")
        add("result filled in", len(done) >= 1, f"won: {[d.get('won') for d in done]}")
        add("pick row logged", not s1["pick_expected"] or pk, f"{len(pk)} rows" + ("" if s1["pick_expected"] or pk else " (no edge at the check)"))
        add("shadow row logged", not s1["shadow_expected"] or sh, f"{len(sh)} rows" + ("" if s1["shadow_expected"] or sh else " (no major-league edge at the check)"))
        for d in pk + sh:
            add("order book on the pick", d.get("usd_1c") is not None, d.get("book_error") or f"${d.get('usd_1c')} within 1c")
    return {"at": now.isoformat(timespec="seconds"), "checks": out, "pass": all(x["ok"] for x in out)}


def note(st: dict) -> str:
    L_ = ["# First real LoL match market: does the whole path work?", ""]
    for v, n in (("kalshi", "Kalshi"), ("polyus", "Polymarket US")):
        s = st.get(v, {})
        if "stage1" not in s:
            L_ += [f"**{n}: no LoL match market with both sides quoted yet.**", ""]
            continue
        two = s.get("stage2")
        ok = s["stage1"]["pass"] and (two is None or two["pass"])
        L_ += [f"**{n}: {'PASS' if ok else 'FAIL'}{'' if two else ' so far (pick log and result are checked after the match)'}** ({s['stage1']['market']}, start {s['stage1']['start'][:16]} UTC)", ""]
        L_ += [f"- {'ok' if c['ok'] else '**FAIL**'}: {c['check']}{' – ' + c['info'] if c['info'] else ''}" for c in s["stage1"]["checks"] + (two["checks"] if two else [])] + [""]
    return "\n".join(L_)


def run(now: pd.Timestamp | None = None, prices: Path | None = None, picks_running=pd.Timestamp("2027-01-02 06:03", tz="UTC")) -> str:
    now = now or pd.Timestamp.now(tz="UTC")
    f = state_file()
    st = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    todo = [v for v in ("kalshi", "polyus") if "stage2" not in st.get(v, {})]
    if not todo:
        return "first market: done"
    before, rows = json.dumps(st, default=str), []
    need = [v for v in todo if "stage1" not in st.get(v, {}) or (not st[v]["stage1"]["pass"] and now - pd.Timestamp(st[v]["first_try"]) < pd.Timedelta(hours=24))]
    if need:
        rows = [r for r in latest_rows(prices or ROOT / "data" / "prices", now) if r["venue"] in {LOG[v] for v in need}]
    if rows:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = L.picks(0.5, 48, 100.0, log=False)
        res = res if "team_key" in res else pd.DataFrame()
        sched = pd.read_parquet(L.ROOT / "data" / "leaguepedia" / "schedule_recent.parquet")
        from lolbot.freshguard import bridge_names
        idx, names, cache = L.team_index(pd.read_parquet(L.PROC / "team_games.parquet", columns=["date", "team_key", "teamname", "league"]), now), bridge_names(), {}
        key = lambda n: cache.setdefault(n, names[n] if names.get(n) in idx else L.map_team(n, idx)[0]) if isinstance(n, str) else None
        for v in need:
            s1 = stage1(v, rows, res, sched, now, key)
            if s1:
                st[v] = {"first_try": st.get(v, {}).get("first_try", now.isoformat()), "stage1": s1}
    for v in todo:
        if "stage1" in st.get(v, {}):
            s2 = stage2(st[v]["stage1"], v, now, picks_running)
            if s2 and (s2["pass"] or now > pd.Timestamp(st[v]["stage1"]["start"]) + pd.Timedelta(hours=48)):  # results can be a day late
                st[v]["stage2"] = s2
    if json.dumps(st, default=str) != before:
        write_json(st, f, indent=1)
        r = ROOT / "data" / "reports"
        r.mkdir(parents=True, exist_ok=True)
        (r / "FIRST_MARKET.md").write_text(note(st), encoding="utf-8", newline="\n")
    return "first market: " + ", ".join(f"{v} " + ("waiting" if "stage1" not in st.get(v, {}) else ("PASS" if st[v]["stage1"]["pass"] and st[v].get("stage2", {"pass": True})["pass"] else "FAIL")) for v in ("kalshi", "polyus"))


if __name__ == "__main__":
    print(run())
    sys.exit(0)
