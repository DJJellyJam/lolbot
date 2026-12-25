"""Daily data update (read-only; never trades). Windows Task Scheduler runs it via
scripts/update_daily.ps1 (task "lolbot-daily-update").

Before the first step it waits for the network (a woken laptop has none for a while), and steps that
download are retried with growing pauses. An update that still failed, or was killed (sleep, shutdown),
is run again by lolbot.watch (task "lolbot-update-watch"). --quick is the short version the watcher
runs when a match has just finished: scoreboards -> bridge rows -> processed tables -> ratings.

Each step runs as its own process, so one failure never stops the rest. Every run writes:
  logs/daily/YYYY-MM-DD.log   full output of every step
  logs/daily_runs.log         one line per step: time, step, exit code, seconds
  data/status/last_run.json   step results and freshness checks (machine-readable)
  data/status/update_state.json   running / ok / failed / offline, so a killed run is noticed
  logs/ERRORS.txt             written when a step failed or data is stale, with what to do;
                              deleted after a clean run

Steps: Oracle's Elixir (Drive API, then public link) -> Leaguepedia recent scoreboards ->
bridge rows -> processed tables -> ratings -> features -> patch features -> Leaguepedia
roster moves and schedule -> team identity -> Polymarket US history -> paper picks ->
settle paper picks.

    python -m lolbot.daily            # full run
    python -m lolbot.daily --quick    # only what a newly finished match needs
    python -m lolbot.daily --checks   # freshness checks only
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from lolbot.fsio import write_json

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
STATUS = ROOT / "data" / "status"
ERRORS = LOGS / "ERRORS.txt"
PY = sys.executable

# Freshness limits during the season (hours). Off-season gaps are reported as info only.
OE_STALE_H = 72          # newest OE game older than this while Leaguepedia shows newer games
DATA_STALE_H = 36        # newest game in processed tables (OE + bridge) behind Leaguepedia
PRICES_STALE_H = 1       # newest price snapshot, once the logger has started
PRICE_LOGGER_START = "2026-12-23"

STATE = STATUS / "update_state.json"
NET_HOSTS = ("www.googleapis.com", "lol.fandom.com")   # what the critical downloads need
NET_WAIT_S = 1800                 # wait this long for the network before giving up
RETRY_WAITS_S = (30, 120, 300)    # pauses before the 2nd, 3rd and 4th try of a download step
NETWORK_STEPS = ("OE download", "Leaguepedia scoreboards", "Leaguepedia roster", "Leaguepedia schedule",
                 "Leaguepedia season", "Polymarket US history")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def online(hosts=NET_HOSTS, timeout: float = 5) -> bool:
    """Name lookup and a connection to every host the downloads need."""
    for h in hosts:
        try:
            socket.create_connection((h, 443), timeout=timeout).close()
        except OSError:  # includes getaddrinfo failures
            return False
    return True


def wait_for_network(max_wait: float = NET_WAIT_S, check=online, sleep=time.sleep, clock=time.time) -> bool:
    """True once the network works; False after max_wait seconds without it."""
    t0, pause = clock(), 5.0
    while not check():
        if clock() - t0 >= max_wait:
            return False
        sleep(pause)
        pause = min(pause * 1.5, 60)
    return True


@contextmanager
def update_lock():
    """Yields True when no other update runs. Windows drops the lock if the process is killed."""
    import msvcrt
    STATUS.mkdir(parents=True, exist_ok=True)
    f = open(STATUS / "update.lock", "a+")
    try:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    finally:
        f.close()


def read_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def set_state(kind: str, **kw) -> None:
    s = read_state()
    s[kind] = {**s.get(kind, {}), **kw}
    write_json(s, STATE, indent=1)


def run_retry(name: str, args: list[str], log, waits=RETRY_WAITS_S, step=None, wait_net=wait_for_network,
              sleep=time.sleep) -> dict:
    """run_step, tried again after each pause while a download step fails."""
    step = step or run_step
    res = step(name, args, log)
    if not name.startswith(NETWORK_STEPS):
        return res
    for i, w in enumerate(waits, 2):
        if res["exit"] == 0:
            break
        log.write(f"  {name} failed; try {i} of {len(waits) + 1} in {w}s\n")
        log.flush()
        sleep(w)
        wait_net()
        res = {**step(name, args, log), "tries": i}
    return res


def quick_steps(now: datetime) -> list[tuple[str, list[str], bool]]:
    since = (now - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    return [("Leaguepedia scoreboards", ["lolbot.lp_bridge", "fetch", "--since", since], True),
            ("Leaguepedia bridge rows", ["lolbot.lp_bridge", "rows"], True),
            ("processed tables", ["lolbot.data"], True),
            ("hybrid ratings", ["lolbot.ratings", "--no-tune"], True),  # the patch input of the next match needs the new games' ratings
            ("line-up tables (shadow)", ["lolbot.lineup_guess"], False)]


def run_step(name: str, args: list[str], log, timeout: int = 3600) -> dict:
    t0 = time.time()
    log.write(f"\n===== {_now():%Y-%m-%d %H:%M:%S}Z  {name}: {' '.join(args)}\n")
    log.flush()
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8")
    try:
        p = subprocess.run([PY, "-W", "ignore", "-m", *args], cwd=ROOT, env=env, stdout=log,
                           stderr=subprocess.STDOUT, timeout=timeout)
        code = p.returncode
    except subprocess.TimeoutExpired:
        code = -9
        log.write(f"TIMEOUT after {timeout}s\n")
    res = {"step": name, "exit": code, "seconds": round(time.time() - t0)}
    with open(LOGS / "daily_runs.log", "a", encoding="utf-8") as f:
        f.write(f"{_now():%Y-%m-%dT%H:%M:%SZ}  {name:<30} exit {code:>3}  {res['seconds']}s\n")
    return res


def steps(now: datetime) -> list[tuple[str, list[str], bool]]:
    """(name, module args, critical). Non-critical failures are warnings."""
    y = now.year
    # In January the new year's OE file may not exist yet (OE starts it after the first
    # games): its download is a warning there, not a critical failure.
    new_year_optional = now.month == 1
    season_y = y + 1 if now.month == 12 else y
    since = (now - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    roster_since = (now - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    return [
        *([("OE download " + str(y - 1), ["lolbot.oracles_elixir", str(y - 1)], True),
           ("OE download " + str(y), ["lolbot.oracles_elixir", str(y)], False)] if new_year_optional
          else [("OE download " + str(y), ["lolbot.oracles_elixir", str(y)], True)]),
        ("Leaguepedia scoreboards", ["lolbot.lp_bridge", "fetch", "--since", since], True),
        ("Leaguepedia bridge rows", ["lolbot.lp_bridge", "rows"], True),
        ("processed tables", ["lolbot.data"], True),
        ("hybrid ratings", ["lolbot.ratings", "--no-tune"], True),
        ("features", ["lolbot.features"], True),
        ("patch features", ["lolbot.extra_features", "patch"], True),
        ("model B features", ["lolbot.bmodel", "build"], True),
        ("line-up tables (shadow)", ["lolbot.lineup_guess"], False),
        ("Leaguepedia roster moves", ["lolbot.leaguepedia", "rosterchanges", "--since", roster_since], False),
        ("Leaguepedia schedule", ["lolbot.leaguepedia", "recent"], False),
        # Next season's tournaments and rosters (team identity for rebuilt rosters), weekly.
        *([("Leaguepedia season " + str(season_y), ["lolbot.leaguepedia", "season", "--year", str(season_y)], False)]
          if _older_than(ROOT / "data" / "leaguepedia" / f"tournaments_{season_y}.parquet", 6 * 24) else []),
        # New schedules (LCK Cup, LPL, LCS): are the competitions and teams known? Read in logs/daily/.
        *([("next schedules: names", ["lolbot.lp_bridge", "names", "--since", f"{now:%Y-%m-%d}", "--until", f"{now + pd.Timedelta(days=45):%Y-%m-%d}"], False)]
          if now.weekday() in (0, 3) and now.month in (12, 1, 2) else []),
        ("team identity", ["lolbot.identity"], False),
        ("Polymarket US history", ["lolbot.polyus", "fetch"], False),
        ("LoL market types", ["lolbot.market_types"], False),
        # Paper picks run hourly in their own task (lolbot-paper-picks, 5.5-6.5 h window).
        ("settle paper picks", ["lolbot.live", "settle"], False),
        # Condense and gzip finished price files; the summary of the season on Mondays (from January 4, 2027).
        ("price log housekeeping", ["lolbot.season_report", "--compact"], False),
        ("player lines: grade", ["lolbot.prop_lines", "grade"], False),  # side project; only lines the user typed in
        ("backup to the USB drive", ["lolbot.backup", "run"], False),  # does nothing until the user has set it up
        *([("weekly summary", ["lolbot.season_report"], False)] if now.astimezone().weekday() == 0 and now.year >= 2027 else []),
    ]


def _older_than(path: Path, hours: float) -> bool:
    return not path.exists() or (time.time() - path.stat().st_mtime) > hours * 3600


def _age_h(ts) -> float | None:
    if ts is None or pd.isna(ts):
        return None
    return (pd.Timestamp(_now()) - pd.Timestamp(ts)).total_seconds() / 3600


def freshness() -> list[dict]:
    """Checks: newest OE game, newest game after the bridge, newest Leaguepedia game,
    newest price snapshot. Each: name, value, ok, level (error / warn / info), note."""
    out = []
    lp_last = None
    try:
        # Newest Leaguepedia game in a competition OE covers (shows, cups and lower divisions
        # that OE never has would otherwise make the data look stale between seasons).
        from lolbot.lp_bridge import _league_token, league_map
        g = pd.read_parquet(ROOT / "data" / "leaguepedia" / "sb_games.parquet", columns=["DateTime_UTC", "OverviewPage"])
        mf = ROOT / "data" / "leaguepedia" / "bridge_maps.json"
        lm = league_map(json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {})
        g = g[g["OverviewPage"].map(_league_token).isin(set(lm))]
        lp_last = g["DateTime_UTC"].max() if len(g) else None
    except Exception as e:
        out.append({"check": "Leaguepedia scoreboards", "ok": False, "level": "warn", "note": str(e)[:200]})
    try:
        oe = pd.read_parquet(ROOT / "data" / "processed" / "games.parquet", columns=["gameid", "date"])
        is_lp = oe["gameid"].astype(str).str.startswith("lp:")
        oe_last, all_last = oe.loc[~is_lp, "date"].max(), oe["date"].max()
        season = lp_last is not None and _age_h(lp_last) is not None and _age_h(lp_last) < 7 * 24
        a = _age_h(oe_last)
        behind_oe = (lp_last - oe_last).total_seconds() / 3600 if lp_last is not None else None
        out.append({"check": "newest OE game", "value": str(oe_last), "age_h": round(a or 0, 1),
                    "ok": not (season and behind_oe is not None and behind_oe > OE_STALE_H),
                    "level": "warn" if season else "info",
                    "note": f"Leaguepedia is {behind_oe:.0f} h ahead of OE" if behind_oe else ""})
        behind = (lp_last - all_last).total_seconds() / 3600 if lp_last is not None else None
        out.append({"check": "newest game in model data (OE + bridge)", "value": str(all_last),
                    "bridge_games": int(oe.loc[is_lp, "gameid"].nunique()),
                    "ok": not (season and behind is not None and behind > DATA_STALE_H),
                    "level": "error" if season else "info",
                    "note": (f"{behind:.0f} h behind Leaguepedia; live predictions degrade about 0.008 log "
                             "loss per missing day" if behind and behind > DATA_STALE_H else "")})
    except Exception as e:
        out.append({"check": "processed tables", "ok": False, "level": "error", "note": str(e)[:200]})
    if _now() >= datetime.fromisoformat(PRICE_LOGGER_START).replace(tzinfo=timezone.utc):
        files = sorted((ROOT / "data" / "prices").glob("*.jsonl"))
        last = None
        if files:
            with open(files[-1], "rb") as f:
                f.seek(max(0, f.seek(0, 2) - 20000))
                tail = f.read().decode("utf-8", "replace").strip().splitlines()
            for line in reversed(tail):
                try:
                    last = pd.Timestamp(json.loads(line)["ts"])
                    break
                except (ValueError, KeyError):
                    continue
        a = _age_h(last)
        out.append({"check": "newest price snapshot", "value": str(last), "age_h": a and round(a, 2),
                    "ok": a is not None and a <= PRICES_STALE_H, "level": "error",
                    "note": "" if a is not None and a <= PRICES_STALE_H else
                    "price logger not writing: check Task Scheduler task lolbot-price-logger and logs/price_logger.log"})
    try:
        from lolbot.input_check import newest_ok, rolling
        from lolbot.freeze import check as frozen
        out += [frozen(), newest_ok()]
        odd = rolling()
        out.append({"check": "inputs of the last 200 predictions", "value": f"{len(odd)} unlike the backtest", "ok": not odd, "level": "warn", "note": "; ".join(odd[:6])})
    except Exception as e:
        out.append({"check": "freeze and input checks", "ok": False, "level": "warn", "note": repr(e)[:200]})
    from lolbot.team_ids import open_cases
    sep = open_cases()
    out.append({"check": "teams listed twice by OE", "value": f"{len(sep)} left separate for you to decide", "ok": True, "level": "info", "note": "; ".join(sep)})
    from lolbot.backup import check as backup
    out.append(backup())
    from lolbot.market_types import check as market_types
    out.append(market_types())
    from lolbot.runs import missed
    for task, m in missed(24).items():
        if m["expected"]:
            g = sum(x["minutes"] for x in m["gaps"])
            out.append({"check": f"runs of {task}, last 24 h", "value": f"{m['done']} of about {m['expected']}, {m['failed']} failed",
                        "ok": not m["gaps"] and not m["failed"], "level": "warn",
                        "note": f"{g} min without a run in {len(m['gaps'])} gaps (`python -m lolbot.runs`); keep the laptop plugged in" if m["gaps"] else ""})
    return out


HELP = {
    "OE download": "Oracle's Elixir: if the log says 'not signed in' or 'expired', run "
                   "`python -m lolbot.gdrive login` (docs/automation_setup.md). 'Quota exceeded' on both "
                   "routes clears within a day; the Leaguepedia bridge covers the gap.",
    "Leaguepedia": "Leaguepedia: rate limits clear within an hour; a bot password (docs/automation_setup.md) "
                   "raises the limits.",
}


def write_status(results: list[dict], checks: list[dict], crit: set[str]) -> int:
    STATUS.mkdir(parents=True, exist_ok=True)
    failed = [r for r in results if r["exit"] != 0]
    bad = [c for c in checks if not c["ok"] and c["level"] in ("error", "warn")]
    from lolbot.input_check import recent
    from lolbot.alerts import recent as live_errors
    alarms = recent() + live_errors()  # matches the live picks skipped in the last 48 hours because an input looked wrong
    status = {"run_at": f"{_now():%Y-%m-%dT%H:%M:%SZ}", "steps": results, "checks": checks,
              "failed_steps": [r["step"] for r in failed], "stale": [c["check"] for c in bad]}
    (STATUS / "last_run.json").write_text(json.dumps(status, indent=1, default=str), encoding="utf-8")
    if failed or bad or alarms:
        lines = [f"lolbot daily update {status['run_at']}: PROBLEMS", ""]
        for r in failed:
            lvl = "ERROR" if r["step"] in crit else "WARNING"
            lines.append(f"{lvl}: step '{r['step']}' exited {r['exit']} (full output in logs/daily/)")
            for k, v in HELP.items():
                if r["step"].startswith(k):
                    lines.append(f"    {v}")
        for c in bad:
            lines.append(f"{c['level'].upper()}: {c['check']} = {c.get('value')} {c.get('note', '')}")
        lines += alarms
        ERRORS.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return 1
    ERRORS.unlink(missing_ok=True)
    print(f"daily update OK at {status['run_at']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checks", action="store_true", help="freshness checks only")
    ap.add_argument("--quick", action="store_true", help="only scoreboards, bridge rows and processed tables")
    ap.add_argument("--skip", nargs="*", default=[], help="step names to skip (prefix match)")
    a = ap.parse_args(argv)
    (LOGS / "daily").mkdir(parents=True, exist_ok=True)
    if a.checks:
        return write_status([], freshness(), set())
    kind = "quick" if a.quick else "full"
    with update_lock() as mine:
        if not mine:
            print("another update is running; nothing to do")
            return 0
        now = _now()
        set_state(kind, state="running", started=f"{now:%Y-%m-%dT%H:%M:%SZ}", pid=os.getpid(), finished=None)
        code = 1
        try:
            code = _update(kind, now, a.skip)
        finally:  # a kill (shutdown) skips this: the state stays "running" and the watcher sees it
            if read_state().get(kind, {}).get("state") == "running":
                set_state(kind, state="ok" if code == 0 else "failed")
            set_state(kind, finished=f"{_now():%Y-%m-%dT%H:%M:%SZ}")
        return code


def _update(kind: str, now: datetime, skip: list[str]) -> int:
    """0 when every critical step worked (data that is stale or a side step that failed is reported in
    ERRORS.txt, but running the update again would not help)."""
    if not wait_for_network():
        set_state(kind, state="offline")
        ERRORS.write_text(f"lolbot {kind} update {now:%Y-%m-%dT%H:%M:%SZ}: ERROR: no network for {NET_WAIT_S // 60} minutes. "
                          "The update runs again by itself (task lolbot-update-watch).\n", encoding="utf-8")
        print("no network; update not started")
        return 1
    results, crit = [], set()
    with open(LOGS / "daily" / f"{now:%Y-%m-%d}.log", "a", encoding="utf-8") as log:
        for name, args, critical in (quick_steps(now) if kind == "quick" else steps(now)):
            if any(name.startswith(s) for s in skip):
                continue
            if critical:
                crit.add(name)
            results.append(run_retry(name, args, log))
    if kind == "full":
        write_status(results, freshness(), crit)
    bad = [r["step"] for r in results if r["exit"] != 0 and r["step"] in crit]
    print(f"{kind} update {'FAILED: ' + ', '.join(bad) if bad else 'OK'} at {_now():%Y-%m-%dT%H:%M:%SZ}")
    return 1 if bad else 0


if __name__ == "__main__":
    from lolbot.runs import track
    if "--checks" in sys.argv:
        sys.exit(main())
    with track("update-quick" if "--quick" in sys.argv else "daily-update"):
        sys.exit(main())
