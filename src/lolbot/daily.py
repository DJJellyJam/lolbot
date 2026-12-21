"""Daily data update (read-only; never trades). Windows Task Scheduler runs it via
scripts/update_daily.ps1 (task "lolbot-daily-update").

Each step runs as its own process, so one failure never stops the rest. Every run writes:
  logs/daily/YYYY-MM-DD.log   full output of every step
  logs/daily_runs.log         one line per step: time, step, exit code, seconds
  data/status/last_run.json   step results and freshness checks (machine-readable)
  logs/ERRORS.txt             written when a step failed or data is stale, with what to do;
                              deleted after a clean run

Steps: Oracle's Elixir (Drive API, then public link) -> Leaguepedia recent scoreboards ->
bridge rows -> processed tables -> ratings -> features -> patch features -> Leaguepedia
roster moves and schedule -> team identity -> Polymarket US history -> paper picks ->
settle paper picks.

    python -m lolbot.daily            # full run
    python -m lolbot.daily --checks   # freshness checks only
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
STATUS = ROOT / "data" / "status"
ERRORS = LOGS / "ERRORS.txt"
PY = sys.executable

# Freshness limits during the season (hours). Off-season gaps are reported as info only.
OE_STALE_H = 72          # newest OE game older than this while Leaguepedia shows newer games
DATA_STALE_H = 36        # newest game in processed tables (OE + bridge) behind Leaguepedia
PRICES_STALE_H = 1       # newest price snapshot, once the logger has started
PRICE_LOGGER_START = "2027-01-02"


def _now() -> datetime:
    return datetime.now(timezone.utc)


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
    years = [str(y - 1), str(y)] if now.month == 1 and now.day <= 31 else [str(y)]
    since = (now - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    roster_since = (now - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    return [
        ("OE download " + "+".join(years), ["lolbot.oracles_elixir", *years], True),
        ("Leaguepedia scoreboards", ["lolbot.lp_bridge", "fetch", "--since", since], True),
        ("Leaguepedia bridge rows", ["lolbot.lp_bridge", "rows"], True),
        ("processed tables", ["lolbot.data"], True),
        ("hybrid ratings", ["lolbot.ratings", "--no-tune"], True),
        ("features", ["lolbot.features"], True),
        ("patch features", ["lolbot.extra_features", "patch"], True),
        ("Leaguepedia roster moves", ["lolbot.leaguepedia", "rosterchanges", "--since", roster_since], False),
        ("Leaguepedia schedule", ["lolbot.leaguepedia", "recent"], False),
        ("team identity", ["lolbot.identity"], False),
        ("Polymarket US history", ["lolbot.polyus", "fetch"], False),
        ("paper picks (no orders)", ["lolbot.live", "picks"], False),
        ("settle paper picks", ["lolbot.live", "settle"], False),
    ]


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
        g = pd.read_parquet(ROOT / "data" / "leaguepedia" / "sb_games.parquet", columns=["DateTime_UTC"])
        lp_last = g["DateTime_UTC"].max()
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
    status = {"run_at": f"{_now():%Y-%m-%dT%H:%M:%SZ}", "steps": results, "checks": checks,
              "failed_steps": [r["step"] for r in failed], "stale": [c["check"] for c in bad]}
    (STATUS / "last_run.json").write_text(json.dumps(status, indent=1, default=str), encoding="utf-8")
    if failed or bad:
        lines = [f"lolbot daily update {status['run_at']}: PROBLEMS", ""]
        for r in failed:
            lvl = "ERROR" if r["step"] in crit else "WARNING"
            lines.append(f"{lvl}: step '{r['step']}' exited {r['exit']} (full output in logs/daily/)")
            for k, v in HELP.items():
                if r["step"].startswith(k):
                    lines.append(f"    {v}")
        for c in bad:
            lines.append(f"{c['level'].upper()}: {c['check']} = {c.get('value')} {c.get('note', '')}")
        ERRORS.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return 1
    ERRORS.unlink(missing_ok=True)
    print(f"daily update OK at {status['run_at']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checks", action="store_true", help="freshness checks only")
    ap.add_argument("--skip", nargs="*", default=[], help="step names to skip (prefix match)")
    a = ap.parse_args(argv)
    (LOGS / "daily").mkdir(parents=True, exist_ok=True)
    now = _now()
    results, crit = [], set()
    if not a.checks:
        with open(LOGS / "daily" / f"{now:%Y-%m-%d}.log", "a", encoding="utf-8") as log:
            for name, args, critical in steps(now):
                if any(name.startswith(s) for s in a.skip):
                    continue
                if critical:
                    crit.add(name)
                results.append(run_step(name, args, log))
    return write_status(results, freshness(), crit)


if __name__ == "__main__":
    sys.exit(main())
