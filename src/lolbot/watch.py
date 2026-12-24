"""Update watcher (Task Scheduler "lolbot-update-watch", every 10 minutes; read-only, never trades).

1. The last scheduled daily update (07:30, 19:30 local) failed, was killed or never ran: run it again.
   Tries are 20 minutes apart, from the 4th on 3 hours apart (a Drive quota can last a day).
2. Otherwise, when Leaguepedia shows a finished match that the model's data lacks: a quick update
   (lolbot.daily --quick). Leaguepedia's schedule is fetched at most every 25 minutes. A match whose
   scoreboard isn't posted yet is tried again, with the same spacing.

    python -m lolbot.watch [--dry-run]     # --dry-run: say what would be done
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from lolbot import daily
from lolbot.fsio import write_json

SLOTS = ((7, 30), (19, 30))       # local start times of lolbot-daily-update
GRACE = timedelta(minutes=5)      # leave the scheduled task time to start by itself
RETRY, SLOW_RETRY, FAST_TRIES = timedelta(minutes=20), timedelta(hours=3), 3
SCHEDULE_MAX_AGE_S = 25 * 60
SCHED = daily.ROOT / "data" / "leaguepedia" / "schedule_recent.parquet"
WATCH = daily.STATUS / "watch.json"


def _t(s) -> datetime | None:
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def last_slot(now: datetime) -> datetime:
    """Latest scheduled daily-update time at least GRACE ago (UTC). `now` must be timezone-aware."""
    loc = (now - GRACE).astimezone()
    c = [datetime(d.year, d.month, d.day, h, m).astimezone() for d in (loc.date(), loc.date() - timedelta(days=1)) for h, m in SLOTS]
    return max(x for x in c if x <= loc).astimezone(timezone.utc)


def wait_over(tries: int, last: datetime | None, now: datetime) -> bool:
    return last is None or now - last >= (RETRY if tries < FAST_TRIES else SLOW_RETRY)


def full_due(state: dict, mem: dict, now: datetime) -> str | None:
    """Why a full update should run now, or None. state = update_state.json's "full" part."""
    slot, started = last_slot(now), _t(state.get("started"))
    ran = started is not None and started >= slot
    if ran and state.get("state") == "ok":
        return None
    tries = mem.get("tries", 0) if mem.get("slot") == slot.isoformat() else 0
    last = started if ran else None
    if not wait_over(max(tries, 1), last, now):
        return None
    if not ran:
        return f"the update of {slot:%Y-%m-%d %H:%M}Z never ran"
    why = {"running": "was killed before it finished", "offline": "found no network"}.get(state.get("state"), "failed")
    return f"the update started {started:%Y-%m-%d %H:%M}Z {why}"


def match_id(r) -> str:
    return str(getattr(r, "MatchId", None) or f"{r.Team1}|{r.Team2}|{r.start}")


def new_matches(miss: pd.DataFrame, mem: dict, now: datetime) -> list[str]:
    """Missing finished matches whose next try is due. mem: {match id: {"tries", "last"}}."""
    ids = [match_id(r) for r in miss.itertuples(index=False)]
    return [i for i in ids if wait_over(mem.get(i, {}).get("tries", 0), _t(mem.get(i, {}).get("last")), now)]


def missing_now(now: datetime) -> pd.DataFrame:
    from lolbot.freshguard import bridge_names, covered_fn, missing
    from lolbot.live import map_team, team_index
    ts = pd.Timestamp(now)
    games = pd.read_parquet(daily.ROOT / "data" / "processed" / "games.parquet")
    tg = pd.read_parquet(daily.ROOT / "data" / "processed" / "team_games.parquet", columns=["date", "team_key", "teamname", "league"])
    idx, names = team_index(tg, ts), bridge_names()
    m = missing(pd.read_parquet(SCHED), games, lambda n: names[n] if names.get(n) in idx else map_team(n, idx)[0], ts, covered_fn())
    return m[m["covered"]]  # an update can't fetch competitions OE doesn't cover


def _run(args: list[str]) -> int:
    import os
    import subprocess
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "lolbot.daily", *args], cwd=daily.ROOT,
                          env=dict(os.environ, PYTHONPATH=str(daily.ROOT / "src"), PYTHONIOENCODING="utf-8")).returncode


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    now = datetime.now(timezone.utc)
    say = lambda s: print(f"{now:%Y-%m-%dT%H:%M:%SZ} {s}", flush=True)
    with daily.update_lock() as free:
        pass  # only looks: the update takes the lock itself
    if not free:
        say("an update is running")
        return 0
    try:
        import json
        mem = json.loads(WATCH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        mem = {}
    why = full_due(daily.read_state().get("full", {}), mem.get("full", {}), now)
    if why:
        say(f"full update: {why}")
        if a.dry_run:
            return 0
        slot = last_slot(now).isoformat()
        f = mem.get("full", {})
        mem["full"] = {"slot": slot, "tries": (f.get("tries", 0) if f.get("slot") == slot else 0) + 1}
        write_json(mem, WATCH, indent=1)
        if daily.read_state().get("full", {}).get("state") == "running":
            daily.LOGS.mkdir(exist_ok=True)
            daily.ERRORS.write_text(f"lolbot: {why}; running it again since {now:%Y-%m-%dT%H:%M:%SZ}\n", encoding="utf-8")
        return _run([])
    if not a.dry_run and (not SCHED.exists() or time.time() - SCHED.stat().st_mtime > SCHEDULE_MAX_AGE_S):
        if not daily.wait_for_network(60):
            say("no network")
            return 1
        from lolbot import leaguepedia
        try:
            leaguepedia.main(["recent"])
        except Exception as e:  # keep the last schedule; the next run tries again
            say(f"schedule not refreshed: {e}")
    if not SCHED.exists():
        say("no schedule yet")
        return 1
    miss = missing_now(now)
    due = new_matches(miss, mem.get("matches", {}), now)
    say(f"{len(miss)} finished matches not in the data, {len(due)} to fetch now" + (f": {due[:5]}" if due else ""))
    if not due or a.dry_run:
        return 0
    code = _run(["--quick"])
    m, have = mem.get("matches", {}), {match_id(r) for r in miss.itertuples(index=False)}
    m = {k: v for k, v in m.items() if k in have}
    for i in due:
        m[i] = {"tries": m.get(i, {}).get("tries", 0) + 1, "last": now.isoformat(timespec="seconds")}
    mem["matches"] = m
    write_json(mem, WATCH, indent=1)
    left = missing_now(datetime.now(timezone.utc))
    say(f"after the quick update {len(left)} are still missing (scoreboard not posted yet, or not usable)")
    return code


if __name__ == "__main__":
    from lolbot.runs import track
    with track("update-watch"):
        code = main()
        if "--dry-run" not in sys.argv:
            try:
                from lolbot import first_market
                print(first_market.run(), flush=True)
            except Exception as e:  # a check must never stop the watcher
                print(f"first market check: ERROR {e!r}", flush=True)
            try:
                from lolbot import source_lag
                print(source_lag.run(), flush=True)
            except Exception as e:
                print(f"source delays: ERROR {e!r}", flush=True)
        sys.exit(code)
