"""Run records for the scheduled tasks: keep the laptop awake while a task works, log every
run, and report missed ones.

    with runs.track("price-logger"): ...      # appends to data/status/runs.jsonl
    python -m lolbot.runs [--hours 24]        # missed runs, with the likely cause

A task that wakes a sleeping laptop would be put back to sleep by Windows after 2 minutes
(UNATTENDSLEEP); track() asks Windows to stay awake until the task ends.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "data" / "status" / "runs.jsonl"
JAN2 = datetime(2027, 1, 2, 6, tzinfo=timezone.utc)   # 2027-01-02 00:00 Central
DEC23 = datetime(2026, 12, 23, 6, tzinfo=timezone.utc)
EVERY_MIN = {"price-logger": 10, "paper-picks": 10, "update-watch": 10}
START = {"price-logger": DEC23, "paper-picks": JAN2, "update-watch": DEC23}
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def _awake(on: bool) -> None:
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except (AttributeError, OSError):  # not Windows: nothing to do
        pass


def on_battery() -> bool | None:
    class S(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_byte), ("flag", ctypes.c_byte), ("pct", ctypes.c_byte),
                    ("sys", ctypes.c_byte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]
    try:
        s = S()
        ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
        return {0: True, 1: False}.get(s.ac)
    except (AttributeError, OSError):
        return None


@contextmanager
def track(task: str):
    t0, ok = datetime.now(timezone.utc), False
    _awake(True)
    try:
        yield
        ok = True
    except SystemExit as e:
        ok = not e.code
        raise
    finally:
        _awake(False)
        try:
            RUNS.parent.mkdir(parents=True, exist_ok=True)
            with open(RUNS, "a", encoding="utf-8") as f:
                f.write(json.dumps({"task": task, "start": t0.isoformat(timespec="seconds"), "ok": ok,
                                    "seconds": round((datetime.now(timezone.utc) - t0).total_seconds()),
                                    "battery": on_battery()}) + "\n")
        except OSError as e:
            print(f"run record not written: {e}", file=sys.stderr)


def missed(hours: float = 24, now: datetime | None = None, path: Path | None = None) -> dict[str, dict]:
    """Per 10-minute task: runs expected / done / failed in the window and the gaps (> 2.5 intervals)."""
    now = now or datetime.now(timezone.utc)
    t0s = {k: max(now - timedelta(hours=hours), v) for k, v in START.items()}
    rec = []
    p = path or RUNS
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rec.append(json.loads(line))
            except ValueError:
                continue
    out = {}
    for task, every in EVERY_MIN.items():
        t0 = t0s[task]
        r = sorted((datetime.fromisoformat(x["start"]), x) for x in rec if x["task"] == task)
        r = [(t, x) for t, x in r if t0 <= t <= now]
        pts = [(t0, None), *r, (now, None)]
        gaps = [{"from": a.isoformat(timespec="minutes"), "minutes": round((b - a).total_seconds() / 60),
                 "last_on_battery": x and x.get("battery")}
                for (a, x), (b, _) in zip(pts, pts[1:]) if (b - a).total_seconds() > 2.5 * every * 60]
        exp = max(0, int((now - t0).total_seconds() // (every * 60)))
        out[task] = {"expected": exp, "done": len(r), "failed": sum(not x["ok"] for _, x in r), "gaps": gaps}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=24)
    a = ap.parse_args(argv)
    bad = 0
    for task, m in missed(a.hours).items():
        print(f"{task}: {m['done']} of about {m['expected']} runs, {m['failed']} failed, {len(m['gaps'])} gaps")
        for g in m["gaps"]:
            print(f"   {g['minutes']} min from {g['from']}" + (" (was on battery: Windows blocks wake-ups there)" if g["last_on_battery"] else ""))
        bad += len(m["gaps"]) + m["failed"]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
