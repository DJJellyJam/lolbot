"""Problems of the live paper picks: written to logs/ERRORS.txt at once, and kept so the daily update (which rewrites that file) shows
them again. Never raises: a full disk must not turn a clean "no pick" into something else.

    raise_alert("schedule", "WHAT WENT WRONG", root, now)   # the same kind at most once in REPEAT_H hours
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from lolbot.fsio import append_jsonl, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
REPEAT_H, KEEP_H = 3, 24


def store(root: Path | None = None) -> Path:
    return (root or ROOT) / "data" / "status" / "live_errors.jsonl"


def line(d: dict) -> str:
    return f"ERROR: paper picks {d['ts']}: {d['text']}"


def raise_alert(kind: str, text: str, root: Path | None = None, now: pd.Timestamp | None = None) -> bool:
    """True when it was written now."""
    root, now = root or ROOT, pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    d = {"ts": now.isoformat(timespec="seconds"), "kind": kind, "text": text}
    print(line(d), flush=True)
    try:
        for x in reversed(read_jsonl(store(root))[-200:]):
            if x["kind"] == kind and pd.Timedelta(0) <= now - pd.Timestamp(x["ts"]) < pd.Timedelta(hours=REPEAT_H):
                return False
        append_jsonl(store(root), [d])
        e = root / "logs" / "ERRORS.txt"
        e.parent.mkdir(parents=True, exist_ok=True)
        with open(e, "a", encoding="utf-8") as h:
            h.write(line(d) + "\n")
        return True
    except Exception as x:
        print(f"the error could not be written to ERRORS.txt: {x!r}", file=sys.stderr, flush=True)
        return False


def recent(now=None, root: Path | None = None) -> list[str]:
    """Lines of the last day, for the daily update's ERRORS.txt."""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    return [line(d) for d in read_jsonl(store(root)) if now - pd.Timestamp(d["ts"]) <= pd.Timedelta(hours=KEEP_H)]
