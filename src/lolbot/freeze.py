"""Fingerprint of everything that decides a prediction or a pick (user, 2026-12-24): file hashes, package versions and the frozen
numbers, stored in docs/freeze_2027.json (in Git). The daily update compares it and writes a warning to ERRORS.txt when something
changed after the freeze date.

    python -m lolbot.freeze                         # compare
    python -m lolbot.freeze record --why "..."      # store the state of now; after the freeze each change needs its reason

Not part of it: the match data and the models trained on it, which change with every new game. The trained model behind each logged
pick is stored by lolbot.input_check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "docs" / "freeze_2027.json"
FREEZE = datetime(2027, 1, 15, tzinfo=timezone.utc)
CODE = [f"src/lolbot/{n}.py" for n in (
    "bmodel", "live", "features", "extra_features", "lineups", "ratings", "gbm", "evaluate", "series_shape", "data", "lp_bridge", "identity", "team_ids", "matching", "freshguard",
    "backtest", "polyus", "price_logger", "market_types", "leaguepedia", "oracles_elixir", "input_check", "alerts", "lineup_guess", "h42", "season_report", "daily", "fsio", "freeze")] + ["scripts/run_paper_picks.ps1", "scripts/update_daily.ps1"]
MODEL = ["data/processed/trpr_model.txt", "data/processed/hybrid_tuning.csv"]                          # settings of the reference model
CALIBRATION = ["data/processed/trprroster_series_preds.parquet"]                                       # the reference's; B's slopes are in bmodel.py
STRATEGY = ["data/paper/strategy.json", "data/paper/lineup_model.txt", "docs/strategy_2027.md", "data/processed/input_baseline.json"]
PACKAGES = ["numpy", "pandas", "lightgbm", "scikit-learn", "scipy", "pyarrow"]


def file_hash(p: Path) -> str:
    """SHA-256; text files with Unix line ends, so Git's line-end conversion doesn't count as a change."""
    if not p.exists():
        return "missing"
    b = p.read_bytes()
    if p.suffix != ".parquet":
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def _version(n: str) -> str:
    try:
        return version(n)
    except PackageNotFoundError:
        return "missing"


def state(root: Path = ROOT) -> dict:
    files = lambda names: {n: file_hash(root / n) for n in names}
    return {"python": platform.python_version(), "packages": {n: _version(n) for n in PACKAGES}, "code": files(CODE), "model": files(MODEL),
            "calibration": files(CALIBRATION), "strategy": files(STRATEGY)}


def changes(old: dict, new: dict) -> list[str]:
    out = [] if old["python"] == new["python"] else [f"Python {old['python']} -> {new['python']}"]
    for k in ("packages", "code", "model", "calibration", "strategy"):
        for n in sorted(set(old[k]) | set(new[k])):
            a, b = old[k].get(n), new[k].get(n)
            if a != b:
                out.append(f"{n} {a} -> {b}" if k == "packages" else f"{n} ({k}) " + ("is missing" if b == "missing" else "changed"))
    return out


def record(why: str, store: Path = STORE, root: Path = ROOT) -> dict:
    now = f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"
    old = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}
    s = state(root)
    diff = changes(old["state"], s) if old else []
    # strategy.json lives under data/, outside Git: its content is kept here
    out = {"recorded": now, "state": s, "strategy_json": json.loads((root / STRATEGY[0]).read_text(encoding="utf-8")),
           "history": [*old.get("history", []), {"at": now, "why": why, "changed": diff}]}
    store.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


def check(now: datetime | None = None, store: Path = STORE, root: Path = ROOT) -> dict:
    """One line for the daily update. Before the freeze date a difference is information, after it a warning."""
    now = now or datetime.now(timezone.utc)
    frozen = now >= FREEZE
    if not store.exists():
        return {"check": "frozen strategy", "value": "no fingerprint stored", "ok": not frozen, "level": "warn" if frozen else "info", "note": "python -m lolbot.freeze record"}
    d = changes(json.loads(store.read_text(encoding="utf-8"))["state"], state(root))
    return {"check": "frozen strategy", "value": f"{len(d)} changes since the fingerprint", "ok": not d or not frozen, "level": "warn" if frozen else "info", "note": "; ".join(d[:12])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", choices=["record"])
    ap.add_argument("--why")
    a = ap.parse_args(argv)
    if a.what == "record":
        if not a.why:
            ap.error("--why is needed")
        r = record(a.why)
        print(f"stored {STORE} ({len(r['history'])} records)")
        return 0
    c = check(FREEZE)
    print(c["value"] + (": " + c["note"] if c["note"] else ""))
    return 0 if c["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
