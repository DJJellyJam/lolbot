"""Input alarm and input log for the live predictions (user, 2026-12-24).

The faults found by gate 4 were silent: an input that was always missing, a match counted twice. Every live prediction now has each
of its inputs compared with the backtest's rows (first games of series, 2022-2026) before the match can be picked:

  missing   an input that is missing in under 1% of the backtest; or team form that is missing although both teams have played
  range     a value further out than anything in the backtest (career game counts: 30% further)
  rest      the days since each team's last game don't fit the games in the data (a match counted twice, or not at all)
  output    no probability

A match with any of these is skipped (`input_alarm` in considered.jsonl) and written to logs/ERRORS.txt. Faults that stay inside the
normal range only show over many matches: rolling() compares the last 200 predictions with the backtest (daily update).

Everything behind a logged pick, shadow pick or 6-hour row goes to data/paper/inputs.jsonl, the trained model to data/paper/models/.

    python -m lolbot.input_check build          # the backtest's rates and ranges -> data/processed/input_baseline.json (once)
    python -m lolbot.input_check reproduce      # recompute every logged probability from its stored inputs and model
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from lolbot.fsio import append_jsonl, read_jsonl, write_json

ROOT = Path(__file__).resolve().parents[2]
BASE_FROM, BASE_TO = "2022-01-01", "2026-12-21"
RARE = 0.01        # missing less often than this in the backtest: never missing in a sound prediction
OE_GAMES = 3       # team form must be complete once both teams have this many games of OE itself
GROWS = ("diff_games", "diff_p_games_mean", "diff_p_games_min", "diff_p_games_team_mean")  # career totals: records are broken every season
ROOM = 1.3         # so they may exceed the backtest's largest value by 30%
FAR_SHARE = 0.15   # rolling check: warn when more than this share lies outside the middle 98% (expected: 2%; the same teams come back, so
                   # a stricter limit warns all the time: scripts/alarm_rates.py)
KEEP_H = 48        # alarms stay in ERRORS.txt this long


# ----------------------------------------------------------------------------- inputs and their normal range

def inputs(feats: pd.DataFrame, model: str) -> pd.DataFrame:
    """The numbers a model really gets, one row per match."""
    if model == "bavg":
        from lolbot import bmodel
        X = bmodel._xy(feats, "lgb")[0].rename(columns={"diff_rating": "rating_lgb"})
        return X.assign(rating_logit=feats["rating_logit"].to_numpy(float))
    import lightgbm as lgb
    from lolbot.gbm import feature_frame
    from lolbot.live import LIVE_NAME, PROC
    X = feature_frame(feats)[0]
    names = lgb.Booster(model_file=str(PROC / f"{LIVE_NAME}_model.txt")).feature_name()
    return X[[c for c in names if c in X.columns]].astype(float)


def summary(X: pd.DataFrame) -> dict:
    """Per input: share missing, the largest size seen (either sign for differences), the middle 98%."""
    out = {}
    for c in X.columns:
        v = X[c].dropna().to_numpy(float)
        sym = c.startswith(("diff_", "rating_"))
        hi = float(np.abs(v).max()) if sym else float(v.max())
        lo = -hi if sym else float(v.min())
        q = float(np.quantile(np.abs(v), .98)) if sym else float(np.quantile(v, .99))
        out[c] = {"missing": round(float(X[c].isna().mean()), 5), "lo": lo, "hi": hi, "q_lo": -q if sym else float(np.quantile(v, .01)), "q_hi": q,
                  "varies": bool(np.std(v) > 0)}
    return out


def base_file() -> Path:
    return ROOT / "data" / "processed" / "input_baseline.json"


def build() -> dict:
    from lolbot import bmodel
    from lolbot.live import LIVE_EXTRAS, PROC
    pick = lambda d: d[(d["game"] == 1) & (d["date"] >= pd.Timestamp(BASE_FROM, tz="UTC")) & (d["date"] < pd.Timestamp(BASE_TO, tz="UTC"))
                       & ~d["gameid"].str.startswith("lp:")]
    b = pick(bmodel.training_features())
    t = pick(pd.read_parquet(PROC / "game_features.parquet"))
    for nm in LIVE_EXTRAS:
        ex = pd.read_parquet(PROC / f"extra_features_{nm}.parquet")
        t = t.drop(columns=[c for c in ex.columns if c != "gameid" and c in t.columns]).merge(ex, on="gameid", how="left")
    out = {"from": BASE_FROM, "to": BASE_TO, "rows": len(b), "bavg": summary(inputs(b, "bavg")), "trpr": summary(inputs(t, "trpr"))}
    write_json(out, base_file(), indent=1)
    return out


def load() -> dict:
    return json.loads(base_file().read_text(encoding="utf-8"))


def played(games: pd.DataFrame, team: str, before: pd.Timestamp) -> tuple[int, int, pd.Timestamp | None]:
    """Games of a team in the data, how many of them are OE's own, and the last one's time."""
    d = games[((games["blue_key"] == team) | (games["red_key"] == team)) & (games["date"] < before)]
    return len(d), int((~d["gameid"].str.startswith("lp:")).sum()), (d["date"].max() if len(d) else None)


def check(X: pd.DataFrame, feats: pd.DataFrame, probs, games: pd.DataFrame, now: pd.Timestamp, base: dict) -> list[list[str]]:
    """Per match: what is off, in words; empty = normal."""
    out = []
    for i, (r, p) in enumerate(zip(feats.to_dict("records"), probs)):
        x, why = X.iloc[i], []
        side = {s: played(games, r[t], now) for s, t in (("blue", "team_a"), ("red", "team_b"))}
        both = min(side["blue"][1], side["red"][1]) >= OE_GAMES
        gone = [c for c in X.columns if np.isnan(x[c]) and c in base and (base[c]["missing"] < RARE or both)]
        if gone:
            why.append(f"missing: {', '.join(gone[:6])}" + (f" and {len(gone) - 6} more" if len(gone) > 6 else ""))
        k = {c: ROOM if c in GROWS else 1.0 for c in X.columns}
        far = [f"{c} {x[c]:.4g} (backtest {base[c]['lo']:.4g} to {base[c]['hi']:.4g})" for c in X.columns
               if c in base and not np.isnan(x[c]) and not k[c] * base[c]["lo"] - 1e-9 <= x[c] <= k[c] * base[c]["hi"] + 1e-9]
        why += [f"outside the backtest's range: {'; '.join(far[:4])}"] if far else []
        why += [f"not known to the backtest: {c}" for c in X.columns if c not in base]
        for s, (n, _, last) in side.items():
            got = r.get(f"{s}_rest_days")
            if n and (got is None or np.isnan(got) or abs(got - (pd.Timestamp(r["start"]) - last).total_seconds() / 86400) > .01):
                why.append(f"rest days of the {'first' if s == 'blue' else 'second'} team are {got}, the data says {(pd.Timestamp(r['start']) - last).total_seconds() / 86400:.2f}")
        if p is None or not np.isfinite(p) or not 0 < p < 1:
            why.append("no probability")
        out.append(why)
    return out


# ----------------------------------------------------------------------------- alarms

def alarm_file(root: Path | None = None) -> Path:
    return (root or ROOT) / "data" / "status" / "input_alarms.jsonl"


def raise_alarms(rows: list[dict], root: Path | None = None) -> int:
    """New alarms ({model, match, why}): kept in data/status, and added to ERRORS.txt at once. One per model, match and day."""
    root = root or ROOT
    f = alarm_file(root)
    key = lambda d: (d["model"], d["match"], d["ts"][:10])
    seen = {key(d) for d in read_jsonl(f)}
    new = []
    for d in rows:
        if key(d) not in seen:
            seen.add(key(d))
            new.append(d)
    if new:
        append_jsonl(f, new)
        e = root / "logs" / "ERRORS.txt"
        e.parent.mkdir(parents=True, exist_ok=True)
        with open(e, "a", encoding="utf-8") as h:
            h.write("".join(line(d) + "\n" for d in new))
    return len(new)


def line(d: dict) -> str:
    return f"WARNING: input alarm {d['ts']} [{d['model']}] {d['match']}: {' | '.join(d['why'])}. Match skipped."


def recent(now: datetime | None = None, root: Path | None = None) -> list[str]:
    """Alarm lines of the last 48 hours, for the daily update's ERRORS.txt (it rewrites the file)."""
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    return [line(d) for d in read_jsonl(alarm_file(root)) if now - pd.Timestamp(d["ts"]) <= pd.Timedelta(hours=KEEP_H)]


# ----------------------------------------------------------------------------- the last 200 predictions

def rolling_rows(X: pd.DataFrame, base: dict, n_min: int = 30) -> list[str]:
    """Inputs missing more often than chance allows, or often outside the middle 98% of the backtest, or that never change."""
    from scipy.stats import binom
    out, n = [], len(X)
    if n < n_min:
        return out
    for c in X.columns:
        b = base.get(c)
        if b is None:
            continue
        k = int(X[c].isna().sum())
        if k and binom.sf(k - 1, n, max(b["missing"], .005)) < 1e-6:
            out.append(f"{c}: missing in {k} of {n} (backtest {b['missing']:.1%})")
        v = X[c].dropna()
        far = int(((v < b["q_lo"]) | (v > b["q_hi"])).sum())
        if c not in GROWS and far > FAR_SHARE * len(v):
            out.append(f"{c}: {far} of {len(v)} outside the backtest's middle 98%")
        if b["varies"] and len(v) >= n_min and v.nunique() == 1 and c not in ("playoffs", "game_num", "international"):
            out.append(f"{c}: always {v.iloc[0]:g}")
    return out


def rolling(paper: Path | None = None, last: int = 200) -> list[str]:
    rows = read_jsonl((paper or ROOT / "data" / "paper") / "inputs.jsonl")
    out = []
    for model in ("bavg", "trpr"):
        d = {r["match"]: r["inputs"] for r in rows if r["model"] == model}  # the newest per match
        if d and base_file().exists():
            X = pd.DataFrame(list(d.values())[-last:]).astype(float)
            out += [f"[{model}] {x}" for x in rolling_rows(X, load()[model])]
    return out


# ----------------------------------------------------------------------------- input log and reproduction

def save_model(kept: dict, paper: Path) -> str:
    """Stores the trained model once; its name is the hash of its content."""
    s = json.dumps(kept, sort_keys=True).encode()
    mid = hashlib.sha256(s).hexdigest()[:16]
    f = paper / "models" / f"{mid}.json.gz"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(s, 6, mtime=0))
        tmp.replace(f)
    return mid


def log_inputs(info: list[dict], kept: dict, wanted: set, paper: Path) -> int:
    """One row per model, match and moment for the matches in `wanted` (pairs of team keys)."""
    rows = [d for d in info if frozenset((d["team_a"], d["team_b"])) in wanted]
    if rows:
        mid = save_model(kept, paper)
        append_jsonl(paper / "inputs.jsonl", [{**d, "model_id": mid} for d in rows])
    return len(rows)


def recompute(row: dict, paper: Path) -> float:
    """The series probability of team_a from a stored row and its stored model."""
    kept = json.loads(gzip.decompress((paper / "models" / f"{row['model_id']}.json.gz").read_bytes()))
    x = pd.DataFrame([row["inputs"]]).astype(float)
    if row["model"] in ("bavg", "bavg+lineup"):
        from lolbot import bmodel
        return float(bmodel.from_kept(kept, x, row["best_of"])[0])
    from lolbot.live import from_kept
    return float(from_kept(kept, x, row["best_of"])[0])


def newest_ok(n: int = 10) -> dict:
    """Daily check: do the newest stored inputs and models still give the logged numbers (catches a changed package or changed code)?"""
    paper = ROOT / "data" / "paper"
    rows = [r for r in read_jsonl(paper / "inputs.jsonl")[-n:] if r["p_series_a"] is not None]
    d = max((abs(recompute(r, paper) - r["p_series_a"]) for r in rows), default=0.0)
    return {"check": "logged predictions can be recomputed", "value": f"{len(rows)} checked, largest difference {d:.1e}", "ok": d < 1e-6, "level": "warn", "note": ""}


def reproduce(paper: Path | None = None, tol: float = 1e-6) -> int:
    paper = paper or ROOT / "data" / "paper"
    rows = read_jsonl(paper / "inputs.jsonl")
    bad = [(r["model"], r["match"], r["p_series_a"], p) for r in rows if r["p_series_a"] is not None and abs((p := recompute(r, paper)) - r["p_series_a"]) > tol]
    by = {(r["ts"], r["model"], frozenset((r["team_a"], r["team_b"]))): r for r in rows}
    n = miss = 0
    for pre, model in (("", None), ("reference_", None)):
        for f in (f"{pre}picks.jsonl", f"{pre}considered.jsonl", *(["shadow_picks.jsonl"] if not pre else [])):
            for d in read_jsonl(paper / f):
                if "model" not in d:
                    continue  # logged before 2026-12-24
                r = by.get((d["ts"], d["model"], frozenset((d["team_key"], d["opp_key"]))))
                n += 1
                if r is None:
                    miss += 1
                elif r["p_series_a"] is not None:
                    p = r["p_series_a"] if d["team_key"] == r["team_a"] else 1 - r["p_series_a"]
                    if abs(p - d["p_model"]) > 1e-4:
                        bad.append((d["model"], d["market"], d["p_model"], p))
    print(f"{len(rows)} stored input rows recomputed, {n} logged picks and rows looked up, {miss} without inputs, {len(bad)} that don't match")
    for b in bad[:10]:
        print("  ", b)
    return 1 if bad or miss else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        b = build()
        print(f"input baseline: {b['rows']:,} matches, {len(b['bavg'])} + {len(b['trpr'])} inputs -> {base_file()}")
    elif sys.argv[1:] == ["reproduce"]:
        sys.exit(reproduce())
    else:
        print(__doc__)
