"""H42, early Polymarket US listings (docs/strategy_2027.md, 5c): the fixed test. Read-only.

Sample: primary picks on Polymarket US with kalshi_live false and a closing price, in the order the
matches start. Read exactly twice: at pick 40 (interim) and pick 100 (final). Each read is stored once
in data/paper/h42_reads.json and never recomputed; between reads only the count is shown.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from lolbot.fsio import write_json
from lolbot.polyus import taker_fee

N_INTERIM, N_FINAL = 40, 100
CI_INTERIM, CI_FINAL = 0.99, 0.94
MAX_USD, MIN_USD, SIZE_SHARE = 100.0, 50.0, 0.60
END = pd.Timestamp("2027-11-01", tz="UTC")   # October 31, 2027 is the last day


def fill_cost(ladder, price: float, max_usd: float = MAX_USD, tick: float = 0.01) -> tuple[float, float]:
    """(dollars, average cost per contract with the fee) of buying up to max_usd at offers no more than
    `tick` above `price`. ladder: [price, contracts], best first. (0, nan) when nothing can be bought."""
    left, n, cost = max_usd, 0.0, 0.0
    for p, q in ladder or []:
        if p > price + tick + 1e-9 or left <= 1e-9:
            break
        k = min(q, left / p)
        n, cost, left = n + k, cost + k * (p + taker_fee(p)), left - k * p
    return (max_usd - left, cost / n) if n else (0.0, float("nan"))


def prepare(picks: pd.DataFrame) -> pd.DataFrame:
    """The H42 sample in reading order, with weight, fill cost and CLV in cents."""
    d = picks[(picks["venue"] == "polyus") & (picks["kalshi_live"].map(lambda x: pd.notna(x) and not bool(x))) & picks["close_mid"].notna()].copy()
    d = d.sort_values(["start", "ts"]).reset_index(drop=True)
    f = [fill_cost(l if isinstance(l, (list, np.ndarray)) else None, p) for l, p in zip(d["ladder"], d["price"])]
    d["w"], d["fill"] = [x[0] for x in f], [x[1] for x in f]
    d["clv_fill"] = 100 * (d["close_mid"] - d["fill"])
    d["clv"] = 100 * (d["close_mid"] - d["cost"])
    d["usd"] = pd.to_numeric(d["usd_1c"], errors="coerce").fillna(0.0)
    d["day"] = pd.to_datetime(d["start"], utc=True).dt.date
    return d


def boot_mean(x, w, day, level: float, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    """Weighted mean and its CI, bootstrapped over whole match days."""
    x, w = np.where(np.asarray(w) > 0, x, 0.0).astype(float), np.asarray(w, float)
    if w.sum() <= 0:
        return float("nan"), float("nan"), float("nan")
    k = pd.factorize(pd.Series(day))[0]
    n = k.max() + 1
    num, den = np.bincount(k, w * x, n), np.bincount(k, w, n)
    c = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), n_boot)
    dd = c @ den
    b = (c @ num)[dd > 0] / dd[dd > 0]
    lo, hi = np.quantile(b, [(1 - level) / 2, (1 + level) / 2])
    return float((w * x).sum() / w.sum()), float(lo), float(hi)


def evaluate(d: pd.DataFrame, level: float) -> dict:
    m, lo, hi = boot_mean(d["clv_fill"], d["w"], d["day"], level)
    u, ulo, uhi = boot_mean(d["clv"], np.ones(len(d)), d["day"], level)
    share = float((d["usd"] >= MIN_USD).mean())
    return {"n": len(d), "level": level, "clv_weighted": m, "ci": [lo, hi], "clv_unweighted": u, "ci_unweighted": [ulo, uhi],
            "share_50usd": share, "size_ok": share >= SIZE_SHARE, "price_ok": bool(lo > 0), "pass": bool(lo > 0 and share >= SIZE_SHARE)}


def read(picks: pd.DataFrame, path: Path, now: pd.Timestamp) -> list[str]:
    """Report lines; runs a read when it is due and has not been done."""
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    d = prepare(picks) if len(picks) else picks
    n = len(d)
    if n >= N_INTERIM and "interim" not in done:
        done["interim"] = {"at": now.isoformat(), **evaluate(d.iloc[:N_INTERIM], CI_INTERIM)}
        write_json(done, path, indent=1)
    if n >= N_FINAL and "final" not in done:
        done["final"] = {"at": now.isoformat(), **evaluate(d.iloc[:N_FINAL], CI_FINAL)}
        write_json(done, path, indent=1)
    out = [f"Early picks with a closing price: {n} (interim read at {N_INTERIM}, final at {N_FINAL})."]
    for k, r in done.items():
        out.append(f"{k} read, {r['n']} picks: dollar-weighted CLV {r['clv_weighted']:+.1f}c [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] at {r['level']:.0%}; "
                   f"unweighted {r['clv_unweighted']:+.1f}c [{r['ci_unweighted'][0]:+.1f}, {r['ci_unweighted'][1]:+.1f}]; "
                   f"${MIN_USD:.0f} or more on {r['share_50usd']:.0%}: {'PASS' if r['pass'] else 'not passed'}")
    if now >= END and "final" not in done:
        out.append("October 31, 2027 has passed with fewer than 100 picks: not shown.")
    return out
