"""Weekly summary of the 2027 paper season (strategy 4, 5, 5a, 5c, 5d; part M, B1). Read-only.

Reads data/paper/*.jsonl and the price logger's files, writes data/reports/weekly_YYYY-MM-DD.md:
picks and shadows (CLV, ROI, by whether Kalshi was quoting), accuracy on every series, size on offer and
whether the price was still there 10 minutes later, capacity per market, fees, listing times, H42.

    python -m lolbot.season_report            # season to date (also run by the daily update on Mondays)
    python -m lolbot.season_report --compact  # only condense and gzip finished price files

Finished days of the price log are condensed to data/prices/compact/YYYY-MM-DD.parquet (quotes and dollars
near the best price) and the raw file is gzipped after 2 days; nothing is thrown away.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lolbot import h42
from lolbot.fsio import read_jsonl, write_parquet

ROOT = Path(__file__).resolve().parents[2]
PAPER, PRICES, REPORTS = ROOT / "data" / "paper", ROOT / "data" / "prices", ROOT / "data" / "reports"
SEASON = pd.Timestamp("2027-01-01", tz="UTC")
VENUE = {"polymarket_us": "polyus"}
MATCH_KINDS = ("KXLOLGAME", "esports_match_winner", "moneyline")  # series winner; other types are only logged


# ------------------------------------------------------------------ price log

def _usd(levels, tick: float) -> float:
    """Dollars on offer up to `tick` above the best offer. levels: [price, contracts], best first."""
    lv = [(p, q) for p, q in levels if p and q]
    return round(sum(p * q for p, q in lv if p <= lv[0][0] + tick + 1e-9), 2) if lv else 0.0


def condense(r: dict) -> dict | None:
    """One price-log row -> quotes and dollars near the best price; None for futures and other venues."""
    if r.get("venue") not in ("kalshi", "polymarket_us") or r.get("market_type") == "futures":
        return None
    d, k = r.get("depth") or {}, r["venue"] == "kalshi"
    flip = lambda lv: [[1 - p, q] for p, q in lv or [] if p is not None]
    yes, no = (flip(d.get("no_bids")), flip(d.get("yes_bids"))) if k else (d.get("asks") or [], flip(d.get("bids")))
    err = "error" in d or not d
    return {"ts": r["ts"], "venue": VENUE.get(r["venue"], r["venue"]), "kind": r.get("series") if k else r.get("market_type"),
            "market": r["market"], "event": r.get("event"), "start": r.get("start_time"), "bid": r.get("yes_bid" if k else "best_bid"),
            "ask": r.get("yes_ask" if k else "best_ask"), "opened": r.get("open_time"), "first_seen": r.get("first_seen"),
            "first_two_sided": r.get("first_two_sided"), "volume": r.get("volume"), "fee_coefficient": r.get("fee_coefficient"),
            **{f"{s}_{c}c": None if err else _usd(lv, c / 100) for s, lv in (("yes", yes), ("no", no)) for c in (1, 2)}}


def _open(p: Path):
    return gzip.open(p, "rt", encoding="utf-8") if p.suffix == ".gz" else open(p, encoding="utf-8")


def read_day(p: Path) -> pd.DataFrame:
    out = []
    with _open(p) as f:
        for line in f:
            try:
                c = condense(json.loads(line))
            except (ValueError, KeyError):  # a line cut off by a shutdown
                continue
            if c:
                out.append(c)
    d = pd.DataFrame(out)
    for c in ("ts", "start", "opened", "first_seen", "first_two_sided"):
        if len(d):
            d[c] = pd.to_datetime(d[c], utc=True, format="ISO8601", errors="coerce")
    return d


def compress(p: Path) -> None:
    """Gzip a finished file; the original goes only after the copy reads back identical."""
    z, tmp = p.with_name(p.name + ".gz"), p.with_name(p.name + ".gz.tmp")
    with open(p, "rb") as a, gzip.open(tmp, "wb", 6) as b:
        shutil.copyfileobj(a, b, 1 << 20)
    with open(p, "rb") as a, gzip.open(tmp, "rb") as b:
        while True:
            x, y = a.read(1 << 20), b.read(1 << 20)
            if x != y:
                tmp.unlink()
                raise OSError(f"{p.name}: compressed copy differs")
            if not x:
                break
    os.replace(tmp, z)
    p.unlink()


def quotes(since: pd.Timestamp, now: pd.Timestamp) -> pd.DataFrame:
    """Condensed price log since a day; finished days are cached."""
    out, days = [], {}
    for p in sorted(PRICES.glob("20*.jsonl*")):
        if p.name.endswith((".jsonl", ".jsonl.gz")):
            days.setdefault(p.name[:10], p)
    for day, p in days.items():
        t = pd.Timestamp(day, tz="UTC")
        c = PRICES / "compact" / f"{day}.parquet"
        old = now - t > pd.Timedelta(days=1, hours=1)
        if old and c.exists():
            d = pd.read_parquet(c) if t >= since.floor("D") else None
        else:
            d = read_day(p)
            if old:
                c.parent.mkdir(exist_ok=True)
                write_parquet(d, c)
        if old and p.suffix == ".jsonl" and now - t > pd.Timedelta(days=3):
            compress(p)
        if d is not None and len(d) and t >= since.floor("D"):
            out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


class Quotes:
    """Usable quotes (both sides, 15c or less) per market, for closing prices and later checks."""

    def __init__(self, q: pd.DataFrame):
        self.g = {}
        if len(q):
            u = q[(q["bid"] > 0) & (q["ask"] < 1) & (q["ask"] > 0) & (q["ask"] - q["bid"] <= 0.15 + 1e-9)]
            self.g = {k: d.sort_values("ts") for k, d in u.groupby("market")}

    def close(self, market: str, start: pd.Timestamp) -> tuple[float, float]:
        """(bid, ask) of the last usable quote strictly before the start, at most 60 minutes old."""
        d = self.g.get(market)
        if d is None:
            return np.nan, np.nan
        i = d["ts"].searchsorted(start, side="left") - 1
        if i < 0 or start - d["ts"].iloc[i] > pd.Timedelta(minutes=60):
            return np.nan, np.nan
        return float(d["bid"].iloc[i]), float(d["ask"].iloc[i])

    def after(self, market: str, t: pd.Timestamp, minutes: int = 8, limit: int = 25):
        """First usable row at least `minutes` after t (within `limit`), or None."""
        d = self.g.get(market)
        if d is None:
            return None
        i = d["ts"].searchsorted(t + pd.Timedelta(minutes=minutes))
        return d.iloc[i] if i < len(d) and d["ts"].iloc[i] <= t + pd.Timedelta(minutes=limit) else None


# ------------------------------------------------------------------ paper logs

def load_paper(name: str, out: str, q: Quotes, starts: dict | None = None) -> pd.DataFrame:
    """Logged rows with result (won, void) and closing mid / bid of the side that was logged.
    starts: {(team key, opponent key): [real start times]}; the earlier of real and scheduled start counts."""
    d = pd.DataFrame(read_jsonl(PAPER / f"{name}.jsonl"))
    if d.empty:
        return d
    if name.endswith("considered"):
        d = d[d["kind"] == "all_series"].reset_index(drop=True)
    s = {(x["market"], x["team"], x["ts"]): x["won"] for x in read_jsonl(PAPER / f"{out}.jsonl")}
    d["won"] = [s.get(k, np.nan) for k in zip(d["market"], d["team"], d["ts"])]
    d["void"] = d["won"].notna() & ~d["won"].isin([0.0, 1.0])
    d["start"] = pd.to_datetime(d["start"], utc=True, format="ISO8601")
    d["ts"] = pd.to_datetime(d["ts"], utc=True, format="ISO8601")
    cb, cm = [], []
    for r in d.itertuples():
        t = r.start
        for x in (starts or {}).get((getattr(r, "team_key", None), getattr(r, "opp_key", None)), []):
            if abs(x - r.start) <= pd.Timedelta(hours=12):
                t = min(t, x)
        b, a = q.close(r.market, t)
        if r.venue == "polyus" and r.outcome_index == 1:
            b, a = 1 - a, 1 - b
        cb.append(b); cm.append((a + b) / 2)
    d["close_bid"], d["close_mid"] = cb, cm
    if "ladder" not in d:
        d["ladder"] = None
    if name in FILL_LOGS:
        d = with_fills(d, read_jsonl(PAPER / f"{name}_fills.jsonl"))
    return d


FILL_LOGS = ("picks", "shadow_picks", "reference_picks", "lineup_picks")
AT_FILL = {"price": "price_2m", "cost": "cost_2m", "ladder": "ladder_2m", "usd_0c": "usd_0c_2m", "usd_1c": "usd_1c_2m", "usd_2c": "usd_2c_2m"}


def with_fills(d: pd.DataFrame, fills: list[dict]) -> pd.DataFrame:
    """Adds the second look at the order book about 2 minutes after each pick (live.fill_check)."""
    f = {(x["venue"], x["market"], x["team"], x["ts"]): x for x in fills}
    ts = pd.to_datetime(d["ts"], utc=True, format="ISO8601")
    x = [f.get((v, m, t, s.isoformat(timespec="seconds")), {"status": "not read"}) for v, m, t, s in zip(d["venue"], d["market"], d["team"], ts)]
    return d.assign(fill=[y["status"] for y in x], **{c: pd.Series([y.get(c) for y in x], index=d.index) for c in (*AT_FILL.values(), "delay_s", "usd_signal_1c_2m")})


def at_fill(d: pd.DataFrame) -> pd.DataFrame:
    """Main result of the season: the picks that could be bought about 2 minutes later, at that price. The signal price moves to *_signal."""
    if not len(d) or "fill" not in d:
        return d
    d = d[d["fill"] == "ok"]
    out = d.rename(columns={k: f"{k}_signal" for k in AT_FILL if k in d}).rename(columns={v: k for k, v in AT_FILL.items()})
    for c in ("price", "cost", "usd_0c", "usd_1c", "usd_2c"):
        out[c] = pd.to_numeric(out[c])
    return out


def real_starts(since: pd.Timestamp) -> dict:
    f = ROOT / "data" / "processed" / "games.parquet"
    g = pd.read_parquet(f, columns=["date", "series_id", "blue_key", "red_key"], filters=[("date", ">=", since)])
    g = g.sort_values("date").drop_duplicates("series_id")
    out: dict = {}
    for t, a, b in zip(g["date"], g["blue_key"], g["red_key"]):
        out.setdefault((a, b), []).append(t)
        out.setdefault((b, a), []).append(t)
    return out


# ------------------------------------------------------------------ statistics

def ci(x, day, level=0.90, w=None) -> str:
    x = np.asarray(x, float)
    if len(x) < 2:
        return "–"
    _, lo, hi = h42.boot_mean(x, np.ones(len(x)) if w is None else w, day, level, 4000)
    return f"[{lo:+.1f}, {hi:+.1f}]"


def bets_line(name: str, d: pd.DataFrame, stake=None) -> str:
    if not len(d):
        return f"| {name} | 0 | – | – | – | – | – |"
    c = d[d["close_mid"].notna()]
    s = d[d["won"].notna()]
    day = lambda x: x["start"].dt.date
    clv = 100 * (c["close_mid"] - c["cost"])
    cb = 100 * (c["close_bid"] - c["cost"])
    roi = "–"
    if len(s):
        w = np.asarray(s["cost"] if stake is None else s["cost"] * stake.loc[s.index], float)
        r = 100 * (s["won"] / s["cost"] - 1)
        roi = f"{(w * r).sum() / w.sum():+.1f}% {ci(r, day(s), w=w)}"
    u = pd.to_numeric(d["usd_1c"], errors="coerce") if "usd_1c" in d else pd.Series(np.nan, index=d.index)
    size = f"${u.fillna(0).median():.0f} | {(u.fillna(0) >= 50).mean():.0%}" if u.notna().any() else "– | –"  # an unread book counts as $0
    return (f"| {name} | {len(d)} ({len(s)} settled) | {f'{clv.mean():+.1f}¢ {ci(clv, day(c))}' if len(c) else '–'} | {f'{cb.mean():+.1f}¢' if len(c) else '–'} | "
            f"{roi} | {size} |")


def logit(p):
    p = np.clip(np.asarray(p, float), 0.01, 0.99)
    return np.log(p / (1 - p))


def fit(X, y) -> tuple[np.ndarray, np.ndarray]:
    """Logistic regression without intercept: weights and standard errors."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(X.shape[1])
        s = np.linalg.solve(H, X.T @ (y - p))
        b += s
        if np.abs(s).max() < 1e-9:
            break
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


def series_stats(d: pd.DataFrame) -> dict | None:
    """Measures M2-M4 on settled series, one side each."""
    d = d[d["won"].isin([0.0, 1.0]) & d["p_model"].notna() & d["market_mid"].between(0.01, 0.99)]
    d = d.sort_values("team").drop_duplicates(["venue", "event"])
    if len(d) < 20:
        return {"n": len(d)}
    y = d["won"].to_numpy(float)
    ll = lambda p: -(y * np.log(np.clip(p, .01, .99)) + (1 - y) * np.log(np.clip(1 - p, .01, .99)))
    m, o, b = (ll(d[c].to_numpy(float)) for c in ("market_mid", "p_model", "p_blend"))
    day = d["start"].dt.date
    w, se = fit(np.c_[logit(d["market_mid"]), logit(d["p_model"])], y)
    sm, sb = fit(logit(d["p_model"])[:, None], y), fit(logit(d["p_blend"])[:, None], y)
    diff = lambda a, c: h42.boot_mean(a - c, np.ones(len(d)), day, 0.90, 4000)
    return {"n": len(d), "market": m.mean(), "model": o.mean(), "blend": b.mean(), "gain_blend": diff(m, b), "gain_model": diff(m, o),
            "slope_model": (sm[0][0], sm[1][0]), "slope_blend": (sb[0][0], sb[1][0]), "weight_model": (w[1], se[1]), "weight_mid": (w[0], se[0])}


def paired(C: pd.DataFrame, R: pd.DataFrame, P: pd.DataFrame, RP: pd.DataFrame, names=("primary", "reference")) -> list[str]:
    """The two models on the same matches and markets (part N): which one is better, model alone and blended with the price."""
    out = [f"| Venue | Leagues | Series | {names[0].capitalize()} / {names[1]}: model log loss | Primary better by | Blend log loss | Primary's blend better by |", "|---|---|---|---|---|---|---|"]
    ll = lambda p, y: -(y * np.log(np.clip(p, .01, .99)) + (1 - y) * np.log(np.clip(1 - p, .01, .99)))
    if len(C) and len(R):
        j = C.merge(R[["venue", "market", "team", "p_model", "p_blend"]], on=["venue", "market", "team"], suffixes=("", "_r"))
        j = j[j["won"].isin([0.0, 1.0]) & j["p_model"].notna() & j["p_model_r"].notna() & ~j["opener"].astype(bool)]
        j = j.sort_values("team").drop_duplicates(["venue", "event"])
        for (v, maj), d in j.groupby(["venue", "major"]):
            y, day, cell = d["won"].to_numpy(float), d["start"].dt.date, []
            for c in ("p_model", "p_blend"):
                a, b = (ll(d[k].astype(float).to_numpy(), y) for k in (c, c + "_r"))
                x, lo, hi = h42.boot_mean(b - a, np.ones(len(d)), day, 0.90, 4000)
                cell += [f"{a.mean():.4f} / {b.mean():.4f}", f"{x:+.4f} [{lo:+.4f}, {hi:+.4f}]" if len(d) >= 20 else "too few"]
            out.append(f"| {v} | {'major' if maj else 'minor'} | {len(d)} | " + " | ".join(cell) + " |")
    out += ["", "| Group | Bets | CLV vs mid | CLV vs bid | ROI, flat | Median $ within 1¢ | $50 or more |", "|---|---|---|---|---|---|---|"]
    k = lambda d: set(zip(d["venue"], d["event"], d["team"])) if len(d) else set()
    a, b = k(P), k(RP)
    for v in ("kalshi", "polyus"):
        for n, d, other in ((names[0], P, b), (names[1], RP, a)):
            d = d[d["venue"] == v] if len(d) else d
            both = np.array([x in other for x in zip(d["venue"], d["event"], d["team"])], bool) if len(d) else None
            out.append(bets_line(f"{v}, {n}: all picks", d))
            if len(d):
                out.append(bets_line(f"{v}, {n}: only this model picked it", d[~both]))
    return out


def fixed_6h(cons: pd.DataFrame, min_edge: float = 0.06) -> pd.DataFrame:
    """Part K shadow (b): the same rule at one fixed time, about 6 h before the start."""
    if cons.empty:
        return cons
    new = [c for c in ("bo_unknown", "started", "guard_failed") if c in cons]  # guards added on 2026-12-24
    g = ~cons[["opener", "reg_bo5", "busy_team", "stale_team", "bo2", "major", "unconfirmed", *new]].fillna(False).astype(bool).any(axis=1)
    d = cons[g & (cons["edge"] >= min_edge) & cons["yes_cost"].between(0.02, 0.98) & cons["venue"].isin(["kalshi", "polyus"])]
    return d.sort_values("edge", ascending=False).drop_duplicates(["venue", "event"])


def listing(q: pd.DataFrame, cons: pd.DataFrame) -> list[str]:
    """Per venue and month: hours before the start a match is listed and first quoted, and who is first (A5)."""
    if q.empty or cons.empty:
        return ["No matches yet."]
    w = q[q["kind"].isin(MATCH_KINDS)].groupby("market").agg(
        opened=("opened", "first"), seen=("first_seen", "first"), two=("first_two_sided", "last"))
    c = cons[cons["venue"].isin(["kalshi", "polyus"])].drop_duplicates(["venue", "market"]).merge(w, left_on="market", right_index=True)
    c["pair"] = [tuple(sorted(map(str, k))) for k in zip(c["team_key"], c["opp_key"])]
    c["day"] = (c["start"] - pd.Timedelta(hours=6)).dt.date
    m = c.groupby(["venue", "pair", "day"]).agg(start=("start", "first"), major=("major", "first"), opened=("opened", "min"),
                                                 seen=("seen", "min"), two=("two", "min")).reset_index()
    m["month"] = m["start"].dt.strftime("%Y-%m")
    h = lambda a, b: (a - b).dt.total_seconds() / 3600
    m["listed_h"], m["two_h"] = h(m["start"], m[["opened", "seen"]].min(axis=1)), h(m["start"], m["two"])
    out = ["| Month | Leagues | Venue | Matches | Listed, h before start (median) | First two-sided quote, h before (median) |", "|---|---|---|---|---|---|"]
    for (mo, maj, v), d in m.groupby(["month", "major", "venue"]):
        out.append(f"| {mo} | {'major' if maj else 'minor'} | {v} | {len(d)} | {d['listed_h'].median():.0f} | {d['two_h'].median():.0f} |")
    k, u = m[m["venue"] == "kalshi"], m[m["venue"] == "polyus"]
    j = u.merge(k, on=["pair", "day"], how="left", suffixes=("", "_k"))
    j["first"] = j["seen_k"].isna() | (j["listed_h"] > j["listed_h_k"])
    j["first_q"] = j["two"].notna() & (j["two_k"].isna() | (j["two"] < j["two_k"]))
    out += ["", "| Month | Leagues | Polymarket US matches | Listed there first | Quoted there first |", "|---|---|---|---|---|"]
    for (mo, maj), d in j.groupby(["month", "major"]):
        out.append(f"| {mo} | {'major' if maj else 'minor'} | {len(d)} | {d['first'].mean():.0%} | {d['first_q'].mean():.0%} |")
    return out + ["", "2026, July to October, minor leagues: listed a median of 42–72 h before; Polymarket US listed first in 53–81% and quoted first in "
                  "71–81% of matches on both venues. If the last column falls, the early-listing edge is going away."]


def report(now: pd.Timestamp, since: pd.Timestamp = SEASON, read_h42: bool = True) -> tuple[str, dict]:
    q = quotes(since, now)
    Q, starts = Quotes(q), real_starts(since)
    P0, S0 = load_paper("picks", "settled", Q, starts), load_paper("shadow_picks", "shadow_settled", Q, starts)  # at the signal price
    P, S = at_fill(P0), at_fill(S0)  # main result: at the price about 2 minutes later
    C = load_paper("considered", "considered_settled", Q, starts)
    L = [f"# lolbot weekly summary, {now:%Y-%m-%d}", "", f"Season to date since {since:%Y-%m-%d}. Paper only. CLV = closing price minus cost with the fee; "
         "90% intervals over match days. Rules and thresholds: docs/strategy_2027.md.", ""]
    from lolbot.market_types import line, recent
    if new := recent():
        L += ["## New market types", "", *[f"- {line(x)}" for x in new], ""]
    fm = REPORTS / "FIRST_MARKET.md"
    if fm.exists():
        L += [fm.read_text(encoding="utf-8").replace("# First", "## First", 1)]
    head = ["| Group | Bets | CLV vs mid | CLV vs bid | ROI, flat | Median $ within 1¢ | $50 or more |", "|---|---|---|---|---|---|---|"]
    L += ["## Primary picks", "", "**Main result: the price read from the order book about 2 minutes after the pick**, as in the backtest. The signal price is shown "
          "beside it. Picks without an offer at that moment, or whose book couldn't be read, count only in the signal rows.", "", *head]
    live = {True: "Kalshi quoting", False: "Kalshi not quoting (early)", None: "Kalshi unknown"}
    for v in ("kalshi", "polyus"):
        d = P[P["venue"] == v] if len(P) else P
        L.append(bets_line(v, d))
        if v == "polyus" and len(d):
            g = d["kalshi_live"].map(lambda x: None if pd.isna(x) else bool(x))
            L += [bets_line("– " + n, d[g.map(lambda x, k=k: x is k)]) for k, n in live.items()]
    for v in ("kalshi", "polyus"):
        d = P0[P0["venue"] == v] if len(P0) else P0
        L.append(bets_line(f"{v}, at the signal price", d))
    if len(P0):
        w = P0["fill"].value_counts().to_dict()
        L += ["", f"Second look at {len(P0)} picks: {w.get('ok', 0)} bought, {w.get('no offer', 0)} without an offer, {w.get('not read', 0)} not read. "
              + (f"Median delay {P['delay_s'].median():.0f} s, price {100 * (P['price'] - P['price_signal']).mean():+.1f}¢ from the signal on average (the backtest assumes +1¢)." if len(P) else "")]
    L += ["", "## Shadows (never picks)", "", *head]
    if len(S):
        for (b, op), d in S.groupby(["book", "opener"]):
            L.append(bets_line(f"{b}{', season openers' if op else ''}", d))
    else:
        L.append(bets_line("major leagues", S))
    six = fixed_6h(C)
    for v in ("kalshi", "polyus"):
        L.append(bets_line(f"fixed 6 h rule, {v}", six[six["venue"] == v] if len(six) else six))
    if len(P):
        e = P[P["lead_h"] > 24]
        L.append(bets_line("picks 24–48 h before (half stake; full stake doubles their weight, not their ROI)", e))
    L += ["", "## Accuracy on every series (6 h before the start, bet or not)", "",
          "| Venue | Leagues | Series | Log loss market / model / blend | Blend better by | Model slope | Blend slope | Model weight (2026: 0.40) |", "|---|---|---|---|---|---|---|---|"]
    st: dict = {}
    if len(C):
        for (v, maj, op), d in C.groupby(["venue", "major", "opener"]):
            s = st[(v, maj, op)] = series_stats(d)
            nm = f"| {v} | {'major' if maj else 'minor'}{', openers' if op else ''} | {s['n']} "
            L.append(nm + "| too few | | | | |" if "market" not in s else nm + f"| {s['market']:.4f} / {s['model']:.4f} / {s['blend']:.4f} | "
                     f"{s['gain_blend'][0]:+.4f} [{s['gain_blend'][1]:+.4f}, {s['gain_blend'][2]:+.4f}] | " + " | ".join(f"{a:.2f} ± {1.645 * b:.2f}" for a, b in (s["slope_model"], s["slope_blend"], s["weight_model"])) + " |")
    RP, RC = at_fill(load_paper("reference_picks", "reference_settled", Q, starts)), load_paper("reference_considered", "reference_considered_settled", Q, starts)
    if len(RC) or len(RP):
        L += ["", "## Primary model against the reference model (same matches; openers left out)", "", *paired(C, RC, P, RP)]
    LQ, LC = at_fill(load_paper("lineup_picks", "lineup_settled", Q, starts)), load_paper("lineup_considered", "lineup_considered_settled", Q, starts)
    if len(LC) or len(LQ):
        L += ["", "## Primary model against the line-up shadow (likeliest line-ups instead of last line-up plus moves; never a bet)", "", *paired(C, LC, P, LQ, ("primary", "lineup shadow"))]
    L += ["", "## Could the picks have been filled?", ""]
    B = pd.concat([x for x in (P0, S0.assign(venue="polyus, shadow") if len(S0) else S0) if len(x)], ignore_index=True) if len(P0) or len(S0) else P0
    if len(B):
        L += ["| Venue | Picks | Book read | $ at the price (median) | within 1¢ | within 2¢ | 10 min later still within 1¢ | $ within 1¢ of that offer |", "|---|---|---|---|---|---|---|---|"]
        for v, d in B.groupby("venue"):
            u = [pd.to_numeric(d.get(f"usd_{c}c"), errors="coerce") for c in (0, 1, 2)]
            nx = []
            for r in d.itertuples():
                x = Q.after(r.route_market, r.ts)
                if x is None:
                    nx.append((False, np.nan)); continue
                yes = r.route != "no_opponent" and r.outcome_index == 0 or r.venue == "kalshi" and r.route == "direct"
                ask = x["ask"] if yes else 1 - x["bid"]
                nx.append((ask <= r.price + 0.01 + 1e-9, x["yes_1c" if yes else "no_1c"]))
            L.append(f"| {v} | {len(d)} | {u[1].notna().mean():.0%} | " + " | ".join(f"${x.median():.0f}" for x in u) +
                     f" | {np.mean([x[0] for x in nx]):.0%} | ${pd.Series([x[1] for x in nx], dtype=float).median():.0f} |")
    else:
        L.append("No picks yet.")
    L += ["", "## Capacity per market: dollars on offer within 1¢ of the best price", ""]
    if len(q):
        w = q[q["kind"].isin(MATCH_KINDS)].copy()
        w["h"] = (w["start"] - w["ts"]).dt.total_seconds() / 3600
        w = w[w["h"] >= 0.5]
        if len(C):
            w["leagues"] = w["market"].map(C.drop_duplicates("market").set_index("market")["major"]).map({True: "major", False: "minor"}).fillna("unmapped")
        else:
            w["leagues"] = "unmapped"
        w["lead"] = pd.cut(w["h"], [0, 6, 24, 48, 1e6], labels=["0.5–6 h", "6–24 h", "24–48 h", "over 48 h"])
        w["usd"] = w[["yes_1c", "no_1c"]].mean(axis=1)
        m = w.groupby(["venue", "leagues", "lead", "market"], observed=True)["usd"].median().reset_index()
        L += ["| Venue | Leagues | Before the start | Markets | Median | Share with $50 or more |", "|---|---|---|---|---|---|"]
        for (v, l, b), d in m.groupby(["venue", "leagues", "lead"], observed=True):
            L.append(f"| {v} | {l} | {b} | {len(d)} | ${d['usd'].median():.0f} | {(d['usd'] >= 50).mean():.0%} |")
        fc = q.loc[(q["venue"] == "polyus") & q["fee_coefficient"].notna()].groupby("fee_coefficient")["market"].nunique().to_dict()
    else:
        L.append("No match markets logged yet."); fc = {}
    L += ["", "## Polymarket US fee", "", f"Fee coefficient on the logged markets: {fc or 'none logged yet'}. The picks assume 0.11 (app, under $10,000 a month)."
          + (" **Different from 0.11: check docs.polymarket.us/fees.**" if any(abs(k - 0.11) > 1e-9 for k in fc) else "")]
    L += ["", "## Who lists first", "", *listing(q, C)]
    L += ["", "## H42, early listings", ""]
    if read_h42:
        L += h42.read(P, PAPER / "h42_reads.json", now)
    L += ["", "The group figures above are descriptive. H42 is decided only by the two reads."]
    return "\n".join(L) + "\n", {"P": P, "S": S, "P0": P0, "S0": S0, "C": C, "stats": st, "six": six}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--since", default=None)
    a = ap.parse_args(argv)
    now = pd.Timestamp.now(tz="UTC")
    since = pd.Timestamp(a.since, tz="UTC") if a.since else SEASON
    if a.compact:
        quotes(now + pd.Timedelta(days=1), now)
        return 0
    text, _ = report(now, since)
    REPORTS.mkdir(parents=True, exist_ok=True)
    f = REPORTS / f"weekly_{now:%Y-%m-%d}.md"
    f.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
