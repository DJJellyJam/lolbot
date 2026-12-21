"""Match Kalshi / Polymarket match markets to Oracle's Elixir series.

Team names differ between sources ("VfB eSports" vs "VfB Stuttgart eSports"), so
each market is matched to the OE series starting within +-WINDOW of the market's
scheduled time whose two team names are most similar. The OE series start is
then used as the true match start (pre-match price cutoff) in backtests.

Output: data/markets/matched.parquet, one row per (venue, market) with the OE
series_id, the OE team_key the market's "yes"/outcome-0 side refers to, and a
match score. Unmatched markets are kept with series_id = NaN.

Usage:
    python -m lolbot.matching
"""
from __future__ import annotations

import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
MK = ROOT / "data" / "markets"

WINDOW = pd.Timedelta(hours=48)
MIN_TEAM_SIM = 0.6
MIN_PAIR_SIM = 0.72
MIN_MARGIN = 0.08

STOP = {"esports", "esport", "e", "sports", "gaming", "team", "club", "the", "gg", "fc",
        "lol", "league", "of", "legends", "sc", "ac", "e-sports"}


def norm(name: str | None) -> str:
    if not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = s.lower().replace("&", " and ").replace(".", "")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    toks = [t for t in s.split() if t not in STOP]
    return " ".join(toks) if toks else s.strip()


# Words that say which squad of an org it is; sharing only these proves nothing.
GENERIC = {"academy", "challengers", "youth", "rising", "prime", "blue", "red", "black",
           "white", "fenix", "talents", "next", "nxt", "2", "ii"}
# Document frequency of each word across OE team names; set by set_token_df().
_TOKEN_DF: dict[str, int] = {}
RARE_DF = 4          # a word used by <= this many OE team names is "distinctive"
RARE_SCORE = 0.85


def set_token_df(names) -> None:
    """Count, for each word, how many distinct OE team names contain it."""
    _TOKEN_DF.clear()
    for n in {norm(x) for x in names}:
        for t in set(n.split()):
            _TOKEN_DF[t] = _TOKEN_DF.get(t, 0) + 1


def _initials(s: str) -> str:
    return "".join(t[0] for t in s.split() if t)


def sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    ra = SequenceMatcher(None, a, b).ratio()
    ta, tb = set(a.split()), set(b.split())
    jac = len(ta & tb) / len(ta | tb)
    contain = 0.9 if (len(a) >= 3 and len(b) >= 3 and (a in b or b in a)) else 0.0
    nospace = 0.95 if a.replace(" ", "") == b.replace(" ", "") else 0.0
    # Sponsor renames keep a distinctive word: "oksavingsbank brion" ~ "hanjin brion".
    rare = 0.0
    if _TOKEN_DF:
        shared = [t for t in ta & tb if t not in GENERIC and len(t) >= 2
                  and 0 < _TOKEN_DF.get(t, 0) <= RARE_DF]
        # Squad words should agree ("x academy" vs plain "x"); when they don't, keep a
        # weaker score so the opponent's name and the time window must settle it
        # (e.g. market "Los Heretics" = OE "Team Heretics Academy").
        if shared:
            rare = RARE_SCORE if (ta & GENERIC) == (tb & GENERIC) else 0.7
    # Abbreviations: "omg" ~ "oh my god".
    abbr = 0.9 if (len(a) >= 2 and " " not in a and len(tb) >= 2 and a == _initials(b)) or \
                  (len(b) >= 2 and " " not in b and len(ta) >= 2 and b == _initials(a)) else 0.0
    return max(ra, jac, contain, nospace, rare, abbr)


def _series_index(series: pd.DataFrame) -> pd.DataFrame:
    s = series[["series_id", "start", "league", "team_a", "team_a_name", "team_b",
                "team_b_name", "best_of", "a_win"]].copy()
    s["na"] = s["team_a_name"].map(norm)
    s["nb"] = s["team_b_name"].map(norm)
    return s.sort_values("start").reset_index(drop=True)


def match_pair(s: pd.DataFrame, starts: np.ndarray, t: pd.Timestamp, x: str, y: str) -> dict:
    """Best OE series for teams (x, y) near time t. x is the market's 'yes' team."""
    if pd.isna(t):
        return {}
    lo = np.searchsorted(starts, (t - WINDOW).to_datetime64())
    hi = np.searchsorted(starts, (t + WINDOW).to_datetime64())
    if hi <= lo:
        return {}
    nx, ny = norm(x), norm(y)
    best, second = None, 0.0
    for i in range(lo, hi):
        r = s.iloc[i]
        same = (sim(nx, r.na), sim(ny, r.nb))
        swap = (sim(nx, r.nb), sim(ny, r.na))
        for (sx, sy), x_is_a in ((same, True), (swap, False)):
            score = (sx + sy) / 2
            if min(sx, sy) < MIN_TEAM_SIM:
                continue
            if best is None or score > best["score"]:
                if best is not None:
                    second = max(second, best["score"])
                best = {"series_id": r.series_id, "score": score, "x_is_a": x_is_a,
                        "oe_team_key": r.team_a if x_is_a else r.team_b,
                        "oe_team_name": r.team_a_name if x_is_a else r.team_b_name,
                        "oe_opp_name": r.team_b_name if x_is_a else r.team_a_name,
                        "oe_start": r.start, "oe_league": r.league}
            elif score > second:
                second = score
    if best is None or best["score"] < MIN_PAIR_SIM:
        return {}
    best["margin"] = best["score"] - second
    best["ambiguous"] = best["margin"] < MIN_MARGIN
    return best


def kalshi_events(k: pd.DataFrame) -> pd.DataFrame:
    """One row per Kalshi market with its opponent taken from the sibling market."""
    rows = []
    for ev, g in k.groupby("event"):
        teams = g["team"].tolist()
        series = g["series"].iloc[0] if "series" in g else "KXLOLGAME"
        # Per-map markets (KXLOLMAP-<match>-<game number>) are a separate venue.
        venue = "kalshi_map" if series == "KXLOLMAP" else "kalshi"
        gm = re.search(r"-(\d+)$", ev) if venue == "kalshi_map" else None
        for r in g.itertuples(index=False):
            others = [t for t in teams if t != r.team]
            rows.append({"venue": venue, "game_num": int(gm.group(1)) if gm else np.nan,
                         "market": r.ticker, "event": ev, "team": r.team,
                         "opponent": others[0] if others else None,
                         "time": r.occurrence, "result": r.result, "volume": r.volume})
    return pd.DataFrame(rows)


def poly_rows(p: pd.DataFrame) -> pd.DataFrame:
    # Yes/No outcome markets are not team-vs-team match winners.
    p = p[~p["team_0"].str.strip().str.lower().isin(["yes", "no"])]
    return pd.DataFrame({
        "venue": "polymarket", "market": p["market_id"].astype(str), "event": p["event_slug"],
        "team": p["team_0"].str.strip(), "opponent": p["team_1"].str.strip(),
        "time": p["game_start"].fillna(p["event_end"]),
        "result": np.where(p["final_0"] >= 0.99, "yes", np.where(p["final_0"] <= 0.01, "no", "other")),
        "volume": p["volume"], "event_title": p["event_title"],
    })


def polyus_rows(p: pd.DataFrame) -> pd.DataFrame:
    """Polymarket US match-winner markets (lolbot.polyus); YES = team_0 (the long side)."""
    st = p["settlement"]
    return pd.DataFrame({
        "venue": "polyus", "market": p["market"].astype(str), "event": p["event_slug"],
        "team": p["team_0"].str.strip(), "opponent": p["team_1"].str.strip(),
        "time": p["event_start"].fillna(p["game_start"]),
        "result": np.where(st >= 0.99, "yes", np.where(st <= 0.01, "no", "other")),
        "volume": p["volume"], "event_title": p["event_title"],
    })


def main() -> int:
    series = pd.read_parquet(PROC / "series.parquet")
    set_token_df(pd.concat([series["team_a_name"], series["team_b_name"]]).dropna().unique())
    s = _series_index(series)
    starts = s["start"].values.astype("datetime64[us]")
    frames = []
    if (MK / "kalshi_markets.parquet").exists():
        k = pd.read_parquet(MK / "kalshi_markets.parquet")
        # Team-winner series only; over/under, spread and prop series are matched elsewhere.
        k = k[k["series"].isin(["KXLOLGAME", "KXLOLMAP"])]
        frames.append(kalshi_events(k))
    if (MK / "poly_markets.parquet").exists():
        frames.append(poly_rows(pd.read_parquet(MK / "poly_markets.parquet")))
    if (MK / "polyus_markets.parquet").exists():
        frames.append(polyus_rows(pd.read_parquet(MK / "polyus_markets.parquet")))
    mk = pd.concat(frames, ignore_index=True)
    mk["time"] = pd.to_datetime(mk["time"], utc=True)

    # Each (venue, event, team pair) only needs matching once.
    cache: dict[tuple, dict] = {}
    out = []
    for r in mk.itertuples(index=False):
        key = (r.time, norm(r.team), norm(r.opponent))
        if key not in cache:
            cache[key] = match_pair(s, starts, r.time, r.team, r.opponent)
        out.append(cache[key])
    res = pd.concat([mk.reset_index(drop=True), pd.DataFrame(out)], axis=1)

    # Sanity: the market's own settlement should agree with the OE result.
    sr = series.set_index("series_id")
    a_win = sr["a_win"].reindex(res["series_id"]).values
    team_won = np.where(res["x_is_a"].fillna(True).astype(bool), a_win, 1 - a_win)
    res["oe_team_won"] = team_won
    res["result_agrees"] = np.where(res["result"].isin(["yes", "no"]) & ~np.isnan(team_won),
                                    (res["result"] == "yes") == (team_won == 1), np.nan)

    res.to_parquet(MK / "matched.parquet", index=False)
    for v, g in res.groupby("venue"):
        in_oe = g["time"] <= series["start"].max() + pd.Timedelta(hours=12)
        gm = g[in_oe]
        matched = gm["series_id"].notna()
        agree = gm.loc[matched, "result_agrees"].dropna()
        print(f"{v}: {len(g)} markets, {in_oe.sum()} within OE date range; "
              f"matched {matched.mean():.1%}; ambiguous {gm['ambiguous'].fillna(False).astype(bool).mean():.1%}; "
              f"settlement agrees with OE result {agree.mean():.1%} (n={len(agree)})")
    print(f"wrote {MK / 'matched.parquet'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
