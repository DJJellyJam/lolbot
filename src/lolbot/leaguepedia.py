"""Leaguepedia (lol.fandom.com) public Cargo API client: rosters, schedules, lineups.

Read-only. Anonymous Cargo queries are rate limited hard (1 req/s got us blocked), so this
waits PACE seconds between requests and backs off for minutes when told "ratelimited".
If the user has created a Leaguepedia bot password (Special:BotPasswords, read-only
grants), it signs in with it and uses the shorter PACE_LOGGED_IN. Credentials are read
from %USERPROFILE%\.lolbot\leaguepedia.json ({"username": "Name@botname", "password":
"..."}) or LOLBOT_LP_USER / LOLBOT_LP_PASSWORD; never from the repo. 500 rows per request; results saved under data/leaguepedia/.
Tables used:

  RosterChanges      dated joins/leaves (offseason signings, promotions, benchings)
  MatchSchedule      upcoming and past matches with BestOf and UTC start time
  ScoreboardPlayers  per-game lineups and results, posted within hours of a game

    python -m lolbot.leaguepedia rosterchanges [--since 2023-06-01]
    python -m lolbot.leaguepedia schedule [--since 2026-12-01]
"""
from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from lolbot.fsio import write_json, write_parquet

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "leaguepedia"
API = "https://lol.fandom.com/api.php"
UA = {"User-Agent": "lolbot-research/0.1 (read-only; esports statistics research)"}
PACE = 10.0  # seconds between requests, anonymous
PACE_LOGGED_IN = 2.0
SECRETS = Path(os.environ.get("LOLBOT_SECRETS", Path.home() / ".lolbot"))
TURNS = ROOT / "data" / "status"
BACKGROUND = False       # set by long unattended downloads: they give way to every other program
DEADLINE = None          # time.monotonic() value: a request that would have to wait past it fails instead (recent_schedule)
RECENT_BUDGET_S = 150    # the paper-picks task is stopped after 9 minutes; its schedule refresh must leave time for the picks
YIELD_S = 90.0           # a background request waits until the scheduled tasks have been silent this long
_last = [0.0]
_session: dict = {}


def _age(name: str) -> float:
    try:
        return time.time() - (TURNS / name).stat().st_mtime
    except OSError:
        return 1e9


def take_turn() -> None:
    """Request pacing shared by all programs on this machine. Scheduled tasks go first: each of their requests leaves a
    time stamp, and background downloads wait while one is fresh. Never fails a task: a stamp that can't be written is ignored."""
    while BACKGROUND and 0 <= _age("leaguepedia_scheduled") < YIELD_S:
        time.sleep(5)
    for _ in range(100):
        wait = max(_session["pace"] - (time.monotonic() - _last[0]), PACE_LOGGED_IN - max(_age("leaguepedia_any"), 0))
        if wait <= 0:
            break
        time.sleep(wait)
    _last[0] = time.monotonic()
    for n in ("leaguepedia_any",) if BACKGROUND else ("leaguepedia_any", "leaguepedia_scheduled"):
        try:
            TURNS.mkdir(parents=True, exist_ok=True)
            (TURNS / n).touch()
        except OSError:
            pass


def _pause(seconds: float) -> None:
    if DEADLINE is not None and time.monotonic() + seconds > DEADLINE:
        raise RuntimeError("Leaguepedia didn't answer in the time allowed")
    time.sleep(seconds)


def _timeout() -> float:
    if DEADLINE is None:
        return 60
    left = DEADLINE - time.monotonic()
    if left <= 0:
        raise RuntimeError("Leaguepedia didn't answer in the time allowed")
    return min(60, max(left, 1))


def _credentials() -> tuple[str, str] | None:
    u, p = os.environ.get("LOLBOT_LP_USER"), os.environ.get("LOLBOT_LP_PASSWORD")
    if u and p:
        return u, p
    f = SECRETS / "leaguepedia.json"
    if f.exists():
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("username") and d.get("password"):
            return d["username"], d["password"]
    return None


def _opener():
    """A cookie-keeping opener, signed in with the bot password when one is configured."""
    if "opener" in _session:
        return _session["opener"]
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    _session.update(opener=op, pace=PACE, user=None)
    cred = _credentials()
    if cred:
        try:
            q = {"action": "query", "meta": "tokens", "type": "login", "format": "json"}
            with op.open(urllib.request.Request(API + "?" + urllib.parse.urlencode(q), headers=UA), timeout=_timeout()) as r:
                tok = json.load(r)["query"]["tokens"]["logintoken"]
            body = urllib.parse.urlencode({"action": "login", "lgname": cred[0], "lgpassword": cred[1],
                                           "lgtoken": tok, "format": "json"}).encode()
            with op.open(urllib.request.Request(API, data=body, headers=UA), timeout=_timeout()) as r:
                res = json.load(r).get("login", {})
            if res.get("result") == "Success":
                _session.update(pace=PACE_LOGGED_IN, user=res.get("lgusername"))
                print(f"  Leaguepedia: signed in as {res.get('lgusername')} (bot password)", flush=True)
            else:
                print(f"  Leaguepedia: bot-password sign-in failed ({res.get('result')}: "
                      f"{res.get('reason', '')}); continuing anonymously", file=sys.stderr, flush=True)
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as e:
            print(f"  Leaguepedia: sign-in error ({e}); continuing anonymously", file=sys.stderr, flush=True)
    return op


def cargo(tables: str, fields: str, where: str = "", order_by: str = "", join_on: str = "",
          page: int = 500, max_rows: int = 200_000) -> list[dict]:
    """All rows of a Cargo query, paged with offset."""
    rows, offset, backoff, limited = [], 0, 120.0, 0
    while offset < max_rows:
        q = {"action": "cargoquery", "format": "json", "tables": tables, "fields": fields,
             "limit": page, "offset": offset}
        if where:
            q["where"] = where
        if order_by:
            q["order_by"] = order_by
        if join_on:
            q["join_on"] = join_on
        url = API + "?" + urllib.parse.urlencode(q)
        op = _opener()
        for attempt in range(5):
            take_turn()
            try:
                with op.open(urllib.request.Request(url, headers=UA), timeout=_timeout()) as r:
                    d = json.load(r)
                break
            except (urllib.error.URLError, TimeoutError, ValueError) as e:
                if attempt == 4:
                    raise RuntimeError(f"Leaguepedia request failed: {e}")
                _pause(15 * (attempt + 1))
        if "error" in d:
            if "ratelimit" in json.dumps(d["error"]).lower():
                limited += 1
                if limited > 8:
                    raise RuntimeError("Leaguepedia keeps rate limiting; try again later")
                # Adaptive pace: slow down for the rest of the session (never past anonymous PACE).
                _session["pace"] = min(PACE, _session.get("pace", PACE) * 1.5)
                print(f"  rate limited at offset {offset}; waiting {backoff:.0f}s, "
                      f"then {_session['pace']:.1f}s between requests", flush=True)
                _pause(backoff)
                backoff = min(backoff * 2, 1800)
                continue
            raise RuntimeError(f"Leaguepedia error: {d['error']}")
        backoff, limited = 120.0, 0
        batch = [x["title"] for x in d.get("cargoquery", [])]
        rows.extend(batch)
        print(f"  {tables}: {len(rows):,} rows", flush=True)
        if len(batch) < page:
            break
        offset += page
    return rows


def roster_changes(since: str) -> pd.DataFrame:
    roles = "','".join(["Top", "Jungle", "Mid", "Bot", "Support"])
    rows = cargo("RosterChanges", "Date_Sort,Player,Team,Direction,Role,RoleModifier,Status",
                 where=f"Date_Sort >= '{since}' AND Role IN ('{roles}')", order_by="Date_Sort")
    df = pd.DataFrame(rows).rename(columns={"Date Sort": "date", "Player": "player", "Team": "team",
                                            "Direction": "direction", "Role": "role",
                                            "RoleModifier": "role_modifier", "Status": "status"})
    df = df.drop(columns=[c for c in df.columns if c.endswith("__precision")])
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    return df


def schedule(since: str, until: str | None = None) -> pd.DataFrame:
    w = f"DateTime_UTC >= '{since}'" + (f" AND DateTime_UTC < '{until}'" if until else "")
    rows = cargo("MatchSchedule", "Team1,Team2,DateTime_UTC,BestOf,OverviewPage,Winner,Team1Score,Team2Score,MatchId,FF,IsNullified",
                 where=w, order_by="DateTime_UTC")
    df = pd.DataFrame(rows).rename(columns={"DateTime UTC": "start", "OverviewPage": "tournament"})
    df = df.drop(columns=[c for c in df.columns if c.endswith("__precision")])
    if "start" in df:
        df["start"] = pd.to_datetime(df["start"], utc=True, errors="coerce")
    return df


SCHED_COLS = ("Team1", "Team2", "start", "BestOf", "tournament", "Winner", "Team1Score", "Team2Score", "MatchId", "FF", "IsNullified")


def schedule_faults(df: pd.DataFrame, old: pd.DataFrame | None, since: pd.Timestamp, until: pd.Timestamp) -> str | None:
    """Why a new schedule can't be trusted: a column is gone, times can't be read, or many matches of the last one have disappeared."""
    gone = [c for c in SCHED_COLS if c not in df]
    if gone:
        return f"columns missing: {gone}"
    if not len(df):
        return "no matches" if old is not None and len(old) else None
    if df["start"].isna().mean() > .05 or df["Team1"].isna().mean() > .5 or df["MatchId"].isna().mean() > .05:
        return "start times, teams or match ids can't be read"
    if old is not None and len(old) and "MatchId" in old:
        o = set(old.loc[(old["start"] >= since + pd.Timedelta(days=1)) & (old["start"] < until - pd.Timedelta(days=1)), "MatchId"].dropna())
        lost = o - set(df["MatchId"])
        if len(lost) > max(5, .2 * len(o)):
            return f"{len(lost)} of {len(o)} matches of the last schedule are gone"
    return None


def stamp_file(out: Path | None = None) -> Path:
    return (out or OUT) / "schedule_recent.json"


def recent_schedule(now: pd.Timestamp | None = None, budget_s: float = RECENT_BUDGET_S) -> pd.DataFrame:
    """Schedule of the last 10 and next 4 days -> schedule_recent.parquet, then the time of this successful refresh ->
    schedule_recent.json (the picks need it: live.load_schedule). Raises without touching either when the answer is missing or incomplete;
    an answer that lost many matches is accepted when a second request says the same."""
    global DEADLINE
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    since, until = (now - pd.Timedelta(days=10)).floor("D"), (now + pd.Timedelta(days=4)).floor("D")
    f = OUT / "schedule_recent.parquet"
    try:
        old = pd.read_parquet(f) if f.exists() else None
    except Exception:  # unreadable: replaced below
        old = None
    ask = lambda: schedule(since.strftime("%Y-%m-%d"), until.strftime("%Y-%m-%d"))
    DEADLINE = time.monotonic() + budget_s
    try:
        df = ask()
        bad = schedule_faults(df, old, since, until)
        if bad and "are gone" in bad:
            again = ask()
            if set(again["MatchId"]) == set(df["MatchId"]):
                print(f"  schedule: {bad}; a second answer says the same, accepted", flush=True)
                bad = None
            df = again
            bad = bad and schedule_faults(df, old, since, until)
        if bad:
            raise RuntimeError(f"schedule answer not usable: {bad}")
    finally:
        DEADLINE = None
    write_parquet(df, f)
    write_json({"refreshed": now.isoformat(timespec="seconds"), "matches": len(df)}, stamp_file())
    return df


def coach_changes(since: str) -> pd.DataFrame:
    rows = cargo("RosterChanges", "Date_Sort,Player,Team,Direction,Role,RoleModifier,Status",
                 where=f"Date_Sort >= '{since}' AND Role IN ('Coach','Head Coach')", order_by="Date_Sort")
    df = pd.DataFrame(rows).rename(columns={"Date Sort": "date", "Player": "coach", "Team": "team",
                                            "Direction": "direction", "Role": "role",
                                            "RoleModifier": "role_modifier", "Status": "status"})
    df = df.drop(columns=[c for c in df.columns if c.endswith("__precision")])
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    return df


def _clean(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    return df.drop(columns=[c for c in df.columns if c.endswith("__precision")])


def tournaments(year: int) -> pd.DataFrame:
    rows = cargo("Tournaments", "Name,OverviewPage,DateStart,Date,League,Region,TournamentLevel,IsQualifier,Split",
                 where=f"Year = '{year}'", order_by="DateStart")
    return _clean(rows)


def tournament_rosters(pages: list[str]) -> pd.DataFrame:
    out = []
    for i in range(0, len(pages), 25):  # keep the WHERE clause short
        chunk = "','".join(p.replace("'", "\\'") for p in pages[i:i + 25])
        out += cargo("TournamentRosters", "Team,OverviewPage,RosterLinks,Roles,Region",
                     where=f"OverviewPage IN ('{chunk}')")
    return _clean(out)


def team_redirects() -> pd.DataFrame:
    """Every alternative name Leaguepedia knows for a team (old names, short forms)."""
    return _clean(cargo("TeamRedirects", "AllName,OtherName,UniqueLine", max_rows=400_000))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["rosterchanges", "schedule", "season", "coaches", "recent"])
    ap.add_argument("--since", default=None)
    ap.add_argument("--until", default=None)
    ap.add_argument("--year", type=int, default=2027)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "recent":  # last 10 days of results (as far back as the daily scoreboards) + next days
        df = recent_schedule()
        print(f"recent schedule: {len(df):,} matches, {df['Winner'].notna().sum() if len(df) else 0} with results")
        return 0
    if a.what == "coaches":
        df = coach_changes(a.since or "2023-06-01")
        df.to_parquet(OUT / "coach_changes.parquet", index=False)
        print(f"coach changes: {len(df):,} rows")
        return 0
    if a.what == "season":
        t = tournaments(a.year)
        t.to_parquet(OUT / f"tournaments_{a.year}.parquet", index=False)
        print(f"tournaments {a.year}: {len(t)}")
        main_lv = t[(t["TournamentLevel"] == "Primary") & (t["IsQualifier"].astype(str) != "1")]
        r = tournament_rosters(main_lv["OverviewPage"].dropna().unique().tolist())
        r.to_parquet(OUT / f"tournament_rosters_{a.year}.parquet", index=False)
        print(f"rosters: {len(r)} team entries in {r['OverviewPage'].nunique() if len(r) else 0} tournaments")
        tr = team_redirects()
        tr.to_parquet(OUT / "team_redirects.parquet", index=False)
        print(f"team redirects: {len(tr)}")
        return 0
    if a.what == "rosterchanges":
        df = roster_changes(a.since or "2023-06-01")
        old = OUT / "roster_changes.parquet"
        if a.since and old.exists():  # incremental refresh: keep older rows, replace the window
            prev = pd.read_parquet(old)
            df = pd.concat([prev[prev["date"] < pd.Timestamp(a.since, tz="UTC")], df], ignore_index=True)
        df.to_parquet(old, index=False)
        print(f"roster changes: {len(df):,} rows {df['date'].min()} .. {df['date'].max()}")
        print(df["direction"].value_counts().to_dict(), df["role"].value_counts().head(8).to_dict())
    else:
        df = schedule(a.since or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"), a.until)
        df.to_parquet(OUT / "schedule.parquet", index=False)
        print(f"schedule: {len(df):,} matches {df['start'].min()} .. {df['start'].max()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
