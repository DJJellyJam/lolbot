"""JOB 1: Leaguepedia game scoreboards 2020-2025 into data/leaguepedia/history/ (never merged into the live tables).

One parquet per month and table, so a rerun resumes. Games first (needed for the missing-games table), then player rows.
Writes data/search/missing_games.csv after the games and again at the end. Hard stop: --stop HH:MM today or a full local time (2026-12-25T18:00).
"""
import argparse
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from lolbot import leaguepedia as LP                                        # noqa: E402
from lolbot.evaluate import MAJOR_LEAGUES                                   # noqa: E402
from lolbot.fsio import write_parquet                                       # noqa: E402
from lolbot.lp_bridge import GAME_FIELDS, KNOWN_LEAGUES, PLAYER_FIELDS, _champ_key, _league_token, _norm_cols  # noqa: E402

OUT = ROOT / "data" / "leaguepedia" / "history"
END = pd.Timestamp("2026-01-01", tz="UTC")


def log(*a):
    print(f"{datetime.now():%H:%M:%S}", *a, flush=True)


def month(table, fields, order, m0):
    m1 = m0 + pd.offsets.MonthBegin(1)
    out, t, step = [], m0, pd.Timedelta(days=31 if table == "ScoreboardGames" else 4)
    while t < m1:
        t2 = min(t + step, m1)
        w = f"DateTime_UTC >= '{t:%Y-%m-%d %H:%M:%S}' AND DateTime_UTC < '{t2:%Y-%m-%d %H:%M:%S}'"
        out.append(pd.DataFrame(LP.cargo(table, fields, where=w, order_by=order)))
        t = t2
    d = [x for x in out if len(x)]
    if not d:
        return pd.DataFrame({"GameId": []})
    d = _norm_cols(pd.concat(d, ignore_index=True))
    d["DateTime_UTC"] = pd.to_datetime(d["DateTime_UTC"], utc=True, errors="coerce")
    return d


def missing():
    lg = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("games_*.parquet"))], ignore_index=True)
    lg = lg[lg["GameId"].notna()].drop_duplicates("GameId")
    lg["champ_key"] = [_champ_key((str(a) + "," + str(b)).split(",")) for a, b in zip(lg["Team1Picks"], lg["Team2Picks"])]
    P = ROOT / "data" / "processed"
    og = pd.read_parquet(P / "games.parquet", columns=["gameid", "date", "league", "year"], filters=[("date", "<", END)])
    ch = pd.read_parquet(P / "player_games.parquet", columns=["gameid", "champion"], filters=[("date", "<", END)])
    og = og.merge(ch.groupby("gameid")["champion"].agg(_champ_key).rename("champ_key"), on="gameid")
    a = lg[lg["champ_key"].str.count(r"\|") == 9]
    m = a[["GameId", "DateTime_UTC", "champ_key"]].merge(og[["gameid", "date", "champ_key", "league"]], on="champ_key")
    m["gap"] = (m["DateTime_UTC"] - m["date"]).abs()
    m = m[m["gap"] <= pd.Timedelta(hours=36)].sort_values("gap").drop_duplicates("GameId").drop_duplicates("gameid")
    lg["tok"] = lg["OverviewPage"].map(_league_token)
    lg = lg.merge(m[["GameId", "gameid", "league"]], on="GameId", how="left")
    learned = lg.dropna(subset=["league"]).groupby("tok")["league"].agg(lambda s: s.value_counts().index[0]).to_dict()
    lg["oe_league"] = lg["tok"].map({**KNOWN_LEAGUES, **learned})
    lg["year"] = lg["DateTime_UTC"].dt.year
    lg["no_picks"] = lg["champ_key"].str.count(r"\|") != 9
    lg["scope"] = ["not covered by OE" if pd.isna(x) else "major" if x in MAJOR_LEAGUES else "minor" for x in lg["oe_league"]]
    lg["name"] = lg["oe_league"].fillna(lg["tok"])
    t = (lg.assign(missing=lg["gameid"].isna()).groupby(["year", "scope", "name"])
           .agg(lp_games=("GameId", "size"), missing=("missing", "sum"), missing_no_picks=("no_picks", "sum")).reset_index())
    t["missing_pct"] = (100 * t["missing"] / t["lp_games"]).round(1)
    un = og[~og["gameid"].isin(m["gameid"])].groupby("year").size()
    t.to_csv(ROOT / "data" / "search" / "missing_games.csv", index=False)
    write_parquet(lg[lg["gameid"].isna()].drop(columns=["champ_key"]), OUT / "not_in_oe.parquet")
    log("missing-games table: ", len(lg), "Leaguepedia games,", int(lg["gameid"].isna().sum()), "not in OE; OE games not found on Leaguepedia by year:", un.to_dict())
    print(t.groupby(["year", "scope"])[["lp_games", "missing"]].sum().to_string(), flush=True)


def polite():
    """Slower than the live client (its 2 s pace hit the rate limit), and silent while the update watcher asks (minutes x3-x5)."""
    LP.PACE_LOGGED_IN, LP.PACE, LP.BACKGROUND = 8.0, 20.0, True  # gives way to scheduled tasks (LP.take_turn)
    opener = LP._opener

    def wrapped():
        while datetime.now().minute % 10 in (3, 4) or (datetime.now().minute % 10 == 2 and datetime.now().second > 40):
            time.sleep(5)
        return opener()
    LP._opener = wrapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop", default="15:30")
    a = ap.parse_args()
    polite()
    stop = datetime.fromisoformat(a.stop) if "T" in a.stop else datetime.combine(datetime.now().date(), datetime.strptime(a.stop, "%H:%M").time())
    OUT.mkdir(parents=True, exist_ok=True)
    months = pd.date_range("2020-01-01", "2025-12-01", freq="MS", tz="UTC")
    failed = []
    for table, fields, order, pre in (("ScoreboardGames", GAME_FIELDS, "DateTime_UTC,GameId", "games"),
                                      ("ScoreboardPlayers", PLAYER_FIELDS, "DateTime_UTC,GameId,Side,Role", "players")):
        for rnd in range(2):  # the second round retries failed months
            for m0 in months[::-1]:
                f = OUT / f"{pre}_{m0:%Y-%m}.parquet"
                if f.exists():
                    continue
                if datetime.now() >= stop:  # a finished month is stored, so a rerun goes on from here
                    log("STOP: time limit;", pre, "incomplete")
                    break
                try:
                    d = month(table, fields, order, m0)
                    write_parquet(d, f)
                    log(pre, f"{m0:%Y-%m}", len(d), "rows")
                except Exception as e:  # logged and skipped; retried in round 2
                    failed.append(f"{pre} {m0:%Y-%m}")
                    log("FAILED", pre, f"{m0:%Y-%m}", repr(e))
                    time.sleep(60)
        try:
            missing()
        except Exception:
            log("missing-games table failed\n" + traceback.format_exc())
    log("DONE. Failed at least once:", failed or "none", "; months stored:", len(list(OUT.glob("games_*"))), "games,", len(list(OUT.glob("players_*"))), "players")


if __name__ == "__main__":
    main()
