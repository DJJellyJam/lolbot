"""Pre-freeze audit: every number and rule of docs/strategy_2027.md next to the value the live code really uses.

The left column is read out of the document with a pattern, the right one from the code: by calling it where possible, else from its
constants, the scheduled tasks or the source text. -> docs/freeze_audit_2027.md; exit 1 when one differs.

    python scripts/audit_strategy.py
"""
import inspect, json, re, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from lolbot import backtest, bmodel, daily, freshguard, h42, input_check, leaguepedia, live, lp_bridge, polyus, price_logger, season_report, series_shape
from lolbot import data, team_ids
from lolbot.evaluate import MAJOR_LEAGUES
from lolbot.matching import norm

R = Path(__file__).resolve().parents[1]
DOC = (R / "docs/strategy_2027.md").read_text(encoding="utf-8")
FLAT = re.sub(r"\s+", " ", DOC)
CFG = json.loads((R / "data/paper/strategy.json").read_text(encoding="utf-8"))
SRC = {n: inspect.getsource(m) for n, m in dict(live=live, daily=daily, report=season_report, guard=freshguard, logger=price_logger, lp=leaguepedia, h42=h42).items()}
PS = (R / "scripts/run_paper_picks.ps1").read_text(encoding="utf-8")
rows = []


def row(sec, rule, pattern, code, how, tol=0.0):
    """pattern: regular expression with one group per number; code: the same number of values."""
    m = re.search(pattern, FLAT)
    code = code if isinstance(code, (list, tuple)) else [code]
    doc = [g.replace("−", "-") for g in m.groups()] if m else ["NOT IN THE DOCUMENT"]
    if m:
        ok = len(doc) == len(code) and all((abs(float(d.replace(",", "")) - float(c)) <= tol + 1e-9) if isinstance(c, (int, float, np.floating)) and not isinstance(c, bool) else d.strip() == str(c)
                                           for d, c in zip(doc, code))
    else:
        ok = False
    rows.append((sec, rule, " / ".join(doc), " / ".join(f"{c:.4g}" if isinstance(c, (float, np.floating)) else str(c) for c in code), how, ok))


def fact(sec, rule, doc, ok, how, code=None):
    """A rule in words: `doc` must stand in the document, `ok` says whether the code does it."""
    there = doc in FLAT
    rows.append((sec, rule, doc if there else "NOT IN THE DOCUMENT: " + doc, code or ("yes" if ok else "NO"), how, bool(there and ok)))


def src(what, *text):
    return all(t in SRC[what] for t in text)


def num(what, pattern):
    m = re.search(pattern, SRC[what])
    return float(m.group(1)) if m else float("nan")


tasks = json.loads(subprocess.run(["powershell", "-NoProfile", "-Command", "Get-ScheduledTask -TaskName 'lolbot-*' | % { $t=$_; $t.Triggers | % { [pscustomobject]@{n=$t.TaskName;s=$_.StartBoundary;e=$_.Repetition.Interval;st=[string]$t.State} } } | ConvertTo-Json"],
                                  capture_output=True, text=True).stdout)
task = lambda n: [t for t in tasks if t["n"] == n]
K, U, RK, RU = CFG["venues"]["kalshi"], CFG["venues"]["polyus"], CFG["reference"]["venues"]["kalshi"], CFG["reference"]["venues"]["polyus"]
fee = lambda p: float(backtest.kalshi_fee(np.array([p]))[0])

# --- 1
fact("1", "Kalshi market", "`KXLOLGAME` series winner", src("live", '"series_ticker": "KXLOLGAME"'), "request in open_kalshi")
fact("1", "Polymarket US market", "`esports_match_winner` / `moneyline`", src("live", '("esports_match_winner", "moneyline")', '"seriesId": 33'), "filter in open_polyus")
row("1", "Kalshi fee rate, rounded up to the cent", r"ceil\(([\d.]+)·p·\(1−p\)\)", backtest.KALSHI_FEE_RATE, "backtest.kalshi_fee")
fact("1", "Kalshi fee at 50¢ and 20¢", "ceil(0.07·p·(1−p))", (fee(.5), fee(.2)) == (.02, .02), "called: 2¢ and 2¢", f"{fee(.5):.2f} / {fee(.2):.2f}")
row("1", "Polymarket US fee, app / API", r"taker fee ([\d.]+)·p·\(1−p\) \(app rate, conservative; the API rate ([\d.]+) is recorded too\)", [polyus.taker_fee(.5) * 4, polyus.API_TAKER_THETA], "polyus.taker_fee called; API cost logged as cost_api")
fact("1", "API cost is logged", "the API rate 0.0695 is recorded too", src("live", '"cost_api"', "API_TAKER_THETA"), "field cost_api of every row")
fact("1", "cheaper of two Kalshi routes", "or NO on the opponent's market at 1 − that market's YES bid", src("live", "alt = 1 - ob + float(kalshi_fee(np.array([1 - ob]))[0])", "use_alt = alt is not None and alt < cost"), "picks(); value checked by the dry run")
row("1", "Blend weights Kalshi (market, model)", r"on logits: ([\d.]+)·mid \+ ([\d.]+)·model \|", [K["w_market"], K["w_model"]], "strategy.json", 5e-4)
row("1", "Blend weights Polymarket US", r"\| ([\d.]+)·mid \+ ([\d.]+)·model \|", [U["w_market"], U["w_model"]], "strategy.json", 5e-4)
fact("1", "Scope", "minor leagues only (not in `evaluate.MAJOR_LEAGUES`)", K["scope"] == U["scope"] == RK["scope"] == RU["scope"] == "minor" and src("live", "r.league not in MAJOR_LEAGUES"), "strategy.json; picks()", ", ".join(sorted(MAJOR_LEAGUES)))
row("1", "Minimum edge, Kalshi and Polymarket US (¢)", r"(\d)¢ after the fee, \*\*measured on the YES cost\*\*.*?\| (\d)¢ after the fee \|", [100 * K["min_edge"], 100 * U["min_edge"]], "strategy.json")
fact("1", "Edge on the YES cost", "the cheaper route only lowers the booked price, it never creates a pick", src("live", "edge = p - cost", '"cost": round(float(alt if use_alt else cost), 4)'), "picks()")
row("1", "All-in cost limits (¢)", r"all-in cost between (\d+)¢ and (\d+)¢", [100 * num("live", r"and ([\d.]+) < cost < "), 100 * num("live", r"< cost < ([\d.]+)")], "picks()")
row("1", "Largest bid–ask spread (¢)", r"bid–ask spread of (\d+)¢ or less", [100 * live.MAX_SPREAD], "live.MAX_SPREAD")
fact("1", "The same spread limit in both venue branches", "spread of 15¢ or less", SRC["live"].count("r.ask - r.bid <= 0.15") == 2, "picks(): Kalshi and Polymarket US")
fact("1", "Sides", "both sides (YES ask or NO ask)", src("live", "sides = [(r.team, p_bl, r.ask + taker_fee(r.ask)), (r.opponent, 1 - p_bl, (1 - r.bid) + taker_fee(1 - r.bid))]"), "picks()")
fact("1", "Primary model", "`bavg`, \"B average\"", CFG["model"] == "bavg" and list(bmodel.MEMBERS) == ["lgb", "logit"], "strategy.json, bmodel.MEMBERS", CFG["model"])
row("1", "Calibration slopes Bo1, Bo3, Bo5", r"Bo1 ([\d.]+), Bo3 ([\d.]+), Bo5 ([\d.]+)", [bmodel.SLOPES[b] for b in (1, 3, 5)], "bmodel.SLOPES", 5e-4)
fact("1", "Reference model", "the previous model `trpr` runs beside it", CFG["reference"]["model"] == "trpr" and live.LIVE_NAME == "trpr", "strategy.json, live.LIVE_NAME", CFG["reference"]["model"])
row("1", "Reference weights (Kalshi, Polymarket US)", r"\(Kalshi ([\d.]+) / ([\d.]+), Polymarket US ([\d.]+) / ([\d.]+)\)", [RK["w_market"], RK["w_model"], RU["w_market"], RU["w_model"]], "strategy.json", 5e-4)
fact("1", "Reference has the same edge", "guards, edge and timing", all(v["min_edge"] == .06 for v in (RK, RU)), "strategy.json", "6¢")
row("1", "Entry window (h before the start)", r"`--min-lead ([\d.]+) --max-lead (\d+)`", [float(re.search(r"picks --min-lead ([\d.]+)", PS).group(1)), float(re.search(r"--max-lead (\d+)", PS).group(1))], "run_paper_picks.ps1")
row("1", "Checked every (min)", r"markets are checked every (\d+) minutes", [float(re.sub(r"\D", "", task("lolbot-paper-picks")[0]["e"]))], "Task Scheduler")
fact("1", "Half stake beyond 24 h", "The 24–48 h entries were weaker", src("live", "if lead > 24:\n                    frac *= 0.5"), "picks(); checked by the dry run", "×0.5 when lead > 24 h")
row("1", "Stake cap (% of a notional bankroll) and bankroll", r"capped at ([\d.]+)% of a notional (\d+)-unit", [100 * num("live", r"frac = min\(([\d.]+), max"), num("live", r'"--bankroll", type=float, default=([\d.]+)')], "picks(), main()")
fact("1", "Eighth Kelly", "eighth Kelly", num("live", r"max\(0.0, ([\d.]+) \* edge") == .125, "picks()", "0.125")
fact("1", "First edge per series and venue, then never again", "then never again on that venue", src("live", 'first_per_series([d for d in recs if d["pick"]], read_jsonl(pf))'), "log_track; checked by the dry run")
# --- 2
row("2.1", "Schedule window of the freshness guard (days)", r"Leaguepedia schedule \(last (\d+) days\)", [float(re.search(r"now - pd.Timedelta\(days=(\d+)\)", inspect.getsource(leaguepedia.recent_schedule)).group(1))], "leaguepedia.recent_schedule")
fact("2.1", "Freshness per team", "either team has a finished match on the Leaguepedia schedule", src("live", 'mk["team_key"].isin(late) | mk["opp_key"].isin(late)', 'mk["stale_team"], mk["busy_team"], n_miss = got') and src("live", "not r.stale_team"), "picks(), freshguard.missing")
row("2.2", "Season opener (weeks)", r"started its 2027 season less than (\d) weeks ago", [num("live", r"now - first\[\(lg, s.year\)\] < pd.Timedelta\(days=(\d+)\)") / 7], "live.opener_flags")
fact("2.3", "Regular-season Bo5 never picked", "Bo5 outside playoffs is never picked", src("live", 'mk["reg_bo5"] = (mk["best_of"] == 5) & ~mk["playoffs"].astype(bool)', "not r.reg_bo5"), "picks()")
row("2.4", "Schedule confirmation within (h)", r"same two teams within (\d+) h of the market's start", [num("live", r"schedule_league\(mk, idx, ahead, window_h=(\d+)\)")], "picks()")
doc_names = dict(re.findall(r"([\w ]+?) → ([\w ]+?)[;)]", re.sub(r"Ø", "O", FLAT[FLAT.index("(LUA Gaming →") + 1:FLAT.index("(LUA Gaming →") + 160])))
want = {"lua": "lua eclub", "los": "ls", "vivo keyd stars": "keyd stars", "los heretics": "heretics academy", "drx": "kiwoom drx"}
extra = {k: v for k, v in live.MANUAL_NAMES.items() if want.get(k) != v}
fact("2.4", "Verified renames", "LUA Gaming → LUA EClub; LOS → LØS; Vivo Keyd Stars → Keyd Stars; Los Heretics → Team Heretics Academy; DRX → Kiwoom DRX", all(live.MANUAL_NAMES.get(k) == v for k, v in want.items()) and set(extra) <= {"los heretics old"}, "live.MANUAL_NAMES", f"{len(live.MANUAL_NAMES)} entries" + (f", also {extra}" if extra else ""))
row("2.4", "Joining a team listed twice: shared players", r"only if the two share at least (\d) players", [team_ids.MIN_SHARED], "team_ids.MIN_SHARED")
fact("2.4", "Joining a team listed twice: switched on", "**joined to that ID** (one history)", data.JOIN_NAMES and "if JOIN_NAMES:" in inspect.getsource(data.main), "data.JOIN_NAMES")
fact("2.1", "Matches OE never gets: repair off", "The second repair (keeping matches OE never gets) stays off", data.KEEP_STAND_INS is None, "data.KEEP_STAND_INS")
row("2.5", "Uncovered competitions block for (days)", r"trip the freshness guard for (\d) days", [freshguard.UNCOVERED_DAYS], "freshguard.UNCOVERED_DAYS")
row("2.6", "Busy team: still playing, scheduled up to (h) ago", r"no result yet, scheduled up to (\d+) h ago", [num("live", r'sched\["start"\] > now - pd.Timedelta\(hours=(\d+)\)')], "live.busy_matches")
fact("2.7", "Bo2 never picked", "**Bo2** (part K): never picked", src("live", "not r.bo2"), "picks(); checked by the dry run (--force-bo2)")
row("2.8", "Input alarm: missing in under (%) of the backtest", r"missing in under (\d+)% of the backtest", [100 * input_check.RARE], "input_check.RARE")
fact("2.8", "Input alarm blocks the match", "**Input alarm**", src("live", "and not off)", "off = (model, frozenset((r.team_key, r.opp_key))) in alarm"), "picks(); checked by the dry run")
row("2.9", "Schedule: no picks when the last successful refresh is older than (h)", r"more than (\d+) hours old, matches are logged", [live.SCHED_MAX_AGE_H], "live.SCHED_MAX_AGE_H; tests/test_failures.py")
fact("2.9", "Every refresh stores its time, a bad answer doesn't", "doesn't count as a refresh", "stamp_file()" in inspect.getsource(leaguepedia.recent_schedule) and "recent_schedule()" in inspect.getsource(leaguepedia.main), "leaguepedia.recent_schedule; tests")
fact("2.10", "A guard that can't run blocks every match", "**A guard that can't run means no pick**", src("live", 'mk["guard_failed"] = bool(problems)', "not r.guard_failed"), "picks(); each guard crashed in tests/test_failures.py")
fact("2.11", "Moved, cancelled and unclear matches", "never picked while it is being played", src("live", "not r.started", "not r.bo_unknown", "ahead = guard("), "picks(), live.to_play; tests/test_failures.py")
row("2.12", "Longest run (min)", r"a run that takes more than (\d+) minutes", [live.MAX_RUN_S / 60], "live.MAX_RUN_S")
row("4", "Fill check: seconds after the pick / tried for (min)", r"read again \*\*(\d+) seconds\*\*.*?tried again for up to (\d+) minutes", [live.FILL_AFTER_S, live.FILL_GIVE_UP_S / 60], "live.fill_check")
fact("4", "The later price is the main result", "**The later price is the main result all season**", src("report", 'P, S = at_fill(P0), at_fill(S0)', "h42.read(P,") and src("live", "MAIN RESULT"), "season_report.report, live.settle")
row("5e", "Line-up shadow: not started later than (s)", r"already slow \((\d+) seconds\)", [live.LINEUP_START_S], "live.picks")
fact("5e", "Line-up shadow: after the primary's log, own files, errors stop nothing", "It runs after the primary has logged", src("live", 'log_track(lu_.drop(columns="track"), "lineup_", info, kept)', 'print(f"lineup shadow: ERROR {e!r}")', 'settle("lineup_picks", "lineup_settled")')
     and inspect.getsource(live.picks).index('log_track(res, "", *by[""])') < inspect.getsource(live.picks).index("lineup_guess.Guesser"), "live.picks")
row("2.1", "Stand-in rows: at most this many days back", r"newest game of that league, at most (\d+) days back", [data.LEAGUE_CUT_DAYS], "data.league_cuts, lp_bridge.rows; tests/test_bridge.py")
# --- 4, 5a
fact("4", "Paper picks start", "every 10 minutes from 2027-01-02", task("lolbot-paper-picks")[0]["s"].startswith("2027-01-02"), "Task Scheduler", task("lolbot-paper-picks")[0]["s"])
fact("4", "Schedule and settlement hourly", "The Leaguepedia schedule and settlement refresh hourly", "TotalMinutes -gt 50" in PS and "Minute -lt 10" in PS, "run_paper_picks.ps1")
fact("4", "Logger every 10 minutes", "The price logger (since 2026-12-23) records prices every 10 minutes", task("lolbot-price-logger")[0]["e"] == "PT10M" and task("lolbot-price-logger")[0]["st"] in ("Ready", "Running"), "Task Scheduler", task("lolbot-price-logger")[0]["e"])
fact("4", "Update watcher every 10 minutes", "`lolbot-update-watch` (every 10 minutes)", task("lolbot-update-watch")[0]["e"] == "PT10M", "Task Scheduler", task("lolbot-update-watch")[0]["e"])
f = [x for x in ("kalshi_live", "kalshi_mid", "market_age_h", "first_seen", "first_two_sided", "lead_h", "route", "route_market", "yes_cost") if f'"{x}"' in SRC["live"]]
fact("4", "Fields on every pick", "**Logged on every pick**", len(f) == 9 and src("live", 'f"usd_{c}c"') and src("live", "for c in (0, 1, 2)"), "picks(), add_depth", f"{len(f)} fields and usd_0c/1c/2c")
fact("5a", "All-series row", "one row per match about 6 h before", src("live", 'if 5.5 <= d["lead_h"] < 6.5'), "live.rows_to_log", "first run 5.5–6.5 h before")
row("5a", "Closing quote at most (min) old", r"at most (\d+) min old", [num("report", r"pd.Timedelta\(minutes=(\d+)\):\n")], "season_report")
# --- 5c
row("5c", "Interim and final read (picks)", r"Read at the \*\*(\d+)th\*\* \(interim\) and the \*\*(\d+)th\*\*", [h42.N_INTERIM, h42.N_FINAL], "h42")
row("5c", "Largest weight ($)", r"w = min\(`usd_1c`, \$(\d+)\)", [h42.MAX_USD], "h42.MAX_USD")
row("5c", "Interval at the interim / final read (%)", r"\*\*(\d+)%\*\* interval entirely above 0 and \(b\)\. Pass.*?\*\*(\d+)%\*\* interval entirely above 0", [100 * h42.CI_INTERIM, 100 * h42.CI_FINAL], "h42")
row("5c", "Size: share of picks (%) with at least ($)", r"at least \*\*(\d+)%\*\* of the picks had `usd_1c` of \*\*\$(\d+)\*\*", [100 * h42.SIZE_SHARE, h42.MIN_USD], "h42")
row("5c", "Bootstrap draws", r"\(([\d,]+) draws, fixed seed\)", [inspect.signature(h42.boot_mean).parameters["n_boot"].default], "h42.boot_mean")
fact("5c", "Last day", "fewer than 100 by October 31, 2027", str(h42.END.date()) == "2027-11-01", "h42.END", "before 2027-11-01")
fact("5d", "Shadow book: majors on Polymarket US, never a pick", "The same rule for **major leagues** on Polymarket US", src("live", '"shadow": bool(signal and r.venue == "polyus" and r.league in MAJOR_LEAGUES)'), "picks(); checked by the dry run")
row("4", "Daily update (h, min; h, min)", r"twice-daily update runs at (\d+):(\d+) and (\d+):(\d+)", [int(x) for t in sorted(task("lolbot-daily-update"), key=lambda t: t["s"][11:]) for x in t["s"][11:16].split(":")], "Task Scheduler")

bad = [r for r in rows if not r[-1]]
esc = lambda s: str(s).replace("|", "\\|")
out = ["# Pre-freeze audit: strategy document against the live code", "", f"Made by `scripts/audit_strategy.py` on {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC. {len(rows)} rules and numbers, **{len(bad)} mismatches**.", "",
       "| Section | Rule | Document | Live code | Where | Same |", "|---|---|---|---|---|---|"]
out += [f"| {a} | {b} | {esc(c)[:200]} | {esc(d)} | {esc(e)} | {'yes' if ok else '**NO**'} |" for a, b, c, d, e, ok in rows]
(R / "docs/freeze_audit_2027.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print(f"{len(rows)} rules, {len(bad)} mismatches")
for r in bad:
    print("  DIFFERS", r[:5])
sys.exit(1 if bad else 0)
