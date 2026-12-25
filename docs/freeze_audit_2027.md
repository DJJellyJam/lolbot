# Pre-freeze audit: strategy document against the live code

Made by `scripts/audit_strategy.py` on 2026-12-25 00:22 UTC. 66 rules and numbers, **0 mismatches**.

| Section | Rule | Document | Live code | Where | Same |
|---|---|---|---|---|---|
| 1 | Kalshi market | `KXLOLGAME` series winner | yes | request in open_kalshi | yes |
| 1 | Polymarket US market | `esports_match_winner` / `moneyline` | yes | filter in open_polyus | yes |
| 1 | Kalshi fee rate, rounded up to the cent | 0.07 | 0.07 | backtest.kalshi_fee | yes |
| 1 | Kalshi fee at 50¢ and 20¢ | ceil(0.07·p·(1−p)) | 0.02 / 0.02 | called: 2¢ and 2¢ | yes |
| 1 | Polymarket US fee, app / API | 0.11 / 0.0695 | 0.11 / 0.0695 | polyus.taker_fee called; API cost logged as cost_api | yes |
| 1 | API cost is logged | the API rate 0.0695 is recorded too | yes | field cost_api of every row | yes |
| 1 | cheaper of two Kalshi routes | or NO on the opponent's market at 1 − that market's YES bid | yes | picks(); value checked by the dry run | yes |
| 1 | Blend weights Kalshi (market, model) | 0.641 / 0.403 | 0.6413 / 0.4028 | strategy.json | yes |
| 1 | Blend weights Polymarket US | 0.675 / 0.360 | 0.6752 / 0.3605 | strategy.json | yes |
| 1 | Scope | minor leagues only (not in `evaluate.MAJOR_LEAGUES`) | Asia Master, CBLOL, EWC, FST, LCK, LCP, LCS, LEC, LJL, LPL, LTA, LTA N, LTA S, MSI, PCS, VCS, WLDs | strategy.json; picks() | yes |
| 1 | Minimum edge, Kalshi and Polymarket US (¢) | 6 / 6 | 6 / 6 | strategy.json | yes |
| 1 | Edge on the YES cost | the cheaper route only lowers the booked price, it never creates a pick | yes | picks() | yes |
| 1 | All-in cost limits (¢) | 2 / 98 | 2 / 98 | picks() | yes |
| 1 | Largest bid–ask spread (¢) | 15 | 15 | live.MAX_SPREAD | yes |
| 1 | The same spread limit in both venue branches | spread of 15¢ or less | yes | picks(): Kalshi and Polymarket US | yes |
| 1 | Sides | both sides (YES ask or NO ask) | yes | picks() | yes |
| 1 | Primary model | `bavg`, "B average" | bavg | strategy.json, bmodel.MEMBERS | yes |
| 1 | Calibration slopes Bo1, Bo3, Bo5 | 1.079 / 0.864 / 0.646 | 1.079 / 0.864 / 0.646 | bmodel.SLOPES | yes |
| 1 | Reference model | the previous model `trpr` runs beside it | trpr | strategy.json, live.LIVE_NAME | yes |
| 1 | Reference weights (Kalshi, Polymarket US) | 0.710 / 0.363 / 0.736 / 0.328 | 0.7098 / 0.3628 / 0.7359 / 0.3282 | strategy.json | yes |
| 1 | Reference has the same edge | guards, edge and timing | 6¢ | strategy.json | yes |
| 1 | Entry window (h before the start) | 0.5 / 48 | 0.5 / 48 | run_paper_picks.ps1 | yes |
| 1 | Checked every (min) | 10 | 10 | Task Scheduler | yes |
| 1 | Half stake beyond 24 h | The 24–48 h entries were weaker | ×0.5 when lead > 24 h | picks(); checked by the dry run | yes |
| 1 | Stake cap (% of a notional bankroll) and bankroll | 2.5 / 100 | 2.5 / 100 | picks(), main() | yes |
| 1 | Eighth Kelly | eighth Kelly | 0.125 | picks() | yes |
| 1 | First edge per series and venue, then never again | then never again on that venue | yes | log_track; checked by the dry run | yes |
| 2.1 | Schedule window of the freshness guard (days) | 10 | 10 | leaguepedia.recent_schedule | yes |
| 2.1 | Freshness per team | either team has a finished match on the Leaguepedia schedule | yes | picks(), freshguard.missing | yes |
| 2.2 | Season opener (weeks) | 4 | 4 | live.opener_flags | yes |
| 2.3 | Regular-season Bo5 never picked | Bo5 outside playoffs is never picked | yes | picks() | yes |
| 2.4 | Schedule confirmation within (h) | 6 | 6 | picks() | yes |
| 2.4 | Verified renames | LUA Gaming → LUA EClub; LOS → LØS; Vivo Keyd Stars → Keyd Stars; Los Heretics → Team Heretics Academy; DRX → Kiwoom DRX | 6 entries, also {'los heretics old': 'heretics academy'} | live.MANUAL_NAMES | yes |
| 2.4 | Joining a team listed twice: shared players | 3 | 3 | team_ids.MIN_SHARED | yes |
| 2.4 | Joining a team listed twice: switched on | **joined to that ID** (one history) | yes | data.JOIN_NAMES | yes |
| 2.1 | Matches OE never gets: repair off | The second repair (keeping matches OE never gets) stays off | yes | data.KEEP_STAND_INS | yes |
| 2.5 | Uncovered competitions block for (days) | 4 | 4 | freshguard.UNCOVERED_DAYS | yes |
| 2.6 | Busy team: still playing, scheduled up to (h) ago | 72 | 72 | live.busy_matches | yes |
| 2.7 | Bo2 never picked | **Bo2** (part K): never picked | yes | picks(); checked by the dry run (--force-bo2) | yes |
| 2.8 | Input alarm: missing in under (%) of the backtest | 1 | 1 | input_check.RARE | yes |
| 2.8 | Input alarm blocks the match | **Input alarm** | yes | picks(); checked by the dry run | yes |
| 2.9 | Schedule: no picks when the last successful refresh is older than (h) | 3 | 3 | live.SCHED_MAX_AGE_H; tests/test_failures.py | yes |
| 2.9 | Every refresh stores its time, a bad answer doesn't | doesn't count as a refresh | yes | leaguepedia.recent_schedule; tests | yes |
| 2.10 | A guard that can't run blocks every match | **A guard that can't run means no pick** | yes | picks(); each guard crashed in tests/test_failures.py | yes |
| 2.11 | Moved, cancelled and unclear matches | never picked while it is being played | yes | picks(), live.to_play; tests/test_failures.py | yes |
| 2.12 | Longest run (min) | 6 | 6 | live.MAX_RUN_S | yes |
| 4 | Fill check: seconds after the pick / tried for (min) | 120 / 20 | 120 / 20 | live.fill_check | yes |
| 4 | The later price is the main result | **The later price is the main result all season** | yes | season_report.report, live.settle | yes |
| 5e | Line-up shadow: not started later than (s) | 200 | 200 | live.picks | yes |
| 5e | Line-up shadow: after the primary's log, own files, errors stop nothing | It runs after the primary has logged | yes | live.picks | yes |
| 2.1 | Stand-in rows: at most this many days back | 14 | 14 | data.league_cuts, lp_bridge.rows; tests/test_bridge.py | yes |
| 4 | Paper picks start | every 10 minutes from 2027-01-02 | 2027-01-02T00:03:00-06:00 | Task Scheduler | yes |
| 4 | Schedule and settlement hourly | The Leaguepedia schedule and settlement refresh hourly | yes | run_paper_picks.ps1 | yes |
| 4 | Logger every 10 minutes | The price logger (since 2026-12-23) records prices every 10 minutes | PT10M | Task Scheduler | yes |
| 4 | Update watcher every 10 minutes | `lolbot-update-watch` (every 10 minutes) | PT10M | Task Scheduler | yes |
| 4 | Fields on every pick | **Logged on every pick** | 9 fields and usd_0c/1c/2c | picks(), add_depth | yes |
| 5a | All-series row | one row per match about 6 h before | first run 5.5–6.5 h before | live.rows_to_log | yes |
| 5a | Closing quote at most (min) old | 60 | 60 | season_report | yes |
| 5c | Interim and final read (picks) | 40 / 100 | 40 / 100 | h42 | yes |
| 5c | Largest weight ($) | 100 | 100 | h42.MAX_USD | yes |
| 5c | Interval at the interim / final read (%) | 99 / 94 | 99 / 94 | h42 | yes |
| 5c | Size: share of picks (%) with at least ($) | 60 / 50 | 60 / 50 | h42 | yes |
| 5c | Bootstrap draws | 10,000 | 10000 | h42.boot_mean | yes |
| 5c | Last day | fewer than 100 by October 31, 2027 | before 2027-11-01 | h42.END | yes |
| 5d | Shadow book: majors on Polymarket US, never a pick | The same rule for **major leagues** on Polymarket US | yes | picks(); checked by the dry run | yes |
| 4 | Daily update (h, min; h, min) | 07 / 30 / 19 / 30 | 7 / 30 / 19 / 30 | Task Scheduler | yes |
