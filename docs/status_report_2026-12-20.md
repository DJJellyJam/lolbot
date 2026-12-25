# lolbot: status report

**Date:** 2026-12-24, 18:35 (twenty-third update). **Looks at 2026 market results so far:** about 513, unchanged. **Research stop in force:** no new betting tests on 2026. The one allowed test on 2026 player stats (no prices) is used.
**Purpose:** estimate win probabilities for professional League of Legends matches and compare them with prices on Kalshi and Polymarket US.
**Everything is paper only.** No orders have ever been placed, and no order layer exists.
Older updates: `docs/status_history.md`. Every test: `docs/research_log.md`. The rules: `docs/strategy_2027.md`.

## 1. This update

| Your item | Status |
|---|---|
| A. Old schedule file | **The reviewer was right. Fixed** |
| B. Failure tests | **Done:** 36 tests, every case on your list |
| C. Full-week replay | **Done:** same side in all 40 shared bets, every difference explained, no fault that creates a wrong pick |
| D. Fill check | **Done:** the price about 2 minutes later is the main result all season |
| Lineup guess, shadow | **Built, parity passed, switched on** in the strategy file. It starts with the picks on January 2 |
| Partly filled OE file | **Fixed and switched on:** small, and unrelated matches move no more than on any ordinary day |
| Filled-in matches; Ground Zero Academy | Off; separate. Recorded |

**A. Safety**
- The time of the last successful schedule refresh is stored. If it is missing or over 3 hours old, matches are logged, nothing is picked, and `logs/ERRORS.txt` says why. The same goes for any guard that can't run.
- One nuance: a missing file already meant no pick, and an unreadable one stopped the run. Neither wrote an error.
- More faults found and fixed on the way:
  - A cancelled or finished match could confirm a market, and a match moved forward could be picked while being played.
  - A result entered more than 12 hours late was seen by no guard. A match without a result now blocks its teams for 3 days.
  - A Leaguepedia outage could use up the picks task's 9 minutes, and two settlements at once could count a pick twice.
  - The daily update would have run an hour late from March 14. The scheduled task is corrected, still at 07:30 and 19:30.

**C. Replay of August 3–9** (the live code every 10 minutes, 1,296 runs from August 1; picks only)

| | |
|---|---|
| Backtest bets / live picks | 61 / 47 |
| Both | 40, all on the same side, 16 within 10 minutes |
| Only the backtest / only live | 21 / 7 |
| Price quoted at the pick, both | no typical difference (median 0¢) |

| Why a bet differs (52: 24 at another time, 28 in one list only) | Bets |
|---|---|
| A live guard waited or blocked: mostly a match still to play or a result not in the data yet; 7 are KeSPA Cup, a new competition | 28 |
| The backtest's own limits: no recent quote, real instead of listed start time, one match it didn't have | 10 |
| Blend weights: the backtest used those of earlier months, live uses the frozen ones | 6 |
| The price moved in the minutes between the two checks | 5 |
| Slightly different win chance from newer data | 3 |

- **Expect fewer picks than the backtest:** 23% fewer in this one week.
- **Assumed, not known:** how late results arrived in August 2026. Nobody recorded it, so I used 15 minutes for the result, 45 for the scoreboard and two days for OE.
- **Lookalike names:** in small competitions OE doesn't cover, the guards mistake some teams for others ("The Bandits UK" for The Bandits, "MT1 Esports" for T1). This can only block picks, at least 2 minor-league bets in this week. I haven't changed it, see below.

**Partly filled OE file.** Leaguepedia games now fill each league from its own newest OE game, at most 14 days back.

| Rehearsal, OE has LPL games only | Before | Now |
|---|---|---|
| Games of 2027 missing | 108 of 321 | 2 |
| Teams blocked | 61 | 4 |

Unrelated matches move 0.13–0.15 points typically and 1.0 at most in two tests. An ordinary daily update moves them 0.14 typically and up to 3.5.

**Lineup guess.** The live code gives the same lineups as the research for 416 of 416 teams and the same win chances for 208 of 208 matches. The check first showed 12 mismatches: a fault for brand-new teams in the shadow, and a missing input in the check itself; both fixed.
It runs after the main picks are logged. Tests confirm that when it breaks, the main picks stay exactly the same.

**Final checks on the finished code:** 132 unit tests, the parity check of the main model (205 of 205 matches), the audit (66 rules, 0 mismatches), both dry runs and all six rehearsal moments passed. The main model, weights and betting rule are unchanged.

**Waiting for you**
1. The USB drive. Then, in your own PowerShell window in the project folder, run `$env:PYTHONPATH = "$PWD\src"` and `.\.venv\Scripts\python.exe -m lolbot.backup setup E:` (with your letter), and type the passphrase there. Keep a copy of it away from this laptop.
2. PrizePicks' scoring chart.
3. Lookalike names: may I make the guards accept only exact names in competitions OE doesn't cover? It would free some wrongly blocked matches. The risk is missing a real match of a team written differently there. I recommend yes, if it is tested on the replay week before January 15; leaving it is safe too.

## 2. What's running

| Task | When | Status |
|---|---|---|
| Price logger | every 10 minutes | Running, last checked at 18:24 today, no gap since 11:11. Missed 10:34–11:11, when the laptop slept. No LoL match market is open on Kalshi or Polymarket US yet |
| Update watcher | every 10 minutes | Running, same gap |
| Daily update | 07:30 and 19:30 | 07:30 today succeeded. A short update by hand at 18:29, on tonight's finished code, went through. Next at 19:30 |
| Paper picks | every 10 minutes from 2027-01-02 | Ready, with the new guards. No picks possible in January (opener guard); first ones expected in February |

The laptop has to be signed in and on its charger. On battery Windows doesn't let tasks wake it. Today's gap came right before it was plugged in again; nothing was lost, since no match market is open, but in season such a gap loses prices for good.

**January readiness**

| Item | Status |
|---|---|
| Wake from sleep | **Done:** passed on 2026-12-24, on mains power |
| Season-change monitor, weekly summary | Done |
| New-year rehearsal, input alarm, audit | Done |
| LCK Cup, LPL, LCS schedules | Open, rechecked every Monday and Thursday |
| Check of the first real market | Built. It runs by itself when a market opens and writes `data/reports/FIRST_MARKET.md` |

## 3. Current rules

Full text in `docs/strategy_2027.md`. Frozen from 2027-01-15.

- **Model:** "B average": the average of a LightGBM and a logistic regression, each with its own team and player ratings. Retrained on all earlier games before each run.
- **Probability:** a fixed blend of the market price and the model (Kalshi 0.641 / 0.403, Polymarket US 0.675 / 0.360).
- **Pick:** minor leagues only, the first time the edge after fees is 6¢ or more, from 48 hours to 30 minutes before the start. Once per match and venue.
- **Stake, for reporting only:** one eighth Kelly, at most 2.5% of the bankroll; half of that more than 24 hours before the start.
- **No pick when:** a team's last match is missing from the data; the league is in its first 4 weeks; it is a regular-season Bo5 or any Bo2; the teams can't be confirmed on the schedule; a team plays another match first; the best-of is unknown; the schedule is over 3 hours old; any guard can't run; or the input alarm fires.
- **Result:** counted at the price about 2 minutes after the pick, with the signal price beside it.
- **Beside it, never mixed in:** the previous model (`trpr`) and the lineup-guess shadow, each with its own picks, and a shadow book for major leagues on Polymarket US.

## 4. Current evidence

**Win model** (log loss, lower is better)

| | Previous model | B average | Difference [90%] |
|---|---|---|---|
| 2024–25, minor leagues (8,102 series) | 0.5796 | 0.5705 | −0.0091 [−0.0116, −0.0065] |
| 2026, minor leagues, data one day old (3,026 series, run once) | 0.5428 | 0.5314 | −0.0114 [−0.0172, −0.0062] |
| 2026, blended with the market price (3,769 rows) | 0.5327 | 0.5307 | −0.0020 [−0.0052, +0.0013] |

The market alone scores 0.5432 on that last sample. B predicts better than the previous model; that it bets better isn't shown.

**Betting rule, July–October 2026, minor leagues**

| | Bets | Return [90%] | Against the closing price |
|---|---|---|---|
| Kalshi | 146 | +22.1% [+11.8, +32.2] | +3.4¢ |
| Polymarket US | 198 | +41.5% [+30.6, +52.6] | +12.2¢ |

**Why the expectation for 2027 is still about 0% on Kalshi:**
- That is one good period, seen after about 500 looks. The earlier rule returned −3.4% [−33.6, +26.1] on 24 Kalshi bets in January–June 2026.
- The market predicts better than the model on its own.
- Most of the Polymarket US profit came from matches Kalshi wasn't quoting yet, at prices whose size nobody knows. With Kalshi quoting, the return was +11.8% [−2.9, +25.8]. Test H42 settles this in 2027.

**Closed without an edge:** repricing between games, futures, fan bias, resting orders, games totals, cross-venue rules, and the overnight model search. No extra shadow model in 2027.

## 5. Open problems

1. **No real market yet.** The live path has only run on archived market data, now including a full week.
2. **Schedules** of the LCK Cup, LPL and LCS aren't posted, so their names can't be checked.
3. **New teams.** OpTic Gaming, Trace Esports and Xi Lai Gaming have no history. Their matches are skipped until their first game is in the data, then rated as newcomers.
4. **Late data.** OE lags by days. The stand-in games recover about half of the loss, and matches of teams with a missing game are skipped.
5. **Lookalike names** in small competitions block a few real matches (section 1).
6. **No backup yet.** The price log and paper picks exist only on this laptop until the USB drive is set up.
7. **Thin markets.** The median Kalshi market the rule bets on trades about $1,500 between entry and start.
8. **Laptop.** Nothing runs when it is off, or asleep on battery. A small home PC is the alternative (`docs/always_on_plan.md`).

## 6. Next steps

1. **You:** the three points at the end of section 1. **Me:** no new model work before the freeze, only bug checks, the first real market and the January 2 start.
2. **December 28 on:** schedule rechecks every Monday and Thursday.
3. **January 2:** paper picks start; the first days are checked against the rehearsal.
4. **January 15:** freeze and tag `strategy-2027-frozen`. Its conditions (rehearsal, input alarm, audit) are met on today's code. The missing schedules aren't a condition, but I'll tell you if they are still missing.
5. **End of February:** check that the logging works. Then reviews on April 30, June 30, August 31 and October 31 with the fixed stop, keep and scale-up rules.

**Settled by you:** Kalshi member; H42's 94% final read; Polymarket US **support confirmed** on 2026-12-23 that this use of its API is fine, and you have the reply saved.
