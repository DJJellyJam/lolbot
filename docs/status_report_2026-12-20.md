# lolbot: status report

**Date:** 2026-12-24 (nineteenth update). **Looks at 2026 market results so far:** about 513, unchanged. **Research stop in force:** no new betting tests on 2026.
**Purpose:** estimate win probabilities for professional League of Legends matches and compare them with prices on Kalshi and Polymarket US.
**Everything is paper only.** No orders have ever been placed, and no order layer exists.
Older updates: `docs/status_history.md`. Every test: `docs/research_log.md`. The rules: `docs/strategy_2027.md`.

## 1. This update

| Your item | Status |
|---|---|
| 1. Research stop | In force. New ideas wait in `docs/ideas_after_season_start.md` |
| 2. New-year rehearsal | **Done.** Six moments from December 31 to January 10 pass. It found five faults, all fixed (below) |
| 3. Input alarm | **Done.** Runs on every live prediction, for both models |
| 4. Backups | Proposal ready: `docs/backup_proposal.md`. **Waiting for you to choose where** |
| 5. Pre-freeze audit | **Done.** 53 numbers and rules checked, 0 mismatches left. Fingerprint and daily warning in place |
| 6. This report | Done |
| 7. Schedules | Checked today: LCK Cup, LPL and LCS are **still not posted**. LEC (from January 15) and CBLOL Cup (from January 23) are, and their teams are recognised |
| 8. Daily market-type check | **Done.** 36 types known on Kalshi. No player kills, deaths or assists market on either venue. Open now: LEC Winter winner and Worlds qualification, logged from today |

**Rehearsal result:** 341 of 348 simulated matches got a probability, all between 7% and 93%, none with a missing value. The alarm skipped 10, all with a team whose roster has left and isn't replaced yet. The yearly rating reset, calibration and blend weights load correctly.
The 7 without a probability had a team that can't be recognised yet: a new team before its first game, one without a game in 180 days, or a new team on the day OE gives it an ID.

**The rehearsal found faults in the live code that would have spoiled January. All are fixed, and all touched both models:**
- **Games counted twice.** Leaguepedia stand-in games that Oracle's Elixir (OE) had published in the meantime stayed in the data: 10 of 10 in the real tables.
- **Stand-in games could vanish.** Games OE didn't have yet matched their own earlier copies and would have dropped out at every second update.
- **Wrong patch number.** Stand-in games carried Leaguepedia's 26.24 instead of OE's 16.24, so each one looked like a brand-new patch.
- **Season-opener guard on December 31.** It judged January matches by the old year and let them through.
- **Short updates** didn't refresh the ratings behind the patch input.
- None of these affected the published backtests, which use OE's games only. The real tables are cleaned by the next daily update.

**Input alarm**
- It skips a match when a normally present input is missing, a value lies outside anything in the backtest, a team's rest days don't fit the data, or there is no probability. The reason goes to `ERRORS.txt`.
- On 2026's inputs it would have skipped 0.8% of matches.
- A second check compares the last 200 predictions with the backtest, for faults too small to see in one match. It finds an input stuck at one value or missing half the time in every case tried, and one that is three times too large in about 85–90%. On 2026 it would have warned in 1 of 22 blocks.
- **What it can't see:** a wrong value that looks normal and touches few matches.
- Every pick, shadow pick and 6-hour row keeps its inputs and its trained model, so the probability can be recomputed.

**Audit:** the mismatches found were two old look counts in the strategy text and the Polymarket US API fee, which the text said was logged and wasn't.

## 2. What's running

| Task | When | Status |
|---|---|---|
| Price logger | every 10 minutes | Running, last at 2026-12-24 15:34 UTC. No LoL match market is open on Kalshi or Polymarket US yet |
| Update watcher | every 10 minutes | Running |
| Daily update | 07:30 and 19:30 | Last run 07:30 today, succeeded |
| Paper picks | every 10 minutes from 2027-01-02 | Ready. No picks possible in January (opener guard); first ones expected in February |

The laptop has to be signed in and on its charger. On battery Windows doesn't let tasks wake it.

**January readiness**

| Item | Status |
|---|---|
| Wake from sleep | **Done:** passed on 2026-12-24, on mains power |
| Season-change monitor, weekly summary | Done |
| New-year rehearsal, input alarm, audit | See section 1 |
| LCK Cup, LPL, LCS schedules | Open, rechecked every Monday and Thursday |
| Check of the first real market | Built. It runs by itself when a market opens and writes `data/reports/FIRST_MARKET.md` |

## 3. Current rules

Full text in `docs/strategy_2027.md`. Frozen from 2027-01-15.

- **Model:** "B average": the average of a LightGBM and a logistic regression, each with its own team and player ratings. Retrained on all earlier games before each run.
- **Probability:** a fixed blend of the market price and the model (Kalshi 0.641 / 0.403, Polymarket US 0.675 / 0.360).
- **Pick:** minor leagues only, the first time the edge after fees is 6¢ or more, from 48 hours to 30 minutes before the start. Once per match and venue.
- **Stake, for reporting only:** one eighth Kelly, at most 2.5% of the bankroll; half of that more than 24 hours before the start.
- **No pick when:** a team's last match is missing from the data; the league is in its first 4 weeks; it is a regular-season Bo5 or any Bo2; the teams can't be confirmed on the schedule; a team plays another match first; or the input alarm fires.
- **Beside it, never mixed in:** the previous model (`trpr`) with its own picks, and a shadow book for major leagues on Polymarket US.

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

1. **No real market yet.** The live path has only run on archived market data.
2. **Schedules** of the LCK Cup, LPL and LCS aren't posted, so their names can't be checked.
3. **New teams.** OpTic Gaming, Trace Esports and Xi Lai Gaming have no history. Their matches are skipped until their first game is in the data, then rated as newcomers.
4. **Late data.** OE lags by days. The stand-in games recover about half of the loss, and matches of teams with a missing game are skipped.
5. **A partly filled OE file.** If OE's 2027 file first holds one league only, the other leagues' newest stand-in games drop out until it catches up. Their teams are skipped meanwhile.
6. **No backup.** The price log and paper picks exist only on this laptop.
7. **Thin markets.** The median Kalshi market the rule bets on trades about $1,500 between entry and start.
8. **Laptop.** Nothing runs when it is off, or asleep on battery. A small home PC is the alternative (`docs/always_on_plan.md`).

## 6. Next steps

1. **You:** choose where the backup goes.
2. **December 28 on:** schedule rechecks every Monday and Thursday.
3. **January 2:** paper picks start; the first days are checked against the rehearsal.
4. **January 15:** freeze and tag `strategy-2027-frozen`. Items 2, 3 and 5 are done, so nothing blocks it today. The schedules in item 7 aren't a condition, but I'll tell you if they are still missing.
5. **End of February:** check that the logging works. Then reviews on April 30, June 30, August 31 and October 31 with the fixed stop, keep and scale-up rules.

**Settled by you:** Kalshi member; H42's 94% final read; Polymarket US **support confirmed** on 2026-12-23 that this use of its API is fine, and you have the reply saved.
