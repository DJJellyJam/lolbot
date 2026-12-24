# lolbot: status report

**Date:** 2026-12-24, 16:25 (twenty-second update, status refreshed; no new results since 12:35). **Looks at 2026 market results so far:** about 513, unchanged. **Research stop in force:** no new betting tests on 2026. The one allowed test on 2026 player stats (no prices) is used.
**Purpose:** estimate win probabilities for professional League of Legends matches and compare them with prices on Kalshi and Polymarket US.
**Everything is paper only.** No orders have ever been placed, and no order layer exists.
Older updates: `docs/status_history.md`. Every test: `docs/research_log.md`. The rules: `docs/strategy_2027.md`.

## 1. This update

| Your item | Status |
|---|---|
| 1. Backup | **Built and tested, waits for the USB drive.** `cryptography` is installed |
| 2. B3 repairs | **Merged team names: on. Filled-in matches: stopped,** they move some unrelated matches by more than a tiny amount |
| 3. Props | **Done:** entry tool, level correction, maps 1–3, 300-line rule |
| 4. B1 lineups | **Passed, thinly.** Not live, your choice |
| 4. B2 start of season | **No improvement found, closed** |

**Merged team names (12 of 13 joined)**

| Team | ID ends in | Games under the name | Games under the ID | Shared players |
|---|---|---|---|---|
| Bamboo Juice | cd95db75 | 14, Jan 31–Feb 8 | 12, Apr 11–19 | 6 |
| Bubliki | dba0639e | 15, Apr 29–Jun 2 | 31, Jun 3–Sep 22 | 5 |
| CAG OSAKA | afc6fb70 | 2, Jan 31 | 24, Jan 31–Apr 19 | 5 |
| Croatian Flair | 3903b4c4 | 10, Feb 19–Mar 4 | 11, Apr 15–28 | 4 |
| DeathMark E-Sports | eeecf214 | 8, Jun 17–18 | 5, Jun 20 | 3 |
| Dominion Goblins | e1e800dd | 6, Jul 22–Aug 12 | 12, Sep 3–10 | 4 |
| Hooligans | 5cceaaeb | 3, Jul 28 | 12, Jul 29–Aug 19 | 5 |
| Magyar Gamer Szövetsèg | 3bd302dc | 3, Sep 6 | 16, Sep 7–20 | 3 |
| Only The Family | 67e41748 | 2, Aug 20 | 22, Aug 26–Sep 23 | 4 |
| Rugby Club Havířov | 9bfb0942 | 2, Apr 22 | 45, Apr 25–Oct 11 | 3 |
| TQ DURPA KASHLQ | b561d5c8 | 4, Feb 18–25 | 7, May 6–20 | 3 |
| Vantex Esports | e54c4499 | 2, Feb 18 | 14, Feb 25–Mar 12 | 5 |
| **Ground Zero Academy: left separate** | 4d0cc02b | 4, Apr 29–May 26 | 4, Aug 3–10 | **2** (Chain1, PeanutCoco) |

- Ground Zero Academy: Leaguepedia lists two players leaving and three arriving or moving up in July, but not every change, so the rule doesn't pass.
- The check found a mistake of mine: Bamboo Juice's join also took in 18 games of spring 2025 with a mostly different roster. Only games since a team's last break of over 180 days are joined now.
- It cuts blocked minor-league matches of 2026 from 331 to 288 of 3,029. Every future join is logged in `logs/team_joins.log`; doubtful ones show up in the daily status.

**How far unrelated matches move** (win chance of one map)

| | Matches | Typical | 99% below | Largest |
|---|---|---|---|---|
| Merged names, 2026 | 4,380 | 0.07 points | 0.5 points | 1.1 points |
| Filled-in matches, 2021–25, no link at all | 14,460 | 0.10 points | 1.2 points | **8.6 points** |
| Same, only an indirect link | 2,242 | 0.33 points | 1.8 points | **19 points** |

- The large moves come from new teams (their starting rating follows their league's level) and from changed lineup guesses. I found no bug. Accuracy on unaffected matches didn't get worse in the earlier test.
- It would change nothing today: no covered match since December 1 is missing from OE.
- Checks after switching the merge on: 88 of 88 unit tests, live code equal to the reference (127 of 127 matches in May on the old tables, 78 of 78 in June on the merged ones), both dry runs, all six rehearsal moments, and the audit (56 rules, 0 mismatches).
- Calibration and blend weights are unchanged.

**Lineups (B1), one look at 2024–25**
- All five starters right: 79.4% to 81.4% of minor-league teams. Log loss 0.5836 to 0.5809, −0.0027 [−0.0054, −0.0002] on 8,102 matches, calibration not worse. It passes, but only just.
- Averaging over likely lineups doesn't beat its shuffled control, so it fails.
- Knowing the real lineups would gain six times as much (−0.0161).

**Start of season (B2):** all five rating variants land within 0.0002 of today's model on 2022–23, and more uncertainty makes it worse. There was nothing to confirm, so its 2024–25 look is unused. The 4-week guard stays.

**Player props**
- **Entry tool:** `python -m lolbot.prop_lines`, guide in `docs/props_entry.md`. It logs time, both chances, lineup confirmed or not, and the payout offered, and values whole entries with the players moving together.
- **Unplayed maps:** both rules are shown and marked UNCONFIRMED until your scoring chart is here.
- **Maps 1–3 on 2024–25, description only:** better than the adjusted last-10 average on over/under in all nine comparisons. Exact totals of kills are worse over three full maps. Overs are again too low, by 1 to 4 points.
- **Level correction:** set on 2022–23 (half-life 150 games) and frozen. It gained a little there and moved kills by at most 6%. It hasn't been tested on later years; it runs next to the uncorrected model.
- **300-line rule:** resamples whole matches, needs 60 of them.

**Waiting for you**
1. The drive letter. Then, in your own PowerShell window in the project folder, run `$env:PYTHONPATH = "$PWD\src"` and `.\.venv\Scripts\python.exe -m lolbot.backup setup E:` (with your letter), and type the passphrase there. Keep a copy of it away from this laptop.
2. Filled-in matches: leave off (my recommendation) or switch on despite the moves?
3. Lineup guess: shadow (my recommendation: the gain is thin and the live version isn't built), live, or leave it out? It has to be settled by January 10.
4. Ground Zero Academy: join or keep separate?
5. PrizePicks' scoring chart.

## 2. What's running

| Task | When | Status |
|---|---|---|
| Price logger | every 10 minutes | Running, last at 16:24 today, no gap since 11:11. Missed 10:34–11:11, when the laptop slept. No LoL match market is open on Kalshi or Polymarket US yet |
| Update watcher | every 10 minutes | Running, same gap |
| Daily update | 07:30 and 19:30 | 07:30 today succeeded. A full rerun by hand at 11:49, on the new code, had no failed steps; its only warnings are this morning's gap. Next at 19:30 |
| Paper picks | every 10 minutes from 2027-01-02 | Ready. No picks possible in January (opener guard); first ones expected in February |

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
5. **A partly filled OE file.** If OE's 2027 file first holds one league only, the other leagues' newest stand-in games drop out until it catches up. Their teams are skipped meanwhile. The filled-in matches repair would fix this, but it is off (section 1).
6. **No backup yet.** The price log and paper picks exist only on this laptop until the USB drive is set up.
7. **Thin markets.** The median Kalshi market the rule bets on trades about $1,500 between entry and start.
8. **Laptop.** Nothing runs when it is off, or asleep on battery. A small home PC is the alternative (`docs/always_on_plan.md`).

## 6. Next steps

1. **You:** the five points at the end of section 1. **Me:** no new model work before the freeze, only bug checks, the first real market and the January 2 start.
2. **December 28 on:** schedule rechecks every Monday and Thursday.
3. **January 2:** paper picks start; the first days are checked against the rehearsal.
4. **January 15:** freeze and tag `strategy-2027-frozen`. Its conditions (rehearsal, input alarm, audit) are met, and no live code has changed since the last fingerprint. The missing schedules aren't a condition, but I'll tell you if they are still missing.
5. **End of February:** check that the logging works. Then reviews on April 30, June 30, August 31 and October 31 with the fixed stop, keep and scale-up rules.

**Settled by you:** Kalshi member; H42's 94% final read; Polymarket US **support confirmed** on 2026-12-23 that this use of its API is fine, and you have the reply saved.
