# lolbot: status report

**Date:** 2026-12-24, 11:15 (twenty-first update). **Looks at 2026 market results so far:** about 513, unchanged. **Research stop in force:** no new betting tests on 2026. The one allowed test on 2026 player stats (no prices) is used.
**Purpose:** estimate win probabilities for professional League of Legends matches and compare them with prices on Kalshi and Polymarket US.
**Everything is paper only.** No orders have ever been placed, and no order layer exists.
Older updates: `docs/status_history.md`. Every test: `docs/research_log.md`. The rules: `docs/strategy_2027.md`.

## 1. This update

**Part A, readiness**

| Item | Status |
|---|---|
| 1. New-year rehearsal | **Done**, all six moments from December 31 to January 10 pass |
| 2. Input alarm | **Done**, runs on every live prediction, inputs are logged |
| 3. Backups | Proposal ready in `docs/backup_proposal.md`. **Waiting for you to choose the USB drive** |
| 4. Pre-freeze audit | **Done**, 53 numbers and rules checked, 0 mismatches; daily warning on any change |
| 5. Short status report | **Done** |
| 6. Schedules | LCK Cup, LPL and LCS still not posted on December 24. Next check December 28 |
| 7. Daily market-type check | **Done.** No kills, deaths or assists market exists yet on either venue |

**Part B, match model**

| Item | Status |
|---|---|
| 3. Missing results | **Passed, waits for your OK** (below) |
| 1. Starting lineups | **Waiting for data, no result yet.** The older roster moves (2019–2023) are downloading, 10 of 17 parts done; the test starts by itself after that. No allowed public source posts lineups early for EM, LPLOL, AL, NL, EBL, ROL or NLC |
| 2. Start of season | **Waiting for the same download, no result yet.** First finding: only week 1 is clearly worse in minor leagues (log loss 0.634 against 0.597 later), and heavily rebuilt teams aren't predicted worse than settled ones |

**Missing results (B3)**
- Filling in a match OE never gets makes the affected predictions better: 0.593 to 0.495 on 76 minor-league matches of 2024–25, 0.626 to 0.592 on 114 of 2022–23. Other matches don't get worse.
- That looked too good, so I checked it for leaks. It is real: OE skipped whole tournaments in 2023, and the same teams played again a year later. In 2025 OE lacked only 2 such games, so expect **little effect in a normal year**.
- It recovers few blocked bets: 331 to 325 of 3,029 minor-league matches in 2026. A second repair does more: 13 teams were in the data twice, first by name and then by ID. With both, 260 are blocked (10.9% to 8.6%).
- The rest are mostly matches in competitions OE doesn't cover, rightly blocked.
- It also removes the "partly filled OE file" problem of January (section 5).
- How long each source takes to post results is logged from today.

**Part C, player props (side project)**

Tested on 2024–25 and once on 2026 player stats, without prices. Log loss of over/under at a stand-in line, 2026, map 1 (lower is better):

| | Last-10 average | Adjusted for opponent and win chance | Model |
|---|---|---|---|
| Kills | 0.6615 | 0.6455 | **0.6387** |
| Deaths | 0.6724 | 0.6494 | **0.6405** |
| Assists | 0.6685 | 0.6438 | **0.6355** |

- It beats both on every over/under score, for map 1 and maps 1–2. The exact number of kills over maps 1–2 is only level with the adjusted average.
- **Multi-pick entries work:** for five overs of one team the model says 13.2%, reality was 13.0%. Multiplying the single chances says 3.6%.
- **Weakness:** it expects too few overs, by about 1–2 points on map 1 and 1–3 on maps 1–2. An "under" needs that much extra until it is fixed on 2027 games.
- **Beating stand-in lines doesn't prove we beat real ones.** Real lines know the lineup and the opponent. Only your 300 graded lines can show that.
- Maps 1–3 and 1–5 are built but not scored separately. The entry tool isn't built yet.

**Waiting for you**
1. Which USB drive for the backup, and may I install the `cryptography` package for it?
2. May both B3 repairs go live (keep the filled-in matches, merge teams that appear twice)? Settle by January 10 to be in the freeze.
3. Props: is a bet void when one of its maps isn't played, or do only the played maps count?

## 2. What's running

| Task | When | Status |
|---|---|---|
| Price logger | every 10 minutes | Running, last at 11:11 today. Missed 10:34–11:11, when the laptop slept. No LoL match market is open on Kalshi or Polymarket US yet |
| Update watcher | every 10 minutes | Running, same gap |
| Daily update | 07:30 and 19:30 | Last run 07:30 today, succeeded |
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
5. **A partly filled OE file.** If OE's 2027 file first holds one league only, the other leagues' newest stand-in games drop out until it catches up. Their teams are skipped meanwhile. Switching on the B3 repair fixes this.
6. **No backup.** The price log and paper picks exist only on this laptop.
7. **Thin markets.** The median Kalshi market the rule bets on trades about $1,500 between entry and start.
8. **Laptop.** Nothing runs when it is off, or asleep on battery. A small home PC is the alternative (`docs/always_on_plan.md`).

## 6. Next steps

1. **You:** the three questions at the end of section 1. **Me:** finish the lineup and season-start tests (about 1.5 hours of the laptop being awake), then report them.
2. **December 28 on:** schedule rechecks every Monday and Thursday.
3. **January 2:** paper picks start; the first days are checked against the rehearsal.
4. **January 15:** freeze and tag `strategy-2027-frozen`. Items 2, 3 and 5 are done, so nothing blocks it today. The schedules in item 7 aren't a condition, but I'll tell you if they are still missing.
5. **End of February:** check that the logging works. Then reviews on April 30, June 30, August 31 and October 31 with the fixed stop, keep and scale-up rules.

**Settled by you:** Kalshi member; H42's 94% final read; Polymarket US **support confirmed** on 2026-12-23 that this use of its API is fine, and you have the reply saved.
