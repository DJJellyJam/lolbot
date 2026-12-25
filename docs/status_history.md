# lolbot: status history

Everything the status report said up to its seventeenth update (2026-12-24, 05:10), kept as written. **Out of date in places:** sections 2-10 mostly describe the
previous model `trpr`, and figures quoted in older updates were corrected later. The current state is in `docs/status_report_2026-12-20.md`, every test in `docs/research_log.md`.

Corrected since: Polymarket US's **support confirmed** on 2026-12-23 that the use of its API is fine (the user has the reply); it wasn't only the user reading the terms.

---

# Section 1 of the twenty-second update (2026-12-24, 16:25)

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

---

# Section 1 of the twenty-first update (2026-12-24, 11:15)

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

---

# Section 1 of the nineteenth update (2026-12-24, midday)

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

---

# Status report as of 2026-12-24, 05:10

**Date:** 2026-12-24 (seventeenth update, 05:10: overnight job finished, nothing adopted; first version 2026-12-20)
**Looks at 2026 market results so far:** about 513 (kept current in every update; see section 8).
**Purpose:** research a model that estimates win probabilities for professional League of Legends matches and compares them with prediction-market prices (Kalshi, Polymarket and Polymarket US), to find betting edges.
**Status:** research and paper-trading tooling only. No orders have ever been placed. The user plans to trade the 2027 season with real money on Kalshi and Polymarket US; that needs a change to the ground rules and an order layer that doesn't exist yet (section 9).

<!-- part-n -->
## New model adopted, betting comparison, overnight job (2026-12-23, evening)

**"B average" passed all four gates and is the 2027 primary model.** Everything stays paper only.

**1. Adoption gates**

| Gate | Result | Verdict |
|---|---|---|
| 1. Stale data, 2024–25, minor leagues (8,102 series) | Log loss against the current model: 24 h −0.0118 [−0.0151, −0.0086]; 48 h −0.0123 [−0.0157, −0.0090]; 6 h −0.0122 | **Pass** |
| 2. Fresh year, 2026, run once (3,026 minor series) | 0.5428 → 0.5314: −0.0114 [−0.0172, −0.0062]. Calibration error 0.0258 → 0.0217 | **Pass** |
| 3. Next to the market price, 2026 (3,769 rows, both venues, 24 h and 6 h) | Market alone 0.5432, market + current 0.5327, market + B 0.5307: −0.0020 [−0.0052, +0.0013] | **Pass**, as "not worse"; "better" isn't shown |
| 4. Live version | 417 of 417 series match the search code (largest difference 0.00000013, limit 0.001); 39 tests and both dry runs pass | **Pass**, on the second try |

- **Gate 4 failed at first** (381 of 417) and turned up real faults, all fixed:
  - Live, both models: a patch input was always missing for upcoming matches; a team's second upcoming match counted its first as already played; a team without a known lineup was treated as if nobody had changed.
  - In the test code: some staying players looked unknown, and some roster moves used a team name known only later. This touched 5% of the rows in gates 1 and 3. Those rows were redone and both gates recomputed; the verdicts didn't change (24 h was −0.0088 before, gate 3 −0.0019).
- **Weight of the model next to the price, current → B:** Kalshi 0.58 → 0.60 at 24 h and 0.38 → 0.40 at 6 h; Polymarket US 0.38 → 0.39 and 0.35 → 0.37.
- **Leaguepedia stand-in rows:** tower margin and league are filled in all 2,166 games.

**2. Full betting rule (H35) with B, run once, July–October 2026. Report only; it did not affect the decision**

| | Current model: bets, ROI, CLV | B: bets, ROI, CLV | Same bets | Only current | Only B |
|---|---|---|---|---|---|
| Kalshi, minor | 145, +21.7% [+10.9, +33.2], +3.0¢ | 146, +22.1% [+11.8, +32.2], +3.4¢ | 106 | 38, +8.6% [−14.5, +31.5] | 39, +13.2% [−4.1, +29.5] |
| Polymarket US, minor | 207, +39.1% [+27.7, +49.9], +10.1¢ | 198, +41.5% [+30.6, +52.6], +12.2¢ | 158 | 45, +12.8% [−11.2, +35.8] | 36, +20.3% [−3.0, +43.0] |
| Kalshi, major (diagnostic) | 43, −6.1% | 42, −15.0% | | | |
| Polymarket US, major (diagnostic) | 52, −3.7% | 48, −0.4% | | | |

- **B predicts better; it isn't shown to bet better.** The results are nearly the same, and the bets only one model makes are too few to tell them apart.
- The current model's row uses the corrected code. The published figures were 137 bets, +23.3% and 197 bets, +41.7%.

**3. Overnight job: finished 05:10 on December 24, no failures. Neither idea passed; no new shadow model**

| Part | Result |
|---|---|
| B1. Leaguepedia player rows | Complete: all 72 months (2020–25), finished 02:11 |
| B2. Wider setting ranges, 2022–23 only | **No clear winner.** 13,164 trials. Chosen on one half of the weeks and scored on the other: −0.0008 [−0.0017, +0.00001]; needed at least −0.0010 with the interval below 0. B's settings that sat at the edge of their range are close to the best: changing any one alone gains at most 0.0004 |
| B3. Second divisions in the ratings | **Not shown useful.** 13,078 extra games, 99.7% of players match by name. Minor leagues −0.0004 [−0.0018, +0.0009]. Matches with a newcomer −0.0011 [−0.0024, +0.0003]: the expected direction, but not shown |

- The laptop was unplugged at 19:06 and slept from 19:20 to 19:35. The 19:30 update started five minutes late and finished normally.
- Only 2022–23 was used, so the count of looks at 2026 is unchanged.

**4. M2, futures: closed, nothing usable**
- **Buying every team** in a winner market never cost less than $1. The cheapest was $1.05 (Kalshi, Demacia Cup Global Invitational).
- **Selling every team** on Kalshi brought more than $1 in under 5% of the hours, at best 3.7¢ on about $10 tied up for three weeks. On Polymarket US the history can't settle it: 10% of its rows show a bid above the ask.
- **Longshots:** 46 teams under 10¢ won 0 times, 1.5 expected. That happens about 22% of the time with fair prices, so nothing is shown. Most of these markets opened with placeholder prices.

**5. M3, fan and region bias: closed, no fan bias**
- Popularity (2025 market volume) adds nothing to the price over 644 matches: +0.000 [−0.155, +0.165].
- Region bias couldn't be tested: 43 matches between regions with known popularity, 60 needed.

**What changed for 2027**
- `strategy.json` and `strategy_2027.md` use B with refitted calibration and weights. Edge (6¢), timing, guards and stakes are the same.
- The previous model runs all season next to it with its own weights, picks and settlement.
- H42 uses B's picks. You accepted its 94% final read.

**Question for you**
1. **Wake test:** charger in, lid closed for 30 minutes, then `powershell -ExecutionPolicy Bypass -File scripts\wake_check.ps1`. Do it after the overnight job.

Settled by you on 2026-12-23: you are a Kalshi member, and Polymarket US's terms allow this price logging (you read them; I couldn't open the page).
<!-- /part-n -->

<!-- model-search -->
## Model search (2026-12-23, unattended job, finished 15:34; written before the adoption above)

- **A better model was found; it has since been adopted.** It is the plain average of one retuned LightGBM and one logistic regression ("B average"). On 2024–25, minor-league log loss goes from 0.5796 to 0.5705: −0.0091 [−0.0116, −0.0065].
- All three finalists pass every rule. All-series log loss and calibration improve too. 2024–25 has been used as a gate many times before, so it is not fresh evidence.
- It is not just luck: over 1,897 quick trials, the best score was −0.0058 against the current model; pure luck would give about −0.0017 (1 in 20: −0.0035). 2,263 runs in all, 0 failed.
- Oracle's Elixir (OE) lacks 3,220 of 52,145 games (6%) in the minor leagues it covers, almost all from 2020–23. For 2024–25 it lacks 228 of 15,463 (1.5%), so missing games are unlikely to explain much today.
- A better log loss is not a betting edge: no market prices or 2026 results were used. The search itself changed nothing live.
- **Checked afterwards:** no leak of future results found. The Leaguepedia game scoreboards are complete for 2020–25; player rows stopped at 23 of 72 months.
- Full report: `data/reports/model_search_2026-12-23.md`.
<!-- /model-search -->

## Summary (2026-12-23, part M; written before the new model)

**First real LoL match market: not open yet.** The update watcher checks every 10 minutes. When one opens on Kalshi or Polymarket US it writes a pass/fail note
to `data/reports/FIRST_MARKET.md`, which is repeated at the top of the weekly summary and goes here in the next update.

The primary betting rule is unchanged and everything is paper only.

**Running now** (21:43 local, 2026-12-23)

| Task | Status |
|---|---|
| Price logger, every 10 minutes | Running, last at 21:34. 118 runs in the 24 hours to 19:49, no failures. No LoL match markets open on Kalshi or Polymarket US yet |
| Update watcher, every 10 minutes | Running, last at 21:33. 117 of about 118 runs in the 24 hours to 19:49, no failures |
| Daily update, 07:30 and 19:30 | The 19:30 run succeeded (finished 19:49, nothing stale); next 07:30 on December 24 |
| Paper picks | Start 2027-01-02. No primary picks expected before February |
| Overnight job | Finished 05:10 on December 24, see section 3 at the top |

**1. H42, the early-listing test (strategy 5c), amended before any 2027 data**

Price test weighted by dollars (at most $100 a pick, at the real fill price with fee), one interim read at 40 picks (99%), final read at 100 picks.
Simulated with 2026's spread, chance of passing the whole test:

| True CLV | At 40 picks | By 100, final 90% (as asked) | By 100, final 94% (chosen) |
|---|---|---|---|
| 0 (false pass) | 0.4–1.2% | 3.1–**7.5%** | 2.1–4.9% |
| +5¢ | 14–20% | 71–77% | 64–70% |
| +10¢ | 61–66% | 100% | 100% |
| +15¢ | 94–95% | 100% | 100% |

- **One change from the instructions:** a stricter interim read doesn't bring false passes under 6%, because the final read causes them. So the final read is 94% instead of 90%. It can still be changed until January 15.
- The power rows assume the size bar is met comfortably. If only just 60% of picks have $50, the test passes at most about 64% of the time, however good the price.
- **Who lists first (2026, minor leagues, July–October):** both venues listed a median of 42–72 hours before the start. Polymarket US listed first in 53–81% of the matches on both. Reported monthly in 2027.

**2. January readiness**

| Item | Status |
|---|---|
| Season-change monitor | Done. January 2026 differed only in kills per minute (+5%). Forgetting old games faster made the model slightly worse: not adopted |
| January–March scripts | Done. Weekly summary file, tested on replayed August 2026 |
| Earlier Polymarket horse race | Done. Only 77 series, all from 2025 (none exist for 2024). No sign the model adds to the price (weight −0.17 [−1.36, +0.39]); too few to settle it |
| Wake test | **Not done:** needs the lid closed for 30 minutes with the charger in |
| Late schedules | **Open:** LCK Cup, LPL and LCS Lock-In aren't posted. LEC and CBLOL Cup are, and their teams are recognised. Rechecked twice a week |
| First-real-market check | Built, passes on archived markets. Waiting for a real one |
| Always-on plan | Done: `docs/always_on_plan.md` |
| Strategy section 1 | Done: 137 bets +23.3%, 197 bets +41.7%, expectation still about 0% |

**3. Always-on plan:** a small home PC (about $230–450 once, $1–2 a month in power) rather than a cloud server (about $40–50 a month, code changes, logins on a rented machine).
- **Kalshi's API agreement matters already today,** not only for a move. It applies with or without a key: users must be Kalshi members, stored data may only serve their own trading there, and it may not be shared with third parties.
- **Polymarket US's terms:** a tool couldn't read them. You checked them on 2026-12-23: price logging is allowed.

**4. M1, repricing between games: no edge found**

| Test (Kalshi, 2 minutes after a game) | Result |
|---|---|
| Weight on the pre-match price, all leagues (verdict) | −0.11 [−0.27, +0.04]: neither over- nor underreaction shown |
| Major leagues / minor leagues | −0.28 [−0.50, −0.06] / +0.06 [−0.16, +0.29] |
| Betting rule, Kalshi | 70 bets, −4.5% [−32.5, +25.2]: not passed |
| Betting rule, Polymarket US | 98 bets, +12.5% [−10.3, +36.9]: not passed |

The majors lean towards underreaction at 2, 5 and 10 minutes. That is one split of several on the same matches, so it is a hint and nothing more. Bo3 and Bo5 were split only at 2 minutes, because of the 10-look cap. Nothing goes to the shadow book.

**What changed in the twelfth update (part L, outside review; 95 new looks; details in the research log):**
- **Reliability:** updates wait for the network, retry, and are run again when killed; the freshness guard is per team; the logger keeps full order books from first sight and already runs.
- **The guard has a price:** with twice-daily updates it would have blocked 19–24% of H35 bets for late data, 10–16% with the new update after each match. On top of that, 13.7% are blocked by matches OE never got.
- **Early listings:** Polymarket US made 37.6 of its 43.9 units on matches Kalshi wasn't quoting; with Kalshi quoting it is +11.8% [−2.9, +25.8]. Whether the early prices could be bought in size is unknown. H42 (`docs/strategy_2027.md`, 5c) tests it in 2027.
- **Backtest with all three corrections:** Kalshi 137 bets, +23.3% (before 135, +21.0%); Polymarket US at the app fee 197 bets, +41.7%, 38.6 units (before 237, +38.1%, 43.9 units).
- **Primary rule unchanged.** Late-May scale-up checkpoint withdrawn; a pilot section is drafted, not adopted.

**What changed in the eleventh update (part K; no new look at 2026 betting results):**

| Part K item | Status |
|---|---|
| 1. Readiness for January | Done, except two open checks: a task waking the laptop from real sleep, and the LCK Cup, LPL and LCS schedules (not posted yet) |
| 2. Strategy freeze | Final text ready; the freeze itself is on 2027-01-15 |
| 3. Shadow book | Not started; its rules must be written before 2027-01-15 |
| 4. Season-change monitor | Not started |
| 5. 2024–25 Polymarket horse race | Not started |
| 6. January analysis scripts | Not started |
| 7. Report housekeeping | Done in this update |

- **The live code had bugs that would have spoiled January, now fixed.** It could not read the start time of any Kalshi market (0 of 5,942), so live picks would have skipped them all without a message, and it crashed on the first match found in the Leaguepedia schedule. Also fixed: the price logger stored Kalshi's expected end as the start (about 4 hours late), Kalshi's 15¢ spread limit was missing, and voided matches never settled.
- **Dry run:** no LoL match market is open now, so two archived 2026 moments were replayed through the real live code. Mapping, pricing, fees, guards, cheapest route, logging and settlement pass. A real open LoL match market is still untested.
- **No primary picks are expected in January.** In 2024–2026 no minor-league January match was past the 4-week opener guard; the first were on February 12, 8 and 6. January still gives model-vs-market data on every minor-league series.
- **Rule details settled for the freeze:** the cheaper of YES on our team and NO on the opponent is now the booked price (a pick still needs 6¢ at the YES price), and Bo2 series are never picked.
- **2027 data file:** the switch works in simulation and keeps the 2026 history. **2027 teams:** LEC and CBLOL schedules are posted and every team maps; OpTic Gaming, Trace Esports and Xi Lai Gaming have no past team to map to.
- **Missed runs** are now recorded and reported by the daily update.

**What changed in the tenth update (part J; tests written down before running):**
- **H35 adopted (your decision):** picks from 48 h before the start, half stake for entries 24–48 h out. Live code, scheduled script and strategy updated.
- **2027 evaluation plan** (`docs/strategy_2027.md`, 5a): closing-line value, log loss, calibration and the model-vs-market regression on every minor-league series, with fixed stop / keep / scale-up rules. First useful read early April (calibration), late May (does the model still add information); bets alone can't answer before September–October.
- **Games totals with entry timing (H39): fails.** 68 bets, +16.2% [−1.1, +33.2], and prices moved against them (CLV −1.1¢).
- **Maker test (H41): fails.** 91 fills of 244 orders, +15.9% [+1.3, +32.2], but the gain on top of taker bets isn't reliable: +3.28 units [−2.32, +9.08].
- **Polymarket US Bo2 (H40):** only 22 series ever listed, one Greek league, 2 bets. Nothing to conclude.
- **Coverage:** four team names cause 198 of the 379 skipped markets. Adding them breaks nothing but gives 1 extra bet in July–October. Added to the live matching with your OK.
- **Kalshi fees:** not rounded to the cent for accounts opened on Kalshi itself (API docs; the fee PDF couldn't be read). About +1 point of ROI; the conservative fee stays the default.
- **Kalshi market types:** spreads, exact scores, team kills, objectives and first blood existed only around Worlds; no player-stat markets.

*The older updates below are kept as written; later updates and sections 1–10 replace them where they differ.*

**What changed in the ninth update (part I; every hypothesis written down before running):**
- **Why January–June had few bets (diagnostic):** mostly a market regime. Kalshi listed few minor-league matches early in 2026 (40 markets in January, 70 in February vs 500–675 a month in summer), five leagues only from July (34 of 137 bets), and within the same leagues the model and market agreed more in spring (bet rate 3–7% of series vs 12–19%). Quote quality and spreads were similar all year, and the model was slightly *more* accurate than the market in April–May. **For early 2027: expect few bets before April**; the February review will be too small to judge.
- **H35 earlier window (from 48 h): passes** (adopted in the tenth update). Kalshi +21.0% on 135 bets (vs +18.8% on 122), Polymarket US +38.1% on 237 (vs +37.9% on 200). The extra 24–48 h entries are weaker (+12.7% / +27.5%). 45% of the Polymarket US opening-book profit sits outside the 24 h window.
- **Execution costs:** buying the cheaper of YES-on-ours and NO-on-the-opponent saves 0.55¢ per Kalshi bet (no systematic YES overpricing here); now logged in paper picks. Kalshi's fee rounds up per order, not per contract: about +1 point of ROI at 10+ contracts (backtest keeps the conservative bound until the fee PDF is read). Resting bids at fair − 6¢ turned out to be at or above the ask at signal time, so the test was not a real maker test.
- **Liquidity incentives:** Kalshi's program ends 2027-01-01 and needs resting orders; Polymarket US rewards resting orders too. The bot only takes, so neither applies.
- **New variables both fail the gate:** coach draft quality (H32; persists within teams, r 0.38, but not when coaches move, r 0.10; log loss +0.0002) and an aging curve at the season reset (H33; log loss +0.00005, no opener year improved). H34 skipped. The opener guard stays.
- **Mapping:** final re-check on 5,493 Kalshi markets: 0.25% wrong with the live rule, and all 14 are harmless same-day OE re-registrations: **true wrong rate 0**. Skips 6.9%.

**What changed in the eighth update (part H follow-up; H30 and H31 written down before running):**
- **H30 fails.** The conservative entry-timing rule on Kalshi January–June 2026 (new 1-minute data for every market): 24 bets, −3.4% [−33.6, +26.1], CLV −1.0¢. Low power, but it fails as written, so the pre-agreed plan applies: paper stakes halved (eighth Kelly, cap 2.5%), the fixed 6 h rule scored alongside, expectation about 0%, no real-money discussion before the end-of-February review.
- **A second backtest bug, fixed:** a good quote was carried forward past newer unusable quotes (book gone empty or wide), so some entries bought prices that no longer stood. Corrected conservative July–October: **Kalshi +18.8% [+6.2, +31.1] on 122 bets; Polymarket US +37.9% on 200.**
- **Polymarket US long shots audited:** orientation and settlement correct (58 of 58), quotes live. The excess sits in mispriced opening books (a market's first 6 h): entries there +58.5%, later ones **+27.7% on 127**, the figure to plan on until depth logs show the size behind those quotes. Kalshi's cheap contracts did not lose (+46% base, +2.6% conservative); Kalshi has no opening-book effect in the window.
- **The edge is the model, not a market bias (H31):** minor-league prices do underprice favourites (calibration slope 1.1–1.4), but no no-model rule makes money: buying underdogs loses 16–21%; buying what the calibration curve calls cheap finds no 6¢ edges (at 2¢, about 0%). In July–October the model beats both with paired CIs above 0; in January–June it doesn't beat the calibration rule (both about 0).
- **By month:** Kalshi Jul +10%, Aug +25%, Sep +39%, Oct −4% (8 bets); Polymarket US Jul +37%, Aug +26%, Sep +81%, Oct +11%. No steady decline within July–October, but nothing in February–June.
- **Mapping:** EDG Youth Team and LUA EClub now map correctly (one-way academy guard, academy-alias guard, explicit rename table).

**What changed in the seventh update (part H; checks written down before running):**
- **Entry timing survives every check** (superseded by the eighth update: quote fix and H30). The most conservative version (live-code predictions from data a day earlier, entry 2 minutes after the signal, ask + 1¢) keeps Kalshi at **+19.8% [+7.1, +32.3] on 130 bets** (76% of +26.1%) and Polymarket US at **+36.8% [+25.7, +47.7] on 217** (82% of +45%). CLV vs the closing mid / closing bid: Kalshi +3.1¢ / +0.8¢, Polymarket US +9.9¢ / +9.1¢.
- **A real data bug was found and fixed:** Polymarket US history points were stamped at the start of their minute but showed its end, so all earlier Polymarket US backtests had up to one minute of lookahead. Fixing it changed H27 by about 1 point.
- **Prices and exclusions are clean:** Kalshi entries use the ask standing at the end of the minute; the "team played in between" rule, rebuilt from the schedule alone, changes 4 entries.
- **Where the excess sits:** bets win about 10 points more often than even the closing price implies, spread across edge sizes, prices, hours and most leagues. **The same rule in major leagues shows no excess** (Kalshi −4.4%, Polymarket US +13.9%, wins equal the close), which argues against a pipeline leak and for real mispricing in thin markets. Not proven.
- **Capacity in dollars (Kalshi):** $100 bets capped at 10% of the volume traded after entry: +$1,653 on $9,984 over 4 months (about $410 / month, +16.6%); at a 25% cap about $540 / month. $500 bets don't scale (+2.4% at a 10% cap).
- **Team mapping:** a new schedule confirmation (Leaguepedia must list the same pair within 6 h, in a league that fits) halves wrong maps on 5,493 Kalshi markets of 2026, from 1.35% to 0.66%, for 2.1 points more skips (7.0%). About 0.4% is truly wrong (LUA EClub and EDG Youth Team); the rest are teams OE re-registered that day, which is harmless.
- **Season-opener guard stays:** entry timing on 2026 minor-league openers lost 4.6% (24 bets), and the market beat the model by 0.07 log loss there.

**What changed in the sixth update (part G; hypotheses H27 and H29 written before testing):**
- **New edge: entry timing (H27, passes).** Checking prices every 10 minutes from 24 h to 30 minutes before the start and betting the first time the edge is ≥ 6¢ beats the fixed 6 h bet on both venues (Jul–Oct 2026, minor leagues): Kalshi +26.1% [+14.8, +37.2] on 151 bets vs +8.1% on 63; Polymarket US (API fee) +45.0% [+34.4, +55.3] on 260 bets vs +35.9% on 117. **Adopted** in the paper strategy and the live code.
- **Checks on it:** the entry prices were real (most lasted an hour or more; prices then moved about 5–6¢ our way by the start), and a placebo with shuffled predictions lost 8–20% in every variant, so the profit comes from the model. But realized returns are well above what the entry edge implies, the market is more accurate than the model at every time, and an unfound leak can't be ruled out. **A leak test with live-code predictions (data from a day earlier) is running.**
- **Capacity is the real limit:** the median Kalshi market we'd bet trades about $1,500 between entry and start, and usually nothing in the hour after entry. Expect tens of dollars per bet, perhaps low hundreds, until the depth logs show more.
- **H29 (bet Polymarket US when Kalshi isn't pricing) couldn't be re-tested:** only 12 eligible series in April–June.
- **January readiness:** paper picks every 10 minutes from January 2 (task `lolbot-paper-picks`), one pick per venue and series, a new busy-team guard; daily update fixes (a missing new-year OE file is a warning in January, freshness compared only with covered competitions, weekly refresh of next season's rosters); 2027 tournaments and team identity refreshed.

**What changed in the fifth update (part F; hypotheses H24–H26 written before testing):**
- **No adverse selection found, and no cross-venue rule adopted.** A blend of the model with both venues' prices (H24) did no better than the model plus Polymarket US alone. The registered divergence filter (H25) never flagged a bet. Follow the leader without the model (H26) returned −0.6% [−9.2, +8.4] on the first trigger per series and −6.0% across all triggers.
- **Where best execution's extra return comes from:** series where Kalshi had no usable price at the bet time (29 bets, +65%). Where both venues had fresh prices, the edge was +10%, the same as Kalshi alone. It is a "only one venue is pricing it" effect, not routing to the slower venue. Not adopted until the depth logs show those quotes had size.
- **Tournament names fixed.** The stand-in now has a fixed table of 48 competitions OE covers (Worlds, KeSPA Cup, LCK CL, WSCI…), and the learned table is rebuilt daily instead of weekly. Every January 2027 competition OE covered in 2026 maps; 9 new pages don't (two may be renamed leagues) and are picked up once OE has their games.
- **Live league label fixed.** Picks labeled a match with the team's last OE league, so a January LCK/LPL/LEC match of a team whose last game was an invitational (DCGI) was labeled DCGI. It now uses the match's Leaguepedia tournament, else the team's home league.
- **2027 paper strategy written** (`docs/strategy_2027.md`): Kalshi primary, Polymarket US second track, minor leagues, edge ≥ 6¢, frozen blends and guards; frozen from 2027-01-15. One gap: paper picks run only twice a day, which sees about a third of matches; an hourly run needs the user's OK.

**What changed in the fourth update (part E; hypotheses H19–H23 written before testing):**
- **Fees.** Polymarket US API takers pay a flat 0.0695·p·(1−p), not the app's 0.11 (every market's `feeCoefficient` field still says 0.11). At the API fee, Polymarket US returns +12.3% at 6 hours (264 bets). The backtest has a `--polyus-theta` option; paper picks keep 0.11 to stay conservative.
- **Best execution (H19).** Betting at whichever of Kalshi and Polymarket US is cheaper after fees returned +25.4% [+9.9, +41.7] on 109 bets (July–October, minor leagues, edge ≥ 6¢). That beats Kalshi alone (+8.1%) but not Polymarket US alone (+30.3%), and it routes 80% of bets to Polymarket US. **Not adopted** until depth is logged.
- **Arbitrage (H20).** On new Kalshi 1-minute candles, Kalshi YES plus Polymarket US NO (or the reverse) cost under $1 after fees at some point in 30% of series, but most crossings were small (median 1.3¢) and short (median 2 minutes). The big ones came from one venue lagging news. Settlement rules match except on edge cases, and results disagreed on 1 of 1,582 series. Not actionable without depth.
- **Polymarket US props (H21).** It lists none: only series winners, Bo2 three-way markets and futures. Nothing to backtest.
- **Leaguepedia stand-in (H22).** With full-season name matching it recovers **50%** of the staleness cost (56% major, 47% minor), up from 24%. Dropping the 14 inputs it can't fill, or training with them blanked, did no better. Current handling kept.
- **Regular-season Bo5 (H23).** The cause is that the market knows more there, not the calibration (a stage-specific calibration made it worse). **Regular-season Bo5 is now excluded from picks.**

**What changed in the third update (Polymarket US, automated data):**
- **Polymarket US is now a research venue next to Kalshi** (the user confirmed it is available to them). Its public API has full 1-minute price history with real bid and ask, so the backtests were re-run with real prices and the real taker fee. At 6 hours it returned +12.6% [+4.3, +20.7] (213 bets); the frozen rule returned +35.5% on 94 bets. That covers only July–October, and the excess comes from 41 bets that Kalshi didn't list. **Not adopted** until order-book depth is logged; it is in paper picks. See section 5.
- **Data is now fully automated.** Oracle's Elixir downloads through the Google Drive API with the user's own read-only sign-in (tested). Leaguepedia, with the user's bot password, fills the days OE hasn't published yet. A scheduled daily update runs at 07:30 and 19:30 and writes `logs\ERRORS.txt` when anything fails or goes stale.
- **The price logger is registered.** (Planned for 2027-01-02; started 2026-12-22, see part L.) It runs every 10 minutes, on Kalshi, Polymarket and Polymarket US, with order-book depth.
- **Pre-match lineups: no usable source.** Knowing the real LPL lineups in advance would not have helped anyway (log loss −0.006 to +0.007).
- **The Leaguepedia stand-in for missing OE days** recovers 76–90% of the staleness cost in major leagues, but only 24% overall so far. A rerun with full-season name matching is running.

**What changed in the second update (part C):**
- **Stress checks on the adopted strategy.** The edge is shrinking: +16.5% in Q2, +4.0% in Q3. A realistic January estimate is about 0% to +4%. Against prices you could actually sell at, the closing-line gain disappears (−4.3¢ per bet), so the profit depends on holding to settlement. The frozen rule (minor leagues, edge ≥ 6¢) is fragile: without its best two months it is −0.30 units. See section 5.
- **No integrity or exit rule helps.** Late price drops against minor-league bets lose heavily, but every usable rule to avoid or exit them does worse than betting at 6 hours.
- **Playoffs.** The live code now sets the playoffs flag. The flag barely matters, but regular-season Bo5 is a real weak spot for the model.
- **Four new variables tested, none adopted:** roster-overlap decay (H15), rotation risk (H16), a league-strength scale for transfers (H17) and market efficiency by league (H18). The season-opener guard stays.
- **Lineup speed research.** LPL lineups appear about 7–9 hours before matches, earlier than the 6-hour bet. LCK is about 1 hour before. Nothing built yet.

**What changed in the first update (2026-12-21):**
- **Robustness review (part A).** A side leak was found and fixed. Fees were verified from Kalshi's public API. Closing-line value and horse-race tests were added, along with breakdowns of where the profit comes from.
- **New variables (part B, hypotheses written before testing).** Roster-adjusted lineups (H1) and patch adaptation (H4) were adopted. The adopted model is `trpr`, and its honest version is `trprroster`. The other pre-match variables tested (H2, H3, H5–H12) were dropped.
- **Draft research (H13, H14).** A post-draft model adds a little; its patch strength of the picked champions is kept. Kalshi prices during the draft were tested on new 1-minute data (H14): no betting edge.
- **Downloads complete.** Kalshi 1-minute map candles, all Polymarket prop and per-game price history, and the Leaguepedia rosters, schedules and coach moves.
- **Other market types re-tested.** Polymarket handicaps, games totals, per-game winners, first blood and kills were all run with the honest model. A second leak was found and fixed (3-hour price buckets). The Polymarket results that remain are not credible without order-book data.
- **Live pipeline.** Freshness and season-opener guards, an end-to-end replay of archived prices, and a daily update routine.

## 1. Ground rules and environment

- **Rules set by the user** (in the project's `CLAUDE.md`): never place bets or orders, never create accounts, use only public endpoints with no API keys or logins, and ask before installing anything large.
- **Rule change (2026-12-21):** logins the user sets up themselves are allowed for read-only data access. In use: the Google Drive API for OE and a Leaguepedia bot password. Never a betting or trading account. Their secrets live in `%USERPROFILE%\.lolbot\`, outside the repo and ignored by git.
- **Drive permissions:** read-only, plus `drive.file`, which can create and delete only files lolbot makes. Each OE file is copied into the user's Drive, the copy is downloaded and then deleted. This avoids Google's download quota on the shared files (chosen by the user).
- **Real-money autonomy:** the user has said they may later give "the bot" a Kalshi account with limited funds. That's not allowed under the current rules. If it happens, it should be an explicit decision by the user, with hard limits, after a period of paper trading.
- **Environment:** Windows 11, PowerShell 5.1, Python 3.14 in a `.venv`. Installed packages: pandas, numpy, pyarrow, scikit-learn 1.10, lightgbm 4.7, matplotlib, plus scipy as a dependency.
- **Code:** in `src/lolbot/`, kept in a private GitHub repo with regular commits. All data stays out of git under `data/`. An earlier accidental data commit was removed from history.
- **Evaluation protocol:**
  - The models never see the future: every prediction uses only earlier games.
  - Settings are tuned on 2024–2025 (validation).
  - 2026 is the test window.
  - The models are retrained every month on all games before that month.
  - **Since part B:** a new variable is kept only if it improves 2024–25 walk-forward series log loss *and* calibration with honest lineups. It must also not make 2026 Kalshi closing-line value worse. Each hypothesis was written down before it was tested.

## 2. Data

| Source | What | Size |
|---|---|---|
| Oracle's Elixir (OE) | Game-level data 2020–2026, 12 rows per game (10 players, 2 teams) | 2026 file: 10,002 games, ends 2026-12-20. **Now downloaded automatically** through the Drive API (copy, download, delete), twice a day; skipped when unchanged. |
| Kalshi (public API) | KXLOLGAME series winner | 5,942 markets |
| | KXLOLMAP per-game winner | 10,518 markets |
| | KXLOLTOTALMAPS "over N.5 games" | 2,814 markets |
| | Hourly price history | ~964k candles (bid/ask/last/traded high-low). Prices exist only from late Oct 2025. |
| | **1-minute candles for per-game (map) markets** (new) | 645,210 candles for 9,846 matched markets, from 60 min before to 10 min after each game's start |
| Polymarket (Gamma + data-api) | Match-winner markets | 3,795 |
| | Other types: handicap, games total, per-game winner, first blood, total kills | 41,990 listed; **download complete**: 383,851 price points |
| | Price resolution | 15-minute buckets for newer match-winner markets. For props and per-game markets, mostly 5-minute, 30-minute or **3-hour** buckets. This is a mid or last-trade series, not an order book. |
| Leaguepedia (public Cargo API) | Roster changes, 2027 tournament rosters, match schedules, coach moves (7,501 since mid-2023), team redirects | **Complete.** Now signed in with the user's bot password: 2 seconds between requests, slowing down after rate limits. |
| | **Game scoreboards** (new): results, lineups, picks and bans, basic player stats | All of 2026 (Jan 1 – Dec 22). Used to fill days OE hasn't published yet. |
| | **Game scoreboards 2020–2025** (new, stored separately, not used by the model) | All 72 months of games; player rows for 23 of 72 months. Used to count the games OE lacks. |
| Polymarket US (public gateway, no key) | LoL match markets (series 33) | 1,873 markets (1,845 events, Apr 15 – Nov 14 2026), 1,872 settled. 89.4% matched to OE; results agree 99.9%. |
| | 1-minute price history with real YES and NO asks | 4.93M points. Median spread 1¢; quotes wider than 15¢ are dropped. |
| Live price snapshots (`price_logger`) | Prices plus full order books of every LoL match market on Kalshi and Polymarket US from the first run that sees it (Polymarket: top 10 levels within 48 hours) | **Running since 2026-12-22**, every 10 minutes. No LoL match market has been open yet; tested on open Kalshi Dota 2 and Polymarket US NFL markets. |

**Team mapping:** markets are linked to OE series by fuzzy team-name matching within ±48 hours (custom similarity, rare-word and academy-suffix rules).
- 94.7% of markets were matched on each venue.
- Where a matched market has settled, its result agrees with OE's 99.8–99.9% of the time.
- 9,866 per-game markets checked against the actual game winner agree 100%.
- Polymarket first-blood and kills markets agree with OE results 99.6% and 100% of the time.
- Ambiguous matches (1–2%) are excluded.

**Checks for information leaking from the future:**
- OE start times match Polymarket schedules (median +7 minutes).
- Prices are taken strictly before the cutoff, with a maximum staleness.
- Polymarket buckets are timestamped at the bucket's end.
- When betting early, any series where either team played in between is dropped.
- For later games in a series, the **whole price bucket** must start after the previous game ended. This was fixed on 2026-12-21: before, only the bucket's end was checked, so a 3-hour bucket could carry a price set before a result the model already knew.
- **Side leak (fixed 2026-12-20):** the series calibration had an intercept that learned "the game-1 blue side wins more often". Game-1 sides aren't known hours ahead, so calibration is now side-neutral. See section 5.

## 3. How it was built

1. **Setup.** Project layout, the OE downloader, and a price logger (scheduled from 2027-01-02, every 10 minutes).
2. **Processed tables** (`data.py`). Team-games, player-games, games, and series inferred from game-ID prefixes or team pair plus an 8-hour gap. Best-of format is inferred from the winner's game count.
3. **Ratings.**
   - Plain Elo (`elo.py`).
   - A hybrid player-plus-team Elo (`ratings.py`): strength = 0.8 × average of the lineup's player ratings + 0.2 × the team rating, with ratings partly reset each season and a starting penalty for new players.
4. **Win model** (`features.py`, `gbm.py`).
   - **Inputs:** LightGBM on 45 blue-minus-red difference features:
     - each team's recent form (exponentially weighted averages of gold/XP/CS leads, objectives, kill rates, vision, damage, rest days, recent games);
     - each player's recent form across all their teams, averaged over the lineup;
     - experience, newcomers and roster overlap;
     - the hybrid rating gap, constrained so a higher rating can only help.
   - **Side:** predictions are made side-neutral by averaging with the side-swapped prediction.
   - **Retraining:** monthly from 2024, with the tree count fixed by early stopping on 2024–25 (257 trees).
   - **Series odds:** series probability comes from the per-game probability via the independent-games formula, then a per-best-of calibration fitted on 2024–25. That calibration is now **side-neutral**: it is fitted on both orientations with no intercept.
5. **Honest lineups** (`lineups.py`).
   - **Previous lineup** (`gbmlast`): each series' first game is re-predicted with each team's lineup from its previous game.
   - **Roster-adjusted** (`--mode roster`, H1, adopted): applies Leaguepedia roster moves announced at least 24 hours before the bet.
6. **Adopted model `trpr`** = roster-adjusted lineups (H1) + patch adaptation (H4, `extra_features.py patch`). H4 tracks how a team's results compare with expectation in the first games after a patch change. The honest version used for all betting figures is `trprroster`.
7. **Market data and matching** (`market_history.py`, `matching.py`), as described in section 2.
8. **Backtest** (`backtest.py`, `ext_backtest.py`).
   - **Prices:** Kalshi bets are bought at the ask plus the real taker fee, ceil(0.07·P·(1−P)), verified from Kalshi's public series API. Polymarket bets cost the price plus an *assumed* 1¢.
   - **Blend:** model and market are combined by a logistic regression on logit(market) and logit(model), with no intercept.
   - **Rolling test:** each month, the blend weights, edge threshold and league scope (all vs minor) are chosen from earlier months only, and bets are placed only in that month. One bet per series.
   - **Reporting:** bootstrap 90% intervals and a quarter-Kelly bankroll simulation (5% cap per bet). Paper picks use eighth Kelly with a 2.5% cap since H30 failed.
   - **Entry timing** (parts G–J, `scripts/research/`): the current rule is tested on 1-minute prices with conservative mechanics (section 5).
9. **Robustness tooling** (`robustness.py`): closing-line value, horse race, profit breakdowns, blend calibration, integrity filters.
10. **Draft models** (`draft.py`, `draft_post.py`, `draft_window.py`): ban and champion-pool variables, a post-draft per-game model, and the draft-window price analysis.
11. **Live tooling** (`live.py`, `freshness.py`, `identity.py`, `scripts/update_daily.ps1`): predictions for matches not yet played, a frozen strategy file, a paper-trading log, settlement, the guards in section 7, and 2027 team identity. Also `daily.py` (scheduled update), `lp_bridge.py` (Leaguepedia stand-in), `polyus.py`, `runs.py` (run records and missed runs) and `scripts/dry_run_live.py` (end-to-end test).

## 4. Win-model accuracy (2026 test, series log loss, lower is better)

| Model | All series (n=4,514) | Major leagues (n=1,494) |
|---|---|---|
| Plain Elo | 0.5931 | 0.6234 |
| Hybrid player+team Elo | 0.5613 | 0.5954 |
| LightGBM, team form only | 0.5515 | 0.5827 |
| + player form, experience, roster continuity | 0.5471 | 0.5825 |
| + monthly retraining (`gbm`, actual lineups) | 0.5441 | 0.5772 |
| + recency weighting (half-life 365 / 730 days) | 0.5449 / 0.5433 | 0.5788 / 0.5777 |
| + per-position player features and tuned settings | 0.5438 | 0.5789 |
| + champion-pool × current-patch strength (empirical patch effect) | 0.5439 | 0.5774 |

**With honest lineups** (what a live system knows hours before the match):

| Model | 2026 series log loss | Accuracy | 2024–25 gate |
|---|---|---|---|
| Previous lineup, side-neutral (`gbmlastN` = `trbaselast`) | 0.5646 | 70.4% | 0.5757 |
| + roster-adjusted lineups (H1, `trbaseroster`) | 0.5577 | 70.8% | 0.5720 (t −2.8) |
| **+ patch adaptation (H4, `trprroster`, adopted)** | **0.5574** | **70.9%** | **0.5710** (t −4.1 vs H1 alone) |
| Actual lineups, same features (`trpr`), for reference | 0.5441 | 72.1% | |

- **Roster moves recover about a third** of the gap between previous and actual lineups. Announced moves explain only 3.1% of first-game lineups, while 25.7% actually differ: most changes are substitutes and benchings decided late.
- **Dropped variables (no gain on the 2024–25 gate):**
  - H2 season-start rating reset;
  - H3 region-adjusted transfers ("movers"), despite a +2-point residual diagnostic;
  - H5 schedule and travel;
  - H6 and H6b blue side by patch or by game number;
  - H7 Fearless pool depth;
  - H9 coaching changes;
  - H10 ban absorption;
  - H11 ban resilience;
  - H12 meta-weighted pool depth.
- **Part C variables (also dropped):**
  - **H15 roster-overlap decay.** Shrinks team-form features toward the league mean when few current players were part of that form. Worse on the gate (+0.0012, t +3.5) and no better on season openers (2024 +0.0021, 2025 0.0000, 2026 +0.0004). Team form isn't only the players', and player form already carries who moved.
  - **H16 rotation risk.** Averages predictions over likely lineups, using how often each possible substitute has started recently. Gain −0.00038 (t −2.5), but a control with the substitute probabilities shuffled between teams gets −0.00032. So 85% of the gain is generic softening, not knowing who rotates.
  - **H17 league-strength scale for transfers.** League offsets fitted from international games, applied to players who changed league. Log loss −0.0006 (t −2.0), but calibration got worse (ECE 0.0212 vs 0.0210), so it fails the gate. The closest to useful; a version built into the ratings would be a new hypothesis.
  - **H18 market efficiency by league** as a blend input. Which leagues the market prices worse isn't stable between halves of 2026 (correlation +0.15), and out of sample it adds nothing (0.5517 vs 0.5515).
- **H8** (does the Leaguepedia schedule reveal the game-1 blue side?): no. The listed Team1 is the game-1 blue side only 49.1% of the time, so the side intercept stays off.
- **Post-draft model (H13).** Per game, the patch strength of the champions actually picked improves on the pre-draft probability: 2024–25 −0.0013 log loss (t −4.0), 2026 −0.0017 (t −3.2). Proficiency on the picked champion and bans add nothing. The gain is small: 0.6068 → 0.6056 per game.

**Proposed, not adopted (model search, 2026-12-23):** the average of a retuned LightGBM and a logistic regression. It was not run on 2026, so it has no row above.

| Same series, honest lineups | Current model | Proposed | Difference [90%] |
|---|---|---|---|
| 2024–25, all series (n=11,010) | 0.5712 | 0.5615 | −0.0097 [−0.0118, −0.0075] |
| 2024–25, minor leagues (n=8,102) | 0.5796 | 0.5705 | −0.0091 [−0.0116, −0.0065] |
| 2022–23, minor leagues (n=11,505; used to choose it) | 0.5969 | 0.5903 | −0.0067 [−0.0084, −0.0049] |

The 0.5712 differs slightly from the 0.5710 above because calibration here uses only earlier data.

## 5. Betting results

**Which result counts now:** the current rule is the entry-timing rule with the 48 h window (H35), in the table at the end of "Entry timing" below. The sections before it describe the earlier fixed 6-hour rule and are kept as the record of how the evidence developed. The expectation for 2027 is about 0% per bet.

Unless stated otherwise, figures are 2026 rolling month-by-month tests.

### Series winner, actual lineups (`gbm`, upper bound, NOT achievable live)

| Hours early | Kalshi bets | Kalshi return [90% range] | Polymarket bets | Polymarket return [90% range] |
|---|---|---|---|---|
| 0 | 277 | +6.6% [−0.5, +13.9] | 100 | +28.7% [+14.9, +43.7] |
| 6 | 174 | +19.8% [+9.7, +30.0] | 185 | +24.9% [+14.2, +36.3] |
| 12 | 171 | +19.7% [+8.9, +30.0] | 108 | +38.2% [+24.7, +51.2] |
| 24 | 125 | +13.8% [−1.3, +28.1] | 103 | +33.0% [+19.2, +46.2] |
| 36 | 140 | +17.3% [+6.0, +28.6] | 78 | +46.3% [+33.5, +58.8] |

### The lineup audit

These figures give the model each game's actual lineup, which isn't known hours before the match. Re-predicted with each team's previous lineup:

| 2026 | Actual lineup (`gbm`) | Previous lineup (`gbmlast`) |
|---|---|---|
| Series log loss | 0.5441 | 0.5636 |
| Kalshi, 6h early | +19.8% [+9.7, +30.0] (174 bets) | +10.6% [−0.1, +21.0] (186 bets) |
| Polymarket, 6h early | +24.9% [+14.2, +36.3] | +7.5% [−5.4, +20.2] (150 bets) |

**By lineup situation** (Kalshi, the same 2,550 series at every lead, log loss):

| Group | Market 12h | 6h | 1h | At start | Model (actual lineup) |
|---|---|---|---|---|---|
| Same lineup as last game (2,045) | 0.566 | 0.560 | 0.557 | 0.556 | 0.571 |
| Changed within the split (377) | 0.551 | 0.536 | 0.526 | 0.514 | 0.506 |
| Changed after a break of more than 21 days (128) | 0.607 | 0.597 | 0.600 | 0.589 | 0.603 |

- **Same lineup:** the market beats the model at every lead.
- **Lineup changed mid-split:** the model with the real lineup beats the market, which learns the lineup gradually, mostly in the final hour. **The largest edge is knowing the lineup early.**

### Honest results, step by step (Kalshi, 6h early, rolling)

| Model | Bets | Return [90% range] | Mean CLV (t) | CLV > 0 | Polymarket (unverified) |
|---|---|---|---|---|---|
| Previous lineup, with side intercept (`gbmlast`) | 186 | +10.6% [−0.1, +21.0] | | | +7.5% |
| **Side leak removed** (`gbmlastN`) | 213 | +7.1% [−3.0, +16.8] | +1.73¢ (2.8) | 61% | +3.0% |
| + roster-adjusted lineups (`trbaseroster`) | 292 | +5.3% [−1.5, +12.4] | +1.37¢ (3.0) | 63% | +6.5% |
| **+ patch adaptation (`trprroster`, adopted)** | 287 | **+8.3% [+1.1, +15.8]** | +1.60¢ (3.2) | 65% | +11.6% [−0.3, +23.2] |

- **Side leak.** The calibration intercept (about +2.5 points to the game-1 blue side) used information the market doesn't have. Kalshi prices the side at about zero, although game-1 blue wins 51–56% of OE series. Removing it cut the honest return from +10.6% to +7.1%.
- **Closing-line value (CLV) is the strongest evidence of a real edge.** After a bet, the Kalshi price moves toward the model: on average 1.6–1.7¢, t about 3. The market absorbs the model's information during the day. In a regression of the close on price and model, the model's coefficient has t 10.8 at 12h, 5.8 at 6h and 1.4 at 1h.
- **Where the adopted model's profit comes from** (+13.9 units):
  - by tier: minor leagues +5.1% (250 bets), majors +30% (37);
  - by side: underdogs +24.5%, favourites +4.5%;
  - by price: contracts under 20¢ are −61% on 18 bets; excluding them, +9.4%;
  - **over time:** without the best month +6.0 units; **without the best two months +1.1 units**;
  - by league: without the best three leagues +6.2 units.
- **Polymarket US re-cost** (official fee page): taker fee θ·p·(1−p) with θ 0.11 for small accounts, which is higher than Kalshi. With the fee, the adopted model's Polymarket figure falls from +11.6% to +5.4% [−5.8, +16.4]. The user has since confirmed that Polymarket US is available to them.
- **Not adopted:**
  - a situation-aware blend;
  - sum-to-1 blend weights (worse: +3.5%);
  - waiting and rechecking 1 hour before the start (+6.1%, worse than betting at 6h because it gives up the CLV).

### Stress checks on the earlier fixed 6-hour strategy (part C, diagnostics only)

**Edge decay: the edge is shrinking.**

| Quarter | Rolling bets | Return [90% range] | Mean CLV (t) | Model − market log loss, all series |
|---|---|---|---|---|
| Q1 | none (rolling starts in April) | | | +0.014 (n 457) |
| Q2 | 104 | +16.5% [+4.0, +28.7] | +2.11¢ (3.1) | +0.006 (n 886) |
| Q3 | 176 | +4.0% [−4.6, +12.7] | +1.33¢ (1.9) | +0.012 (n 1,146) |
| Q4 (Oct–Nov) | 7 | +2.6% | +0.79¢ (0.9) | +0.092 (n 123, offseason events) |

At 6 hours the model alone is less accurate than the market in every quarter; the edge exists only in the blend.

**Closing-line value against prices you could actually trade.** The 287 bets pay 2.9¢ on average in spread and fee to enter. Selling at the closing bid would cost another 3.0¢.

| | CLV vs entry mid (t) | Close mid − our all-in cost | Sell at close bid, net of fee (t) | Share > 0 |
|---|---|---|---|---|
| All | +1.60¢ (3.2) | −1.34¢ | −4.34¢ (−8.4) | 11% |
| Favourites (178) | +1.25¢ (2.2) | −1.59¢ | −4.51¢ | 9% |
| Underdogs (109) | +2.17¢ (2.4) | −0.93¢ | −4.06¢ | 14% |
| Major (37) / minor (250) | +1.64¢ / +1.60¢ | −0.84¢ / −1.42¢ | −3.43¢ / −4.47¢ | 3% / 12% |

- The price moves our way by about half of what we pay to enter. If the closing price were the true probability, these bets would return **−2.3%**, not the +8.3% realised.
- The bets only pay because the model knows something the close doesn't. On all 2,611 Kalshi series, the model still predicts results beyond the closing price (coefficient 0.26, t 3.6; minor leagues t 3.3, majors t 1.6).
- CLV is largest for 35–50¢ contracts, where the close nearly covers costs (−0.2¢).
- **Holding to settlement is required.** There is no profitable early exit.

**Late moves against the model (integrity).**
- Minor-league bets whose price fell 5¢ or more by 1 hour before the start: 13 bets, −43.9%. The rest made +10.6%. This uses later prices, so it isn't a usable rule.
- Usable versions both do worse than betting at 6 hours and holding (+8.3%):
  - wait and recheck at 1 hour, skipping big moves against: +7.0%;
  - bet at 6 hours, then sell at the 1-hour bid after a big move against: +8.0%. Exiting loses 51% on those bets, against 44% held, because of the exit spread and fee.
- The late moves are probably lineups or news that arrive too late to act on.

**How fragile the fixed 6-hour rule is** (the frozen rule at the time, since replaced by entry timing). Blend refitted monthly on earlier months, fixed rule, April–November:

| Min edge | Minor leagues | All leagues | Majors |
|---|---|---|---|
| 4¢ | +10.6% (143) | +7.5% (232) | +2.7% (89) |
| 5¢ | +8.8% (102) | +3.4% (167) | −5.0% (65) |
| **6¢ (the rule then)** | **+9.0% [−9.7, +28.8] (74)** | +0.4% (114) | −15.4% (40) |
| 7¢ | +15.8% (54) | +5.5% (83) | −13.9% (29) |
| 8¢ | +9.3% (39) | +1.2% (62) | −12.5% (23) |

- Minor leagues are positive at every threshold (+6% to +16%), but no 90% range excludes zero.
- That rule makes only 74 bets in 8 months: +3.14 units in all, +0.75 without its best month, **−0.30 without its best two months**.
- No new rule was chosen; this is a report of fragility only.

**Playoffs and Bo5.**
- The OE playoffs flag barely matters. It ranks 48th of 49 inputs, and flipping it moves predictions by 0.0008 on average.
- Kalshi at 6 hours, series log loss (market / model):
  - regular-season Bo3: 0.536 / 0.552 (1,425 series);
  - **regular-season Bo5: 0.566 / 0.607 (247 series). The model is much worse.**
  - playoff Bo3: 0.627 / 0.596 (79 series);
  - playoff Bo5: 0.581 / 0.579 (312 series).
- There are too few bets in these groups to act on: playoffs 24 bets, regular-season Bo5 15 bets (−3%).
- **Diagnosis (H23, part E):** 64% of the Bo5 calibration data was playoffs. Before calibration, the model's slope is 0.52 on regular-season Bo5 against 0.77 on playoffs. 104 of the 325 regular-season Bo5 series in 2026 were international events. A separate calibration for regular-season Bo5, fitted 2024 → 2025 and back, made log loss worse (+0.017, se 0.006), so it failed the gate. **Regular-season Bo5 is excluded from picks** until a fix passes.

**Realistic current estimate (updated 2026-12-22):** about **0%** per Kalshi bet going into 2027, possibly slightly negative, because H30 found no edge in January–June. This replaces the earlier 0% to +4% estimate, which came from the fixed 6 h rule.

### Polymarket US at a fixed lead (real bid/ask and real taker fee)

- **Fee:** taker fee 0.11·p·(1−p) for app users, a flat 0.0695·p·(1−p) for API takers (confirmed in part E); makers pay nothing. Costs in the table are the real ask plus the app fee; API-fee figures are below it.
- **Accuracy at 6 hours:** market 0.5571 vs model 0.5751 (1,537 series). As on Kalshi, the market is the better forecaster overall.
- **Rolling taker returns:**

| Lead | Kalshi | Polymarket US |
|---|---|---|
| 0 h | +6.9% | +11.7% [+3.5, +19.3] (235 bets) |
| 6 h | +8.3% | +12.6% [+4.3, +20.7] (213 bets, Jul–Oct only) |
| 12 h | +13.6% | +9.7% |
| 24 h | +0.9% | +9.9% |

- **At the API fee (0.0695):** 0 h +9.8% (298 bets), 6 h +12.3% (264), 12 h +20.9% (162), 24 h +13.4% (135). More bets qualify, so returns per bet move little.

- **Fixed 6-hour rule (minor leagues, edge ≥ 6¢):** 94 bets, +35.5% [+17.8, +53.0]. Kalshi over the same July–October: 63 bets, +8.1%.
- **Concentration:** by month, July +7.7% (169 bets), August +43.7% (26), September +43.5% (17). Without the best month +7.7 units; without the best two, +2.8 units.
- **Where the excess comes from:** on series both venues listed, returns are the same (Kalshi +10.8%, Polymarket US +11.4%). The extra comes from 41 bets only Polymarket US listed (+65%); 93% of those were cheaper there than Kalshi's price (by 4.4¢ on average). Mid prices correlate 0.994 with Kalshi's.
- **Closing-line value:** +2.64¢ against the mid (t 4.2), but −2.78¢ selling at the closing bid.
- **Stale quotes:** 31% of bet quotes hadn't moved; those lost 7.4%. Quotes that moved returned +21.9%. A static quote may not be fillable, so the result is uncertain until depth is logged.
- **Decision:** Polymarket US is the second paper track in 2027, scored separately from Kalshi, with the same entry-timing rule and its own market/model blend. Whether its quotes can be filled is unknown until depth is logged.

### Cross-venue pricing (part E, July–October, API fee)

**Best execution (H19).** 1,196 series listed on both venues; 6 hours early, minor leagues, edge ≥ 6¢.

| Rule | Bets | ROI |
|---|---|---|
| Kalshi only | 63 | +8.1% |
| Polymarket US only | 103 | +30.3% |
| Polymarket US only, quotes that moved | 76 | +36.7% |
| **Best execution (largest edge after fees)** | 109 | **+25.4% [+9.9, +41.7]** |
| Kalshi signal, cheaper venue | 127 | +19.6% |

- By month: July +19.7%, August +25.0%, September +37.0%, October +3.2% (6 bets). At the app fee: 92 bets, +23.6%.
- **Not adopted:** better than Kalshi alone but not better than Polymarket US alone, and fillability is unknown until depth is logged.

**Arbitrage scan (H20).** Kalshi 1-minute KXLOLGAME candles (2.37 million, 3,163 markets) against Polymarket US 1-minute quotes, both at most 6 hours old, 1,577 series.
- Pair cost under $1 at some point: 30.1% of series; under 98¢: 16.9%; under 95¢: 10.0%. With a 1-hour freshness filter: 24.5% and 8.2%. At the app fee: 23.1% under $1.
- 1,117 episodes: median length 2 minutes (90th percentile 17), median best gain 1.3¢ (90th percentile 11.8¢), median 13.6 hours before the start. 60 lasted 30 minutes or more.
- Most frequent in EM, KeSPA Cup, NLC, LPLOL, HM, LCK, LRN and WSCI.
- The large gaps come from one venue lagging news (for example HM, Onion Team vs NightBirds, 2026-08-11: Kalshi fell from 51¢ to 7¢ while Polymarket US stayed at 65/36).
- **Settlement rules:** both venues settle cancellations and forfeits before play at a fair price, and postponements beyond about 2 days. Polymarket US settles a draw at 50¢. Of 1,582 series settled on both, 1 Kalshi and 4 Polymarket US settled at a non-binary price, and 1 disagreed on the winner (ROL, The Bandits vs Myth, 2026-07-28: Kalshi settled Myth, OE and Polymarket US say Bandits). About 0.3% of series would not settle as a clean hedge.
- **Not actionable** without order-book depth: the upper bound is about $32 per contract pair over four months, and the quotes may not have been fillable.

### Cross-venue information (part F, July–October)

| Test | Result |
|---|---|
| H24 two-venue blend (988 series with fresh prices on both) | log loss 0.5610 vs model + Polymarket US 0.5607 and model + Kalshi 0.5613; best execution 29 bets +3.5% vs 28 bets +4.5% with own blends. **Fails.** |
| H25 divergence filter (H19's 111 bets) | 0 bets flagged at 60 minutes (and at 180, not registered). **Fails: never binds.** |
| H26 follow the leader (5¢ in 10 minutes, buy the lagging venue a minute later) | first trigger per series 265 bets −0.6% [−9.2, +8.4]; all triggers 1,682 bets −6.0% [−9.6, −2.3]. The lagging venue closes half the gap in a median 71 minutes. **Fails.** |

- **H19's 111 bets split by price freshness:** where both venues had a fresh 1-minute price, 82 bets +10.1%; where Kalshi had no usable quote, 29 bets +65.1% (8.3 of the 12.1 units). On Polymarket US quotes unchanged for 6 hours or more: 24 bets +4.7%.
- On series where both venues had fresh prices, the market alone was at least as accurate as any blend with the model.

### Entry timing (part G, H27, July–October, minor leagues)

| Venue | Fixed 6 h | First edge ≥ 6¢ from T − 24 h | From T − 12 h |
|---|---|---|---|
| Kalshi (866 series) | 63 bets +8.1% (+2.5 units) | **151 bets +26.1% [+14.8, +37.2] (+21.1 units)** | 126 bets +22.3% (+14.8) |
| Polymarket US, API fee (858) | 117 bets +35.9% (+18.5) | **260 bets +45.0% [+34.4, +55.3] (+53.4)** | 190 bets +32.8% (+28.9) |

- Entries are a median 18–20 h before the start. Every fixed-6 h bet is also taken, earlier. Entries in the last 3 h lose (14 bets, rare).
- By month (Kalshi / Polymarket US): July +18.5% / +51.8%, August +36.4% / +26.8%, September +22.8% / +84.1%, October (6 and 11 bets) +3.6% / +50.8%.
- **Fillable:** 122 of 151 Kalshi and 219 of 260 Polymarket US entry asks held within 2¢ for 10 minutes or more (+22.6% and +37.3% on those).
- **Placebos:** with predictions shuffled across series and the real blend weights, 400–550 bets per variant, all losing (−8% to −20%, three seeds). With the blend refitted on shuffled predictions, it ignores the model and bets almost nothing.
- **Doubts:** the market beats the model's log loss at every time from 24 h to 15 minutes (minor leagues by 0.04–0.08), and markets improve only a little as the start nears. Realized ROI is well above what the entry edge or the move to the close implies, as in parts D–F at 6 h. Either the model is right where it disagrees with the market, or there is a leak no check has found. The leak test (part H, below) kept about three quarters of it, and H30 found nothing in January–June. Treat the size as an upper bound until the 2027 results.
- **Capacity:** Kalshi contracts traded between entry and start: median 2,661 (about $1,500), p25 825, p10 290; median 0 in the first hour after entry.
- **H29** (Polymarket US when Kalshi has no usable price, April–June): 12 series, 1 bet. Not testable.

**Part H validation** (July–October, minor leagues; `scripts/research/entry_check.py`):

| Check | Kalshi | Polymarket US |
|---|---|---|
| Base, Polymarket US timestamps fixed | 151 bets +26.1% | 261 bets +46.1% |
| Live-code predictions (data a day earlier) | 132, +22.5% [+9.5, +34.3] | 220, +41.9% [+30.7, +52.5] |
| Schedule-only exclusion | 151, +26.0% | 253, +45.7% |
| Entry 2 min after the signal | 151, +25.4% | 259, +44.0% |
| Ask + 1¢ | 151, +23.8% | 261, +43.0% |
| Both | 151, +23.1% | 258, +41.3% |
| Live predictions + both | 130, +19.8% [+7.1, +32.3] | 217, +36.8% [+25.7, +47.7] |
| **Same, quote carry-forward fixed (current)** | **122, +18.8% [+6.2, +31.1]** | **200, +37.9% [+27.3, +48.4]** (after a market's first 6 h: 127, +27.7%) |
| **H30: Kalshi January–June, same rule** | **24, −3.4% [−33.6, +26.1]** (fails) | 1 |
| Same rule, major leagues (diagnostic) | 41, −4.4% | 63, +13.9% |

- CLV of the conservative version, vs closing mid / closing bid: Kalshi +3.1¢ / +0.8¢; Polymarket US +9.9¢ / +9.1¢.
- Breakdown (`entry_gap.py`): the excess over the closing price is about +10 points on both venues and not concentrated: present in every edge, price and timing bucket. Largest in Polymarket US long shots under 30¢ (63 bets, +148%); about zero or negative in WSCI, KeSPA Cup and LCK CL.
- Capacity (`entry_capacity.py`): Kalshi dollar volume from entry to start, median $1,941 (p10 $221). See the summary above for dollar results. Polymarket US history has no volume; the depth logs from January will tell.

**Current rule (H35, adopted 2026-12-22: from 48 h, half stake beyond 24 h; same conservative mechanics, flat stakes):**

| | Kalshi | Polymarket US |
|---|---|---|
| 48 h window | 135 bets, +21.0% [+9.0, +32.7], +15.45 units | 237, +38.1% [+27.7, +48.0], +43.88 |
| of which entered 24–48 h before | 62, +12.7% [−3.4, +27.7] | 110, +27.5% [+13.2, +42.3] |
| Exact Kalshi fee instead of the bound | +22.0% | |

These figures pay the YES price. The live rule books the cheaper route, which saved 0.55¢ per Kalshi bet in the backtest.

**Maker orders for edges of 3–6¢ (H41, Kalshi, fails):** 244 bids, 91 filled, +15.9% [+1.3, +32.2]; the mid sits 2.6¢ below our price an hour after a fill. Taker plus maker +18.73 units vs +15.45 taker only, difference [−2.32, +9.08]. Re-pricing every 10 minutes does worse.

### LPL announced lineups (upper bound)

- Using the actual lineups instead of the honest (roster-adjusted) guess in the LPL changes log loss by −0.006, −0.002 and +0.007 in 2024, 2025 and 2026. **No value.** LPL rosters are stable, so the guess is almost always right.
- The lineup gain is concentrated in minor leagues and events (KeSPA Cup, LAS, LPLOL, NEXO, EBL, LRS, AL, LJL, HC and LCP: 56% of the gain). No source publishes their lineups before matches.

### Other markets (all with honest lineups unless noted)

**Kalshi per-game winner, before the series.** About zero: −0.7% on 177 bets at the start, −0.4% on 272 bets 6 hours early (game 1 only).

**Kalshi per-game prices around the draft (H14, new 1-minute data, 3,778 games).**
- Prices move twice as much during the draft as in quiet periods (mean move 2.0¢ vs 1.1¢).
- When the draft ends, the market (log loss 0.6078) beats the post-draft model (0.6178).
- After the draft, prices still drift toward the model (t 7.9). A walk-forward blend improves log loss slightly (0.6015 → 0.6007).
- No betting rule is significant: the best is +7.3% [−0.2, +15.4] on 526 bets (95% range). The model's edge was mostly in the first half of 2026.
- The pre-draft model makes about the same bets. **Not adopted.**

**Series shape** (`series_shape.py`). Treating games as independent overstates how often a series goes the distance (2024–25 Bo3: 41.3% predicted vs 36.3% actual). A Beta-distributed per-day strength corrects it. With the adopted model (Bo3 kappa 7.5, Bo5 kappa 7.5), 2026 deciders are predicted at 35.2% vs 35.1% actual (Bo3) and 25.8% vs 24.4% (Bo5).

**Kalshi games total (over N.5 games), re-run with the adopted model.**
- **Mispricing:** the market overprices "over". At line 2.5 it priced 40.5% vs 38.1% actual; at line 4.5, 31.2% vs 23.6%.
- **Accuracy:** the model is more accurate (log loss 0.6393 vs 0.6477 at the start, 2,047 series).
- **Spreads:** they are wide (median 6¢).
- **Rolling taker:** +4.3% [−3.6, +12.3] (236 bets) at the start, +0.3% [−7.8, +8.2] at 6 hours. **Not reliable.**
- **First-edge entry from 48 h (H39, minor leagues, July–October): fails.** 68 bets, +16.2% [−1.1, +33.2], CLV −1.1¢. Line 2.5: under 43 bets +10.9%, over 5 bets +72%. Line 3.5: under 11 bets +81%, over 8 bets −47%. Line 4.5: 1 bet.

**Polymarket US Bo2 win / draw / loss (H40).** 22 series, all HLL (Greece), July 7 – August 5; 2 bets. The series-shape model predicts too many draws in true Bo2 leagues (34.9% vs 29.3% actual, 229 series).

**Other Kalshi types.** Spreads, exact scores, team kills, dragons, towers and first blood/dragon/baron were listed only October 10 – November 15, 2026 (Worlds). Price history exists; no player-stat markets do.

**Polymarket handicap, games total, per-game winner, first blood, total kills (full data, adopted model).**

| Market | Games | Market log loss | Model log loss | Rolling return [90% range] |
|---|---|---|---|---|
| Games total | 1,546 | 0.6365 | 0.6429 | +10.7% [−1.8, +22.3] (104) |
| Handicap | 1,395 | 0.6313 | 0.6548 | +28.4% [+7.9, +49.2] (78) |
| Per-game winner (game 1 mostly) | 1,620 | 0.6058 | 0.6115 | +35.0% [+18.4, +50.7] (80) |
| First blood | 492 | 0.6998 | 0.6948 | +21.1% [−2.2, +44.6] (68) |
| Total kills | 614 | 0.6815 | 0.6783 | +24.2% [+2.2, +45.9] (72) |

- **Not credible as is.** On totals, handicaps and per-game winners the market is the better forecaster, yet high-threshold bets show big returns. That's the signature of prices that couldn't be traded. The history is a mid or last-trade series, mostly in 3-hour buckets, with an assumed 1¢ cost, and these books are thin.
- **Price age** (edge ≥ 10¢): with prices no more than 1 hour old, per-game winners fall to +8.6% (85 bets). Handicaps (+25%) and kills (+53%, 19 bets) stay high, but the fresh samples are small.
- **Earlier inflation:** before the bucket-start fix, game-2+ per-game winners showed +81%, which was a leak.
- **Nothing adopted.** These need real order-book snapshots first.

**Limit orders** (`execution.py`). Kalshi makers pay no fee on LoL series (verified), but filled orders still earn less than taker bets: they mostly fill when the market moves against you. **Not worth using.**

## 6. Prop models

- **Total kills** (`props.py kills`): LightGBM (Poisson) plus a negative-binomial spread (r = 20.9). Over/under log loss on 2026 is 0.669 vs 0.692 for the league average. Against Polymarket kill lines it is slightly more accurate than the market (0.678 vs 0.682); see section 5 for why the betting figure isn't trusted.
- **First blood** (`props.py fb`): close to a coin flip (log loss 0.688). Against Polymarket it is about as accurate as the market (0.695 vs 0.700).

## 7. Live tooling (`live.py`)

- **Matches not yet played** are added as games without a result, so the same feature code applies with no leakage.
- **Model:** the adopted `trpr`, with roster moves and patch features computed live. Calibration comes from `trprroster` and is side-neutral.
- **Strategy:** `docs/strategy_2027.md`: Kalshi and Polymarket US as separate tracks, minor leagues only, minimum edge 6¢, eighth Kelly (cap 2.5%), half of that for entries 24–48 h before the start.
- **Price paid:** on Kalshi the cheaper of YES on the team and NO on the opponent; the 6¢ edge and the stake use the YES cost.
- **`picks`:** open Kalshi, Polymarket and Polymarket US match markets starting 0.5–48 hours from now. Team mapping is pair-based and must be confirmed by the Leaguepedia schedule. On 5,493 Kalshi markets of 2026: 96.5% right, 0.25% wrong (all harmless re-registrations), 3.3% skipped (6.9% before the four names added on 2026-12-22). Picks are written to `data/paper/`.
- **Freshness guard:** a match is skipped if Leaguepedia shows either team played after the last OE game. Each day of missing results costs about +0.0076 log loss, twice what roster-adjusted lineups gained.
- **Season-opener guard:** a league's first 4 weeks are logged but not picked, which rules out all of January. The rolling backtest never bet before April, and on 2026 openers the model lost to the market (0.654 vs 0.639).
- **End-to-end test:** `live picks --simulate <time>` replays archived Kalshi prices through the live code. It skips the fetching code and most guards, which hid the bugs fixed in part K. **`scripts/dry_run_live.py`** replays the venues' raw responses through the full live path, with the schedule and all guards; it passes on 2026-08-05 and 2026-07-21, with probabilities a median 0.008 from the archived live predictions.
- **Playoffs flag:** `picks` now sets it from the market's league text, or from the Leaguepedia schedule (same team pair within 12 hours). This rule agrees with OE's own flag on 92.6% of 4,041 series; most misses are OE inconsistencies. A replay of 2026-08-14 ran clean.
- **Daily routine** (`python -m lolbot.daily`, scheduled at 07:30 and 19:30): OE download, Leaguepedia scoreboards for the last 10 days, the stand-in rows, processed tables, ratings, features, patch features, roster moves, schedule, next season's rosters (weekly), team identity, Polymarket US history and settlement. Each step runs separately and is logged in `logs\daily\`. Failures and stale data go to `logs\ERRORS.txt` with the fix for each known problem; the file is deleted after a clean run. Tested end to end.
- **Freshness checks:** a warning if OE is more than 72 hours behind Leaguepedia; an error if the model's data is more than 36 hours behind, or (from December 23) if the newest price snapshot is more than 1 hour old. Gaps in the 10-minute tasks over the last 24 hours are a warning (`python -m lolbot.runs` lists them).
- **Leaguepedia stand-in** (`lp_bridge.py`): converts recent Leaguepedia games into OE-format rows (team and player names mapped, earned gold per minute calibrated) until OE publishes them. Kills, deaths, assists, CS, vision and damage per minute match OE exactly. 14 inputs are missing (gold, XP and CS differences at 10/15/20 minutes, first objectives, control wards); they keep their value from the last OE game.
  - **Validation (H22, August–September, 1,016 series, OE 3 days behind):** log loss fresh 0.5788, stale 0.5948, stand-in 0.5868. It recovers 50% of the staleness cost (56% major, 47% minor). **With the fixed tournament table (part F rerun): 0.5858, 56% recovered (54% major, 57% minor).** A model without the 14 inputs recovered 46% (74% major, 34% minor) and one trained with them blanked 38%; all within one standard error, so the current handling stays.
- **League label (part F):** the match's league comes from its Leaguepedia tournament, else the team's home league (its last non-event league). Before, it was the team's last OE league, which is often an event (DCGI, Worlds, EM).
- **Best-of guards:** `picks` skips regular-season Bo5 series (H23) and, since part K, every Bo2 series (mainly the Greek HLL) and three-way markets. Best-of now comes from the market title, then the Leaguepedia schedule, then defaults to 3.
- **Picks:** Kalshi, Polymarket and Polymarket US (real bid and ask, plus fee; wide quotes skipped). Settlement reads each venue's settlement endpoint; voided matches settle at the venue's value.
- **Entry timing:** task `lolbot-paper-picks` runs `picks --min-lead 0.5 --max-lead 48` every 10 minutes from 2027-01-02; the first time a series shows the edge it is picked, once per venue. **Busy-team guard**: no pick if either team plays another match first. `considered.jsonl` keeps one full record per match (first run 5.5–6.5 h out) plus each pick once, with its hours before the start (`lead_h`). A simulated run takes about 16 seconds.
- **Daily update changes (part G):** it no longer makes picks; in January a missing new-year OE file is a warning, not an error; the freshness check compares only with competitions OE covers; next season's Leaguepedia tournaments and rosters refresh weekly.
- **2027 team identity** (`identity.py`): 49 of the 53 January main-event teams match an OE team by name. Several are "same name, rebuilt roster" teams, whose team-form features still carry the 2026 team's stats.
- **No LoL match markets are open right now** (offseason; checked 2026-12-22), so `picks` has run only on replayed market data.

## 8. Known weaknesses (please review these)

1. **Testing many ideas on one window.** 2026 is the only period with market prices, and it has now been looked at about 513 times (about 155 after part C, 20 in part D, 30 in part E, 40 in part F, 35 in part G, 50 in part H and its follow-up, 15 in part I, 14 in part J, 95 in part L: 60 for the outside review and 35 of our own, 15 in part M). Feature choices were gated on 2024–25, but the strategy rule (thresholds, minor-league scope) was chosen on 2026. July–October results like the current rule's +21.0% are weak evidence after that many looks, and the same rule found nothing in January–June. The real out-of-sample test is the 2027 season.
2. **One good period.** With entry timing, Kalshi made +18.8% in July–October (24 h window) but −3.4% on 24 bets in January–June (H30). Few bets are expected before April 2027, so bets alone can't confirm or reject the edge before the autumn; the evaluation plan reads all series instead.
3. **Little exit edge.** The current rule's closing-line value on Kalshi is +3.0¢ against the mid but only +0.8¢ against the price you could sell at. The profit relies on the model knowing something the closing price doesn't (t 3.6), and on holding to settlement.
4. **Regular-season Bo5.** The model is much worse than the market here (0.607 vs 0.566). A stage-specific calibration failed; these series are now excluded from picks.
5. **Lineup information.** Most of the backtest edge came from knowing lineups. Roster moves recover only about a third of it.
6. **Polymarket.** International Polymarket costs are assumed (1¢, no fee), and its price history is not an order book (3-hour buckets for props). Polymarket US now has real bid/ask and fees, but only four months (July–October at 6 hours), and about half of the profit comes from a market's first 6 hours, at quotes of unknown size (later entries: +27.7% on 127 bets).
7. **Capacity.** The edge sits in thin, minor-league markets: the median Kalshi bet market trades about $1,500 between entry and start, and early entries hit resting quotes of unknown size. The logger has kept full order books since 2026-12-22, but no LoL match market has been open yet. Kelly growth figures are optimistic.
8. **Data freshness.** OE now downloads automatically, but it lags results by days, and predictions degrade about 0.008 log loss per day of missing data. The Leaguepedia stand-in recovers about half of that (56% overall, 57% minor after the tournament-name fix). Competition names are now covered by a fixed table plus a daily-learned one (part F); new 2027 league names are covered once OE publishes their first games.
9. **Unvalidated parts.** Team mapping skips 3.3% of 2026's markets. The `picks` path passes a full dry run on archived responses but hasn't run against a real open LoL market. Since 2026-12-22 the scheduled tasks may wake the laptop and run on battery, but Windows blocks wake timers on battery, so an unplugged sleeping laptop still leaves gaps in prices and picks. Plugged in, it doesn't go to sleep by itself. Waking from real sleep hasn't been confirmed yet.
10. **Season start.** January openers are untested in the backtest. Rebuilt rosters with old team names carry stale team-form features; decaying team form by roster overlap (H15) didn't help, so the January guard stays.
11. **The size of the edge.** Backtest returns (especially with entry timing) are far above what the entry edge and the closing prices imply, while the market is more accurate than the model overall. Placebos rule out the method and the price data as the source. Part H: live-code predictions, latency and slippage keep about three quarters of it, major leagues show no excess, and no no-model rule reproduces it, so a pipeline leak is less likely. But H30 found no edge in January–June, about half the Polymarket US profit comes from opening books of unknown size, and the excess is far above the closing-line value. Real-money sizing should assume much less than the backtest.

## 9. Future plans, in priority order

1. **Price logger: running since 2026-12-22** with `--include-props` and order-book depth on all three venues. Its first weeks decide whether the Polymarket US result is fillable, whether any Polymarket prop result is real, and how much Kalshi can absorb.
2. **2027 strategy written** (`docs/strategy_2027.md`, frozen from 2027-01-15). Final text ready (part K). Everything is logged from the first games; picks can start only once a league is 4 weeks in, so not before February. Paper picks run every 10 minutes from January 2 with the entry-timing rule (approved by the user 2026-12-22). Leaguepedia `season` and `identity` were re-run on 2026-12-22 and refresh automatically.
3. **Lineups: closed for now.** No usable keyless source: the LPL site's data has no lineup field (lineups are posted as Weibo images), Rotowire's terms forbid automated access, lolesports needs a key, and Leaguepedia has lineups only after games. The LPL test showed no value anyway. Revisit only if a minor-league source appears.
3a. **Leaguepedia stand-in: done (50% recovered); tournament names fixed (part F).** LEC and CBLOL names all map (2026-12-22). Re-run `lp_bridge names` once the LCK Cup, LPL and LCS schedules are posted.
4. **Regular-season Bo5:** excluded from picks. A future fix would need information the market has (lineups, international-event form), not a recalibration.
4a. **Cross-venue:** best execution, arbitrage, the two-venue blend, the divergence filter and follow the leader are all closed. One question stays open for the depth logs: were the Polymarket US quotes on series Kalshi wasn't pricing fillable?
4b. **Order of work (user, part M, 2026-12-23):** H42 amendment and January readiness are done except the wake test and the late schedules; M1 (repricing between games) is done, no edge. The model search ran the same day; its model passed the gates and is adopted. M2 (futures) and M3 (fan and region bias) are done and closed. M4 is replaced by the major-league shadow book (`docs/strategy_2027.md`, 5d). **M5 (market making) is dropped** until depth logs show it could pay. After the freeze: the kills and prop models against Kalshi's Worlds 2026 markets.
5. **Possible later work:**
   - a league-strength offset built into the hybrid rating: now part of the 2027 model;
   - adding the minor-league games OE lacks to the ratings: low priority, only 1.5% are missing in 2024–25;
   - updating `CLAUDE.md` to describe the pipeline, which needs the user's OK.
6. **Real money (the user's plan for the 2027 season).** Needs the user's explicit change to the ground rules (no orders, no trading accounts) and API keys the user creates and stores outside the repo. Proposed order layer: maximum stake per bet, daily loss limit, total exposure cap, a kill-switch file, dry-run by default, and every "scale up" condition of the evaluation plan (`docs/strategy_2027.md`, 5a), which at 2026 volumes is not before about October 2027. No order-layer work now (user, part K).
6a. **Laptop from now on:** keep it plugged in and signed in. The tasks are set to wake it (your OK, 2026-12-22); on battery Windows blocks wake timers.
7. **Leak test for entry timing: done (part H).** Survives at about three quarters of the backtest size in July–October, but H30 (January–June) failed: the edge is not shown to hold all year. Paper stakes are halved; the evaluation plan (`docs/strategy_2027.md`, 5a) decides what comes next.

## 10. Current state

- **Code:** committed and pushed. New for the model search: `scripts/search/`. New in part M: `h42.py`, `season_report.py`, `season_monitor.py`, `first_market.py`, `scripts/wake_check.ps1`, `scripts/replay_report.py`, and in `scripts/research/` `h42_power.py`, `season_change.py`, `horse_race_2025.py`, `listing_lead.py`, `between_games.py`. New in part K: `runs.py`, `scripts/dry_run_live.py`, and the live, logger and downloader fixes. New in part J: `scripts/research/partj_common.py`, `totals_timing.py`, `bo2_threeway.py`, `maker_test.py`, `coverage.py`, `alias_check.py`, `eval_power.py`, `fetch_partj.py`, and the exact-fee option in `backtest.kalshi_fee`. New in part H: `scripts/research/entry_check.py`, `entry_gap.py`, `entry_capacity.py`, `openers.py`, `mapping_check.py`; the Polymarket US timestamp fix in `polyus.py`; the schedule confirmation in `live.py`. New in part G: `scripts/research/entry_timing.py` (and its diagnostics, placebos and `live_replay_preds.py`), `single_venue.py`, `accuracy_by_time.py`, entry timing and the busy-team guard in `live.py`, `scripts/run_paper_picks.ps1`, and the `daily.py` changes. New in part F: `scripts/research/cross_venue.py`, `follow_leader.py`, `KNOWN_LEAGUES` and `lp_bridge names`, the event-league label in `live.py`, and `docs/strategy_2027.md`. New in part E: `API_TAKER_THETA` in `polyus.py`, `--polyus-theta` in `backtest.py`, the KXLOLGAME 1-minute backfill in `market_history.py`, the regular-season Bo5 guard in `live.py`, stand-in variants in `lp_bridge.py`, and study scripts in `scripts/research/`. New in the third update: `polyus.py`, `gdrive.py`, `lp_bridge.py`, `daily.py`, and Polymarket US in `matching.py`, `backtest.py`, `live.py` and `price_logger.py`. Setup steps are in `docs/automation_setup.md`; `docs/research_log.md` records every experiment.
- **Scheduled tasks:** `lolbot-daily-update` (07:30 and 19:30, from 2026-12-22), `lolbot-price-logger` (every 10 minutes since 2026-12-22), `lolbot-update-watch` (every 10 minutes since 2026-12-23) and `lolbot-paper-picks` (every 10 minutes from 2027-01-02). All need Windows signed in.
- **Sign-ins:** Google Drive (tested: download through a copy, copy deleted, nothing left in Drive) and Leaguepedia, both set up by the user.
- **Downloads:** all complete, including Polymarket US history, the 2026 Leaguepedia scoreboards and Kalshi 1-minute KXLOLGAME and minor-league KXLOLTOTALMAPS (July–October) candles.
- **Running:** only the scheduled tasks. The model search finished on 2026-12-23 at 15:34. The scheduled update of 2026-12-22 19:30 was killed by a shutdown; the new watcher ran it again on 2026-12-23 05:34 UTC, all steps passed. The scheduled 07:30 update on 2026-12-23 also succeeded.
- **Next:** the late schedules and the wake test before the January 15 freeze.
