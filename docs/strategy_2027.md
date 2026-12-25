# lolbot: 2027 paper strategy (written before the season)

**Written:** 2026-12-22, after part F; final text for the freeze 2026-12-22 (part K). **Frozen from:**
2027-01-15. After that date nothing below changes without the user's OK, and every change is dated in this file and in
`docs/research_log.md`. The frozen version keeps running as the reference track even if a
variant is added.

**Paper only.** No orders, no accounts, no real money. The user plans to trade the 2027 season
with real money on Kalshi and Polymarket US (both available to the user; Polymarket US is the
CFTC-regulated venue). That needs the user's explicit change to the ground rules, an order
layer with hard loss and stake limits, and the evidence in section 5. None of it exists yet.

## 1. What is bet

| | Kalshi (primary) | Polymarket US (second track) |
|---|---|---|
| Market | `KXLOLGAME` series winner | LoL series winner (`esports_match_winner` / `moneyline`) |
| Price paid | the cheaper of two routes to the same outcome, each with the Kalshi taker fee ceil(0.07·p·(1−p)): YES on the team at its ask, or NO on the opponent's market at 1 − that market's YES bid | ask + taker fee 0.11·p·(1−p) (app rate, conservative; the API rate 0.0695 is recorded too) |
| Probability | blend of market mid and model, on logits: 0.641·mid + 0.403·model | 0.675·mid + 0.360·model |
| Scope | minor leagues only (not in `evaluate.MAJOR_LEAGUES`) | same |
| Minimum edge | 6¢ after the fee, **measured on the YES cost**; the cheaper route only lowers the booked price, it never creates a pick | 6¢ after the fee |
| Price limits | all-in cost between 2¢ and 98¢, bid–ask spread of 15¢ or less | same |
| Settlement | $1 / $0; a voided match at the venue's settlement value | same |
| Sides | the YES side of each team's market | both sides (YES ask or NO ask) |

- **What the backtest says** (July–October 2026, model B, all corrections of part L; 2026 has been looked at about 513 times): Kalshi **146 bets,
  +22.1%** [+11.8, +32.2]; Polymarket US at the 0.11 fee **198 bets, +41.5%** [+30.6, +52.6]. The previous model through the same code: 145 bets, +21.7%, and 207 bets, +39.1%. **The expectation for 2027 stays about 0%** on Kalshi, and for Polymarket US as in
  section 5: these returns come from one good period, sizes were unknown, and January–June 2026 showed no edge.
- **Model (since 2026-12-23):** `bavg`, "B average": the equal average on the logit scale of a LightGBM and a logistic regression, each with its own
  player and team ratings (margin of victory, league strengths, a fading newcomer factor); code and settings in `lolbot.bmodel`. Trained live on all
  games before the run. Calibration: one slope per best-of from the walk-forward predictions of 2024–25 (Bo1 1.079, Bo3 0.864, Bo5 0.646). Adopted because it
  passed the four gates of part N, not because of betting results. No refits of settings, slopes or weights during the season.
- **Reference model:** the previous model `trpr` runs beside it all season on the same markets, guards, edge and timing, with its own unchanged weights
  (Kalshi 0.710 / 0.363, Polymarket US 0.736 / 0.328), picks and settlement (`data/paper/reference_*.jsonl`). It is never part of the primary results. The weekly summary
  compares the two on the same matches: log loss of the model and of the blend with 90% intervals, all picks, and the picks only one of them made.
- **Blend weights:** the values in `data/paper/strategy.json` (refitted for `bavg` on 2026-12-23 with the same
  method as before: all of 2026, price and prediction 6 h before the start; `scripts/search/weights.py`). Not refitted monthly; frozen for the season.
- **Timing (H27, part G; checked in part H):** markets are checked every 10 minutes from 48 h
  to 30 minutes before the start (`--min-lead 0.5 --max-lead 48`; H35, adopted by the user
  2026-12-22); a series is picked the
  first time the edge is 6¢ or more, then never again on that venue. Backtest Jul–Oct 2026,
  minor leagues, **conservative version** (live-code predictions from data a day old, entry
  2 minutes after the signal, ask + 1¢, quote carry-forward fixed): Kalshi **+18.8%
  [+6.2, +31.8] on 121 bets** (fixed 6 h, same mechanics: −2.7% on 47); Polymarket US +37.9%
  on 200, of which about half comes from mispriced opening books in a market's first 6 h
  (entries after that: **+27.7% on 127**). The research log has every check and the doubts.
- **Early entries (H35):** the 48 h window returned +21.0% [+9.0, +32.7] on 135 Kalshi bets and
  +38.1% on 237 Polymarket US bets in the same conservative test. The 24–48 h entries were weaker
  (Kalshi +12.7% [−3.4, +27.7]; Polymarket US +27.5%), so they get **half the normal stake**. The
  limit is the cap of the price history (48 h), not a tuned value.
- **Stake (for reporting only):** eighth Kelly, capped at 2.5% of a notional 100-unit
  bankroll (halved from quarter Kelly / 5% on 2026-12-22 because H30 failed; section 6). ROI
  is reported per bet at 1 unit as well.
- The two venues are separate tracks. A series can be picked on both; each is scored on its
  own. A "best of both" view is computed afterwards for research, not as a rule.

##    Stand-in rows from Leaguepedia fill what OE doesn't have yet: for each league from 2 days before OE's newest game of that league, at most 14 days back (2026-12-24; before, one date for all leagues,
   so a half-filled new OE file hid the other leagues' games).
2. Guards (a match is logged but not picked when any applies)

1. **Freshness, per team** (part L): either team has a finished match on the Leaguepedia schedule (last 10
   days) that is missing, or only partly present, in the model's data (OE plus Leaguepedia stand-in rows).
   Newer games of other teams don't matter. Forfeited and annulled matches are ignored.
2. **Season opener:** the match's league started its 2027 season less than 4 weeks ago.
   **No picks are possible in January:** in 2024–2026 no minor-league match in January was past this
   guard; the first ones were on February 12, 8 and 6. The season is the year of the match, so a January match seen in December counts as an opener. January rows are logged for section 5a's
   all-series measures.
3. **Regular-season Bo5** (H23): Bo5 outside playoffs is never picked.
4. **Team mapping:** a market whose teams don't map to one unambiguous OE team pair is
   skipped. Since part H the pair must also be **confirmed by the Leaguepedia schedule**: the
   same two teams within 6 h of the market's start, in a competition whose league is one of
   the teams' home leagues or an international/cup event. A market name with an academy
   marker (Youth, Academy, Challengers, …) maps only to a team whose own OE names have one,
   academy aliases never join a main team, and verified renames are listed in
   `live.MANUAL_NAMES` (LUA Gaming → LUA EClub; LOS → LØS; Vivo Keyd Stars → Keyd Stars; Los
   Heretics → Team Heretics Academy; DRX → Kiwoom DRX).
   A team OE lists by bare name before it has an ID is **joined to that ID** (one history) only if the two share at least 3
   players, or at least one and every new starter is listed as joining on Leaguepedia. Each join is logged; the others stay separate.
5. **League:** the match's league is the Leaguepedia tournament's league (part F fix), else
   the team's home league. Competitions OE doesn't cover get no stand-in rows, so their
   teams trip the freshness guard for 4 days after such a match.
6. **Busy team (H27):** either team has another match on the Leaguepedia schedule before
   this one, or is still playing one (no result yet, scheduled up to 72 h ago; 12 h until 2026-12-24, which missed results
   entered late). The prediction would be out of date by the start.
7. **Bo2** (part K): never picked. The model prices too many draws in true Bo2 leagues (34.9% vs 29.3%
   actual) and there are too few listed Bo2 series to fix and test it. Greek HLL regular splits were Bo2 in
   2026 (and six Rift Legends matches). Three-way (win/draw/win) Polymarket US markets are skipped as well.
8. **Input alarm** (since 2026-12-24): every input of the prediction is compared with the backtest (first games of 2022–2026). The match is skipped, and
   written to `logs/ERRORS.txt`, when an input that is missing in under 1% of the backtest is missing, when team form is missing although both teams have
   played, when a value lies outside anything in the backtest (career game counts: 30% beyond it), when the days since a team's last game don't fit the
   data, or when there is no probability. Tested on 2026's inputs (no results, no prices): 0.8% of matches. Applies to each model on its own.
9. **Schedule too old** (2026-12-24): guards 1, 4, 5 and 6 rest on the Leaguepedia schedule. The time of its last successful refresh is stored. If that is missing or
   more than 3 hours old, matches are logged and **nothing is picked**. An answer that is empty, incomplete or has other columns doesn't count as a refresh.
10. **A guard that can't run means no pick** (2026-12-24): a missing or unreadable file, or a crash in any guard, blocks every match of that run. The reason goes to
    `logs/ERRORS.txt` (the same one at most every 3 hours). So does a venue that can't be read or whose answer has changed its format; that venue has no picks in that run.
11. **Moved, cancelled and unclear matches** (2026-12-24): only a match still to be played confirms a market (not one that is finished, forfeited or annulled). The earlier of the market's and the
    schedule's start counts for the last 30 minutes, so a match moved forward is never picked while it is being played. No pick when neither the market nor the schedule says the best-of.
12. **Old prices** (2026-12-24): a run that takes more than 6 minutes (the laptop slept, or a source was slow) logs nothing.

## 3. What is not in the strategy (tested and not adopted)

- Best execution across venues (H19), the two-venue blend (H24), the divergence filter
  (H25), follow the leader (H26), cross-venue arbitrage (H20).
- Per-map markets, props, games totals and handicaps, Polymarket (international) bets,
  limit orders, exits before settlement, lineup-based models.
- International Polymarket prices are still logged and picked for research, but they are
  not part of the evaluation (assumed costs, not available to the user).

## 4. Running it

- `python -m lolbot.live picks --min-lead 0.5 --max-lead 48` evaluates open markets starting
  0.5–48 h from now and writes `data/paper/considered.jsonl` and `picks.jsonl`;
  `python -m lolbot.live settle` scores them.
- **Run schedule:** Task Scheduler task `lolbot-paper-picks`, every 10 minutes from
  2027-01-02, evaluates matches starting 0.5–48 h from now (half stake beyond 24 h; `lead_h` is logged). Only the first pick per venue and
  series is logged. The Leaguepedia schedule and settlement refresh hourly. The twice-daily
  update no longer makes picks. Registered 2026-12-22 with the user's OK.
- The price logger (since 2026-12-23) records prices every 10 minutes. On Kalshi and Polymarket US it keeps the
  **full order book of every LoL match market from the first run that sees it**, major and minor leagues, and the times
  each market was first seen and first had both sides quoted. Depth decides later whether picks could have been filled.
- **Logged on every pick** (part L; measurement only, no effect on picks): `kalshi_live` (Kalshi quotes this match now:
  either contract, both sides, spread 15¢ or less; empty when Kalshi couldn't be read), `kalshi_mid`, `market_age_h`,
  `first_seen`, `first_two_sided`, and `usd_0c` / `usd_1c` / `usd_2c` (dollars on offer at the signal price and up to 1¢ and
  2¢ above it, before fees). The two groups, `kalshi_live` true and false, are **reported separately all season**.
- **Fill check** (user, 2026-12-24): the order book of every pick, shadow and reference pick is read again **120 seconds** after the pick, on the same route: best offer, cost with the fee, dollars at
  that offer and within 1¢ and 2¢, and dollars left within 1¢ of the signal price (`picks_fills.jsonl` and so on). A book that can't be read is tried again for up to 20 minutes and marked late.
  **The later price is the main result all season** (ROI, CLV, the reviews of 5a and H42); the signal price is reported beside it. The backtest bought 2 minutes after the signal at 1¢ worse.
  A pick without an offer at that moment, or whose book was never read, counts only at the signal price, and how many there are is reported.
- **Inputs are logged** for every pick, shadow pick and 6-hour row (`data/paper/inputs.jsonl`), with the trained model behind them (`data/paper/models/`);
  `python -m lolbot.input_check reproduce` recomputes the logged probabilities.
- **New market types** (since 2026-12-24, `lolbot.market_types`): each daily update lists every LoL market type on Kalshi and Polymarket US and reports new ones. Their prices
  and order books are logged (tournament-long markets once an hour). No model and no picks for them.
- The twice-daily update runs at 07:30 and 19:30 local time.
- `lolbot-update-watch` (every 10 minutes) runs a failed, killed or missed daily update again, and a short update when
  Leaguepedia shows a finished match the data lacks.

## 5. How it is judged

- **Expectation going in:** Kalshi about 0% per bet, possibly slightly negative (H30 failed:
  January–June showed no edge; July–October's conservative +18.8% may be specific to that
  period). 2026 market results have been looked at about 513 times. Few bets are expected in
  January–March (Kalshi listed few minor-league matches early in 2026, the opener guard skips
  each league's first 4 weeks), so bets alone can't be judged before the autumn; section 5a uses all
  series for the earlier reads. **Polymarket US: about
  +9% per bet and not distinguishable from zero when Kalshi is quoting the match; unknown for early listings (Kalshi not
  quoting yet) until their depth is known.** In 2026 the early listings made almost all of the profit (section 5c).
- **Reported monthly** (in the status report): bets, ROI with a 90% bootstrap CI, units,
  closing-line value against the closing mid and against the closing bid, by venue and by
  league; picks skipped by each guard; and the look count.
- **Review dates:** end of February (logging check), then April 30, June 30, August 31 and October 31 with the
  rules in section 5a. A review can propose changes;
  they are told to the user before they apply, and the frozen track keeps running.
- **Before real money is even discussed** (not before the end-of-February review, H30 failed): every "scale up" condition in section 5a.
  At 2026 volumes 150 Kalshi bets are not reached before about October.

## 5a. Evaluation plan for a season with few bets (fixed 2026-12-22, before the season)

Few bets are expected before April, so the early reads use **every minor-league series**, not only bets.
All measures are per venue, minor leagues, from `considered.jsonl` (one row per match about 6 h before
the start, bet or not), `picks.jsonl` and the price logger. Openers and guarded matches are included in
the all-series measures and reported separately.

**Measures, reported every month (month and season to date):**

| # | Measure | Definition |
|---|---|---|
| M1 | CLV per pick | at the price about 2 minutes after the pick (section 4): closing mid − cost, and closing bid − cost (cents). Close = last usable quote before the start, at most 60 min old |
| M2 | Log loss | market mid vs model vs frozen blend on the same series, paired differences with 90% CI |
| M3 | Calibration | slope of outcome on logit(p), no intercept, for the model and the blend; 1 = right |
| M4 | Horse race | logistic regression of the outcome on logit(mid) and logit(model), no intercept; the model's weight with 90% CI (2026: 0.40 ± 0.12 for `bavg`; 0.363 for the previous model, on which the table below is based) |
| M5 | ROI | flat 1 unit per pick, 90% bootstrap CI |

**How long each needs** (one-sided 5% test, 80% power, 2026 spreads and 2026 Kalshi volumes; weeks
counted from January 1):

| Question | Needs | Kalshi reaches it |
|---|---|---|
| M3 slope known to ±0.25 (SE 0.15) | 237 series | week 14 (early April) |
| M4 model weight above 0, if it is still 0.36 | 534 series | week 21 (late May) |
| M3 slope known to ±0.16 (SE 0.10) | 533 series | week 21 |
| M2 blend beats the market by 0.008 | 912 series | week 31 (early August) |
| M4 model weight above 0, if it has fallen to 0.2 | 1,759 series | not in one season |
| M2 model vs market, 0.01 apart | 5,200 series | never; reported, no rule uses it |
| M5 ROI, if truly +20% | 106 bets | week 36 (early September) |
| M1 CLV vs mid, if truly +3c | 158 bets | week 43 (late October) |
| M1 CLV vs mid +2c / M5 ROI +10% | 355 / 423 bets | not in 2027 |

- Cumulative 2026 series: 55 by end of February, 162 March, 418 April, 568 May, 633 June, 1,440
  September. Bets: about 30 by the end of June, then about 8 a week.
- Polymarket US listed only from mid-April 2026 and has almost no priced minor series before July, so
  its early-2027 volume is unknown. If CLV stays near 2026's +10.7c, 21 bets are enough; +3c needs 263.
- A single month never settles anything before April (20–110 series; slope SE 0.2–0.5). Read season to date.

**Decision rules.** Applied at the reviews: April 30, June 30, August 31, October 31. (End of February
is a check that the logging works, not a verdict.) Per venue, season to date:

- **Stop** (no more picks on that venue; logging goes on) if any of these holds:
  1. M4: the model's weight is 0 or below with at least 500 series;
  2. M2: the blend is worse than the market with the whole 90% CI on that side, at least 300 series;
  3. M1: CLV vs closing mid has its 90% CI entirely below 0, at least 100 bets;
  4. M5: the ROI 90% CI is entirely below 0, at least 50 bets;
  5. a leak, wrong settlement or mapping error is found that touches more than 5% of picks (until fixed).
- **Scale up** (paper stake back to quarter Kelly, cap 5%, and real money may be put to the user) only if
  all hold: at least 150 bets; M1 vs mid at least +1c with the CI above 0; M5 CI above 0; M4 weight CI above
  0; M3 blend slope between 0.8 and 1.2; and depth logs show at least 80% of picks fillable at the logged price
  for the intended stake.
- **Keep going** at the current stake otherwise. This is the expected outcome in April and June.

**How often the rules err** (normal approximation, one look):
- if the model's weight is still 0.36, stop rule 1 fires by mistake in 1% of cases at 500 series; if it is 0.2,
  in 9%; if the model is worthless, it fires half the time at each review.
- With zero true edge, the CLV and ROI bars for scaling up are each passed 5% of the time. With a true
  +3c CLV the CLV bar passes 79% of the time at 150 bets; with a true +10% ROI the ROI bar passes only 43%.
- Four reviews raise all of these somewhat. The thresholds are not changed during the season.

- **Withdrawn (user, 2026-12-23):** the late-May scale-up checkpoint. The review dates above and the "scale up"
  conditions stand as the only route to larger stakes.

## 5b. Execution notes

- **Cheapest route (rule since part K, by the user):** `cost` is the cheaper route, `yes_cost` the YES
  price the signal used, `route` / `route_market` say which was booked. It saved 0.55¢ per bet in the
  backtest (H36). The backtest figures in section 1 use the YES cost. Stakes are sized on the YES cost.
- Kalshi's fee for an account opened on Kalshi itself is not rounded to the cent (fee-rounding doc:
  $0.000001 on the fee, $0.0001 on the balance), about 0.4¢ per contract less than the bound used
  here. The picks keep the conservative bound, since a lower fee would make more signals fire.
- Resting bids for edges of 3–6¢ (H41) and entry timing on games totals (H39) failed their tests and
  are not used.

- **Polymarket US fee for 2027** (docs.polymarket.us/fees, read 2026-12-23): 0.11 × p × (1 − p) for orders placed in the app or
  website below $10,000 of taker volume in 30 days (0.0695 in an account's first 7 days). 0.0695 is only for orders sent
  through the API, or above $250,000. The 70% API rebate ends 2026-12-31. The picks' 0.11 is right for trading by hand.
- **Faster polling of new listings (B5) isn't worth it:** see the research log, part L.

## 5c. Early listings: pre-registered test H42 (written 2026-12-23)

*Since part N the primary picks, and so this sample, come from model `bavg`. The rules are unchanged. The user accepted the 94% final interval on 2026-12-23.*

**Why.** In the 2026 backtest the Polymarket US profit came from matches Kalshi wasn't quoting yet: 128 bets, +61%, 37.6 of
43.9 units; with Kalshi quoting, 109 bets, +11.8% [−2.9, +25.8]. (An outside review, reading one Kalshi contract
instead of either, has 142 at +57.2% and 95 at +9.3%.) The history has no order sizes, so nobody knows whether those early
prices could be bought. Nothing is tuned on this split, and the primary rule doesn't change.

**Amended 2026-12-24 (user: the later price is the main result), before any 2027 data exists:** the offers, the price and `usd_1c` below are those of the second look, about 2 minutes
after the pick. Picks without an offer then are not in the sample; how many there are is reported.

**Hypothesis.** Early Polymarket US picks of the primary rule (`kalshi_live` false at the pick, minor leagues) (a) beat the
closing price and (b) had enough money on offer to matter.

**Amended 2026-12-23 (part M), before any 2027 data exists:** the first version judged price and size separately, so it could pass with
almost no money behind the best prices. The price test is now weighted by dollars, and one interim read is added.

| | Fixed in advance |
|---|---|
| Sample | early picks with a closing price, in the order the matches start. Read at the **40th** (interim) and the **100th** (final), or never: fewer than 100 by October 31, 2027 = not shown |
| Weight | w = min(`usd_1c`, $100): the dollars on offer up to 1¢ above the best offer of the second look, at most $100. Book not readable: w = 0 |
| Cost | the average fill price for w dollars, walked through the logged book, fee included |
| (a) price | w-weighted mean of closing mid − cost; bootstrap over whole match days (10,000 draws, fixed seed) |
| (b) size | at least **60%** of the picks had `usd_1c` of **$50** or more |
| **Interim, 40 picks** | (a) **99%** interval entirely above 0 and (b). Pass: early picks may go into a pilot proposal to the user. It never permits scaling up. No pass: carry on to 100, no other reads |
| **Final, 100 picks** | (a) **94%** interval entirely above 0 and (b). No pass: **not shown**, early picks stay out of any real-money proposal |

- **Why 94% and not 90% at the end.** Simulated with 2026's early bets (whole match days, 20¢ spread). With 99% / 90% a worthless edge passes in up to 7.5% of
  cases when the best prices have the least money, above the 6% limit the user set. The final read causes this: with a 99.8% interim bar it is still up to 7.3%. With 99% / 94% it is 2–5%.

| True CLV (dollar-weighted) | Passes at 40 | Passes by 100 | Passes by 100 if only just 60% of picks have $50 |
|---|---|---|---|
| 0 (false pass) | 0.4–1.2% | 2.9–4.9% | 2.1% |
| +5¢ | 14–20% | 64–70% | 32% |
| +10¢ | 61–66% | 100% | 60% |
| +15¢ | 94–95% | 100% | 64% |

- First number: every pick has $100. Second: the best prices have the least money (median $150; rank correlation about −0.5). The last column is a size exactly at the 60% bar,
  where the size test fails about half the time whatever the price. `scripts/research/h42_power.py`, 5,000–8,000 seasons each.
- The unweighted mean CLV and its interval are reported next to each read, without a verdict. Picks with `kalshi_live` empty are in neither group.
- The code (`lolbot.h42`) stores each read once and shows only the count in between. The monthly group figures stay descriptive.
- **Reported monthly (A5):** hours before the start each venue lists a match and first quotes both sides, and the share of matches Polymarket US lists and quotes first. 2026, minor leagues,
  July–October: both listed a median of 42–72 h before; Polymarket US listed first in 53–81% and quoted first in 71–81% of the matches on both venues.
  If Kalshi starts earlier in 2027, this edge may disappear.

## 5d. Shadow book: major leagues, early listings (never a pick, no stake)

The same rule for **major leagues** on Polymarket US, first 6¢ edge per series, all guards except the league scope and
the season-opener guard. Written to `data/paper/shadow_picks.jsonl` and settled like picks. `book` = `major_early` (Kalshi not
quoting) is the group of interest; `major_kalshi_live` is kept for comparison. **January openers are logged too and flagged
`opener`; they are reported separately** and never pooled with the rest. 2026: 20 early bets, +34.7% [+3.8, +65.5] (the
review's reading: 26, +27.3% [−1.8, +61.1]); 39 with Kalshi quoting, −0.5%. Far too few to act on. Descriptive in 2027.

## 5e. Shadow: likeliest line-ups (never a pick, no stake; the user, 2026-12-24)

The primary model assumes each team's last line-up plus dated roster moves. The shadow asks a small model (`lolbot.lineup_guess`, trained on the line-ups of 2021-25, no match results, no 2026) who is likeliest
to start in each role, and gives those line-ups to the same trained model B with the same weights, guards, edge and timing. Own files: `lineup_picks.jsonl`, `lineup_considered.jsonl`, their fills and settlement;
the monthly summary compares it with the primary on the same matches. It runs after the primary has logged, not at all when a run is already slow (200 seconds), and an error in it stops nothing.
2024-25: minor-league log loss −0.0027 [−0.0054, −0.0002], a thin pass. Descriptive in 2027: it can't replace the primary during the season.

## 6. If H30 fails (Kalshi January–June, pre-registered in the research log)

**H30 failed (2026-12-22):** 24 bets, −3.4% [−33.6, +26.1], CLV −1.0¢ vs the closing mid. Low
power (the CI still contains July–October's +18.8%), but it fails as written, so everything
below now applies.


- Paper stakes on both tracks are halved (quarter Kelly becomes eighth Kelly, cap 2.5%).
- July–October is treated as possibly specific to that period; the 2027 expectation becomes
  "0% or slightly negative" until 150 paper bets say otherwise.
- The entry-timing rule itself stays (it is frozen and still the best tested rule), and the
  fixed 6 h rule is scored alongside it as a comparison track, from the 5.5–6.5 h rows already
  written to `data/paper/considered.jsonl` on each hour's first run.
- Any real-money discussion waits for the "scale up" conditions of section 5a.

## 7. Pilot — DRAFT, NOT ADOPTED

*Drafted 2026-12-23 at the user's request. It has no effect until the user fills in the amounts, changes the ground rules in
`CLAUDE.md` in writing, and says "adopt". Until then: paper only, no orders, no trading accounts, no trading keys.*

- **Purpose:** measure real fills only: was the logged price available, at what size, at what cost. It isn't a test of the edge.
- **Before it can start, all of these:** (1) at least 8 weeks of depth logs that include early listings; (2) the order layer
  exists and has passed its dry run; (3) the user has explicitly changed the ground rules and set the amounts below.
- **Stake:** fixed, the same for every bet: $____ (user). No Kelly, no increases, no doubling after a loss.
- **Hard total loss limit:** $____ (user), for the whole pilot, never reset or topped up. Fees count, and an open bet counts as
  already lost, so a new bet is refused if losing every open bet would pass the limit.
- **Also refused:** more than ____ bets a day (user), any bet the primary rule didn't pick, any price worse than the signal + 1¢.
- **Ends** at 50 filled bets, at the loss limit, at the user's word (kill switch), or on October 31, 2027, whichever is first.
- **Recorded per bet:** signal price, order price, fill price and size, time to fill, unfilled part, fee, book before and after.
- **Pilot results never count toward the "scale up" conditions of section 5a,** good or bad, nor toward H42.

## Freeze (2027-01-15)

On that day: no open change above, `python scripts/dry_run_live.py 2026-08-05T06:03` passes, commit, and
`git tag strategy-2027-frozen`. The tag covers this file and `live.py`; `data/paper/strategy.json` holds
the blend weights quoted in section 1; it lies outside Git, so its content and hash are stored in `docs/freeze_2027.json`, with the package versions and the
hashes of the model code, the reference model's settings and calibration, the input baseline and this file. The daily update compares them and warns in
`ERRORS.txt` about every change after the freeze (`python -m lolbot.freeze`). `python scripts/audit_strategy.py` compares this file with the live code. Retraining on new games continues, as described there.
Bug fixes that make the code do what this file says are allowed and are dated below; anything that
changes which matches are picked, at what price or stake, needs the user's OK.

## Change log

- 2026-12-24 (evening): on the user's instruction after an outside read of `live.py`. **The primary rule, model and weights are unchanged; everything added can only remove picks.** Guards 9–12 added,
  busy-team window 12 h → 72 h. Fill check about 2 minutes after every pick; that price is the main result, also for H42 (5c, amended). Faults fixed: a cancelled, forfeited or finished match could
  confirm a market; a match moved forward could be picked while being played; the picks task could be stopped by its 9-minute limit during a Leaguepedia outage; two settlements at the same time
  could count a pick twice; the daily update was tied to winter time and would have run an hour late from March 14.
  Also decided by the user: matches OE never gets stay out; Ground Zero Academy stays two teams; the line-up guess runs as a shadow (5e).
  Stand-in rows are cut per league (guard 1): unrelated matches move no more than in an ordinary daily update.

- 2026-12-24: on the user's instruction. Teams OE lists twice (by name, then by ID) are joined under the rule in guard 4 (`lolbot.team_ids`): a repair of the data. Calibration, blend weights, edge, timing, scope and
  stakes are unchanged. Map chances of other 2026 matches move by 0.0007 (median), 0.0107 at most. The second repair (keeping matches OE never gets) stays off: it moves some unrelated matches by more than a tiny amount.

- 2026-12-24: on the user's instruction. Input alarm (guard 8), input log, freeze fingerprint, audit of this file against the code. The edge, timing, stakes, scope and
  weights are unchanged. Bug fixes in the live code, both models: stand-in games already in OE were counted twice; stand-in games could disappear at every second
  update; stand-in games carried Leaguepedia's patch number (26.24) instead of OE's (16.24), so each looked like a new patch; the season-opener guard used today's
  year, so on December 31 it let January matches through; short updates didn't refresh the ratings behind the patch input. The API fee cost is now logged, as section 1 says.

- 2026-12-23: part N, on the user's instruction. **Model changed to "B average" (`bavg`)** after it passed all four adoption gates (research log, part N); slopes and blend weights refitted for it. Edge (6¢), timing, guards and stakes are unchanged.
  The previous model runs all season as a paired reference with its own weights, picks and settlement. H42 uses `bavg`'s picks; its 94% final read is accepted.
  Bug fixes in the live code, both models: patch results were missing for upcoming matches; a team's second upcoming match counted the first one as played; lineup overlap was 0 instead of 5 for a team without a known lineup.

- 2026-12-23: part M, on the user's instruction. H42 (5c) amended before any 2027 data: dollar-weighted price test at the fill price, interim read at 40 picks,
  final interval 94%. Section 1 quotes the corrected backtest. Picks also log the book levels within 2¢ and the team keys. **The primary rule is unchanged.**

- 2026-12-23: part L, on the user's instruction after an outside review. **The primary rule (section 1) is unchanged.** Bug fixes in the
  guards: freshness per team instead of one global date (guard 1), a match still being played counts as busy (guard 6).
  Added: fields on every pick and full depth logging (section 4), H42 (5c), the major-league shadow book (5d), the pilot draft (7,
  not adopted). Polymarket US expectation restated (section 5). Late-May scale-up checkpoint withdrawn (5a).

- 2026-12-22: part K, on the user's instruction: cheapest route is part of the rule (section 1), Bo2 guard (guard 7),
  final text for the freeze. Bugs fixed in the live code (it did not do what this file says): Kalshi start times
  could not be read, so every Kalshi market would have been skipped; the schedule look-up crashed; Kalshi's 15¢ spread
  limit, used in the backtest, was missing.

- 2026-12-22: written (part F). Frozen from 2027-01-15.
- 2026-12-22: hourly picks task registered (section 4); first pick per market kept.
- 2026-12-22: entry timing changed to "first 6¢ edge from 24 h to 30 min before" (H27 passed),
  10-minute runs, busy-team guard added.
- 2026-12-22: part H schedule confirmation added to guard 4 (an academy-name guard was tried and dropped: it made mapping worse).
- 2026-12-22: part H follow-up: one-way academy guard, academy-alias guard and `MANUAL_NAMES`
  added to guard 4; section 1 timing figures replaced by the conservative, quote-fixed version;
  run window text corrected (0.5–24 h); expectation and look count updated; section 6 (H30
  failure plan) added.
- 2026-12-22: H30 failed; section 6 applied: stakes halved in `live.py` (eighth Kelly, cap 2.5%), fixed 6 h comparison track, no real money before the February review.
- 2026-12-22: four team names added to guard 4 (approved by the user): skipped markets 6.9% → 3.3% on 2026, no new wrong map.
- 2026-12-22: part J: evaluation plan with fixed measures and scale-up / keep / stop rules (5a), fee note corrected (5b), look count 360.
- 2026-12-22: **H35 adopted by the user**: entry window from 48 h instead of 24 h, half stake for entries 24–48 h before the start (`live.py`, `run_paper_picks.ps1`); section 5a (pending decision) removed.
- 2026-12-22: part I: look count 345, early-2027 expectation (few bets before April), H35 pending decision (5a), execution notes (5b), `alt_route_cost` logged.
