# lolbot: status report for review

**Date:** 2026-12-20
**Purpose:** research a model that estimates win probabilities for professional League of Legends matches and compares them with prediction-market prices (Kalshi and Polymarket), to find betting edges.
**Status:** research and paper-trading tooling only. No orders have ever been placed.

## 1. Ground rules and environment

- **Rules set by the user** (in the project's `CLAUDE.md`): never place bets or orders, never create accounts, use only public endpoints with no API keys or logins, and ask before installing anything large.
- **Real-money autonomy:** the user has said they may later give "the bot" a Kalshi account with limited funds. That's not allowed under the current rules. If it happens, it should be an explicit decision by the user, with hard limits, after a period of paper trading.
- **Environment:** Windows 11, PowerShell 5.1, Python 3.14 in a `.venv`. Installed packages: pandas, numpy, pyarrow, scikit-learn 1.10, lightgbm 4.7, matplotlib, plus scipy as a dependency.
- **Code:** in `src/lolbot/`, kept in a private GitHub repo with regular commits. All data stays out of git under `data/`. An earlier accidental data commit was removed from history.
- **Evaluation protocol:**
  - The models never see the future: every prediction uses only earlier games.
  - Settings are tuned on 2024–2025 (validation).
  - 2026 is the test window.
  - The models are retrained every month on all games before that month.

## 2. Data

| Source | What | Size |
|---|---|---|
| Oracle's Elixir (OE) | Game-level data 2020–2026, 12 rows per game (10 players, 2 teams) | 77,466 games; ends 2026-12-06. Downloaded manually by the user because Google Drive blocks automated downloads with "quota exceeded". |
| Kalshi (public API) | KXLOLGAME series winner | 5,942 markets |
| | KXLOLMAP per-game winner | 10,518 markets |
| | KXLOLTOTALMAPS "over N.5 games" | 2,814 markets |
| | Price history | ~964k hourly candles (bid/ask/last/traded high-low). Prices exist only from late Oct 2025. |
| Polymarket (Gamma + data-api) | Match-winner markets | 3,795 |
| | Other types: handicap, games total, per-game winner, first blood, total kills | 41,990 listed, 34,049 ever traded. Download in progress. |
| | Price resolution | 15-minute buckets for newer match-winner markets; only 3-hour buckets for prop and per-game markets. |
| Leaguepedia (public Cargo API) | Roster changes, match schedules, game lineups | Roster download in progress. Anonymous use is heavily rate-limited, so it waits about 10 seconds between requests. |

**Team mapping:** markets are linked to OE series by fuzzy team-name matching within ±48 hours (custom similarity, rare-word and academy-suffix rules).
- 94.7% of markets were matched on each venue.
- Where a matched market has settled, its result agrees with OE's 99.8–99.9% of the time.
- 9,866 per-game markets checked against the actual game winner agree 100%.
- Ambiguous matches (1–2%) are excluded.

**Checks for information leaking from the future:**
- OE start times match Polymarket schedules (median +7 minutes).
- Prices are taken strictly before the cutoff, with a maximum staleness.
- Polymarket buckets are timestamped at the bucket's end.
- When betting early, any series where either team played in between is dropped.
- For later games in a series, only prices recorded after the previous game ended are used.

## 3. How it was built

1. **Setup.** Project layout, the OE downloader, and a price logger (built but deliberately not scheduled; the user decided to wait).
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
   - **Series odds:** series probability comes from the per-game probability via the independent-games formula, then a per-best-of calibration fitted on 2024–25.
5. **Market data and matching** (`market_history.py`, `matching.py`), as described in section 2.
6. **Backtest** (`backtest.py`).
   - **Prices:** Kalshi bets are bought at the ask plus the real taker fee, ceil(0.07·P·(1−P)). Polymarket bets cost the price plus an *assumed* 1¢.
   - **Blend:** model and market are combined by a logistic regression on logit(market) and logit(model), with no intercept.
   - **Rolling test:** each month, the blend weights, edge threshold and league scope (all vs minor) are chosen from earlier months only, and bets are placed only in that month. One bet per series.
   - **Reporting:** bootstrap 90% intervals and a quarter-Kelly bankroll simulation (5% cap per bet).
7. **Profit research** (sections 4–6): bet timing, per-game markets, series shape, props, limit orders, and the lineup-information audit.
8. **Live tooling** (`live.py`): predictions for matches not yet played, a frozen strategy file, a paper-trading log, and settlement.

## 4. Win-model accuracy (2026 test, series log loss, lower is better)

| Model | All series (n=4,514) | Major leagues (n=1,494) |
|---|---|---|
| Plain Elo | 0.5931 | 0.6234 |
| Hybrid player+team Elo | 0.5613 | 0.5954 |
| LightGBM, team form only | 0.5515 | 0.5827 |
| + player form, experience, roster continuity | 0.5471 | 0.5825 |
| **+ monthly retraining (current model, `gbm`)** | **0.5441** | **0.5772** |
| + recency weighting (half-life 365 / 730 days) | 0.5449 / 0.5433 | 0.5788 / 0.5777 |
| + per-position player features and tuned settings | 0.5438 | 0.5789 |
| + champion-pool × current-patch strength (empirical patch effect) | 0.5439 | 0.5774 |

- **Current model, other metrics:** 71.6% series accuracy, game-level log loss 0.5985, calibration error about 1.2%.
- **Settings search:** 36 LightGBM settings scored on 2024–25 all came out essentially tied.
- **Conclusion:** the win model looks saturated on OE data. The last three additions are kept in the code but switched off.

## 5. Betting results

All figures are 2026 rolling month-by-month tests. Unless marked otherwise, the model saw each game's **actual** lineup.

### Series winner, by hours before the start

| Hours early | Kalshi bets | Kalshi return [90% range] | Polymarket bets | Polymarket return [90% range] |
|---|---|---|---|---|
| 0 | 277 | +6.6% [−0.5, +13.9] | 100 | +28.7% [+14.9, +43.7] |
| 6 | 174 | +19.8% [+9.7, +30.0] | 185 | +24.9% [+14.2, +36.3] |
| 12 | 171 | +19.7% [+8.9, +30.0] | 108 | +38.2% [+24.7, +51.2] |
| 24 | 125 | +13.8% [−1.3, +28.1] | 103 | +33.0% [+19.2, +46.2] |
| 36 | 140 | +17.3% [+6.0, +28.6] | 78 | +46.3% [+33.5, +58.8] |

**Accuracy against Kalshi:** the market's accuracy gets worse the earlier you look, while the model's doesn't.

| Hours early | Market log loss | Model log loss |
|---|---|---|
| 0 | 0.552 | 0.568 |
| 6 | 0.562 | 0.564 |
| 24 | 0.570 | 0.554 |

### The lineup audit (most important)

The figures above give the model each game's actual lineup, which isn't known hours before the match. `lineups.py` re-predicts every series' first game using each team's lineup from its **previous** game, which is what a live system knows. It uses the same monthly models (`gbmlast`). Both the player-feature and the rating recomputations were checked to reproduce the stored values exactly.

| 2026 | Actual lineup (`gbm`) | Previous lineup (`gbmlast`) |
|---|---|---|
| Series log loss | 0.5441 | 0.5636 |
| Kalshi, 6h early | +19.8% [+9.7, +30.0] (174 bets) | **+10.6% [−0.1, +21.0] (186 bets)** |
| Polymarket, 6h early | +24.9% [+14.2, +36.3] | **+7.5% [−5.4, +20.2] (150 bets)** |

**By lineup situation** (Kalshi, the same 2,550 series at every lead, log loss):

| Group | Market 12h | 6h | 1h | At start | Model (actual lineup) |
|---|---|---|---|---|---|
| Same lineup as last game (2,045) | 0.566 | 0.560 | 0.557 | 0.556 | 0.571 |
| Changed within the split (377) | 0.551 | 0.536 | 0.526 | 0.514 | 0.506 |
| Changed after a break of more than 21 days (128) | 0.607 | 0.597 | 0.600 | 0.589 | 0.603 |

- **Same lineup:** the market beats the model at every lead. There's no edge there.
- **Lineup changed mid-split:** the model with the real lineup beats the market, which only learns the lineup gradually, mostly in the final hour. **The real edge is knowing the lineup early.**
- **Size of the effect:** about half the headline return came from lineup knowledge.

**Follow-up attempts on the honest model:**

| Attempt | Kalshi | Polymarket | Verdict |
|---|---|---|---|
| Training on previous-lineup features (`gbmTlast`) | +8.5% [−2.1, +19.3] | +11.9% [−1.5, +24.0] | No gain |
| Situation-aware blend (trust in the model varies with league, spread, longshot status, recent roster change, rest, team experience) | +5.7% [−2.4, +13.6] | +21.1% [+8.7, +32.2] | Not adopted; looks like noise after this much testing on 2026 |

**Realistic current estimate:** roughly +5% to +12% on Kalshi series markets, with a range that reaches zero. Polymarket is less certain because its costs are assumed.

### Other markets

**Kalshi per-game winner.** Return was about zero: −0.7% on 177 bets at the start, −0.4% on 272 bets 6 hours early. Only game 1 could be tested, because with hourly candles there's no valid price between games.

**Series shape** (`series_shape.py`). Treating games as independent overstates how often a series goes the distance:
- in 2024–25 Bo3, 41.3% predicted vs 36.3% actual;
- a Beta-distributed per-day strength, fitted on 2024–25 (Bo3 kappa 7.9, sharpening 1.04; Bo5 kappa 8.0, sharpening 0.89), corrects it;
- on 2026, Bo3 deciders are predicted at 35.2% vs 35.1% actual, and Bo5 at 25.8% vs 24.4%.

**Kalshi games total (over N.5 games).** The market overprices "over":

| Line | Market | Actual | Model |
|---|---|---|---|
| 2.5 | 40.5% | 38.1% | 36.0% |
| 4.5 | 31.2% | 23.6% | 26.0% |

- The model is more accurate than the market (log loss 0.6388 vs 0.6477 on 2,047 series), and the blend weights the model more (0.74 vs market 0.22).
- But spreads are wide (median 6¢, mean 18¢). The rolling test gives −1.5% (266 bets). Buying the under only in tight books (spread ≤ 2¢) gives +6.1% on 232 bets, not chosen out of sample.

**Polymarket handicap.** +13.4% on 35 bets so far, with most of the data still downloading. Polymarket totals, per-game winners and kills haven't been tested yet.

**Limit orders** (`execution.py`). Orders are posted at p − minimum edge, counted as filled only if a later trade went through strictly better than that price before the start, and charged an assumed maker fee of 0.0175·P·(1−P).
- Series winner: +22.1% on 149 fills vs +19.8% buying at the ask. Filled orders earn less than taker bets at every threshold: they mostly fill when the market moves against you.
- Games total: +2.9%.
- **Not worth using.**

## 6. Prop models (not yet tested against market prices)

- **Total kills** (`props.py kills`):
  - **Model:** LightGBM (Poisson) plus a negative-binomial spread (r = 20.9).
  - **Inputs:** team, player, league and patch kill rates, the strength gap and game number.
  - **Result:** over/under log loss on 2026 is 0.669 vs 0.692 for the league average. Players' kill tempo is the main input.
  - **Bias:** monthly bias is small and changes sign.
- **First blood** (`props.py fb`): close to a coin flip. Log loss 0.688, probabilities mostly between 0.47 and 0.56. Low priority.

## 7. Live tooling (`live.py`)

- **Matches not yet played** are added as games without a result, so the same feature code applies with no leakage.
- **Assumed lineups:** each team's previous lineup.
- **Ratings:** computed for unplayed games without changing anything; a read-only lookup was added after the first version had side effects.
- **Final model:** trained on all games up to the given date. Calibration and series-shape parameters come from the previous-lineup predictions on 2024–25.
- **Replay test:** pretending it was 2026-08-15, it predicted the next 3 days' 44 series within 0.007 on average of the backtest's predictions.
- **`strategy`** freezes the rule the rolling test would choose next, into `data/paper/strategy.json`. It was fitted on all of 2026 with the honest previous-lineup predictions:
  - **Kalshi:** blend weights 0.71 market / 0.38 model; minimum edge 8¢; all leagues.
  - **Polymarket:** blend weights 0.80 market / 0.27 model; minimum edge 6¢; minor leagues only.
- **`picks`:**
  - **Inputs:** open Kalshi and Polymarket match markets starting 4–8 hours from now.
  - **Team mapping:** both names are mapped together, preferring the same league, and unclear cases are skipped. Checked on 2,900 past markets: 93.6% agree with the backtest's matching, 0.9% wrong, 5.5% skipped.
  - **Output:** edges and quarter-Kelly stake suggestions, written to `data/paper/picks.jsonl` and `considered.jsonl`.
  - **Freshness warning:** it warns if OE data is more than 2 days old.
- **`settle`:** fills in results from Kalshi and Polymarket public market data.
- **No markets are open right now** (offseason), so `picks` has only been exercised with zero markets.

## 8. Known weaknesses (please review these)

1. **Testing many ideas on one window.** 2026 is the only period with market prices, and many strategy variants have been scored on it. Even "rolling" choices use thresholds picked on earlier 2026 months. The real out-of-sample test is the 2027 season.
2. **Lineup information.** About half the backtest edge came from lineup knowledge. The honest edge's 90% range reaches zero.
3. **Polymarket costs are assumed** (1¢, no fee), and price history is coarse: 15-minute buckets, about 1–2 hours stale on average, and only 3-hour buckets for props.
4. **Capacity isn't modeled.** The edge sits in thin, minor-league markets. Order-book depth was never logged, so the stake that's actually achievable is unknown. Kelly growth figures are optimistic.
5. **Kalshi history is hourly,** so in-series and between-game pricing can't be tested.
6. **Data freshness.** OE needs manual downloads, and live predictions degrade if it's stale. Leaguepedia is a faster source but heavily rate-limited for anonymous use.
7. **Unvalidated parts.** Team mapping is about 94% coverage. The `picks` path hasn't run against real open markets.
8. **Season start.** Offseason roster changes make previous lineups badly wrong at the start of a season: log loss 0.70 on "changed after a break" series. Roster data is needed before the 2027 season.

## 9. Future plans, in priority order

1. **Roster-adjusted lineups.** Finish the Leaguepedia roster download and apply announced roster moves (`lineups.py --mode roster`, `gbm --alt roster`). Measure how much of the lost edge comes back, especially at season start.
2. **Remaining market types.** Finish the Polymarket download and backtest handicaps, games totals, per-game winners (games 2+ may be testable where prices exist after the previous game ended), total kills and first blood, all with the honest lineup setup.
3. **Write down the 2027 strategy before the season**, then paper-trade from the first games (mid-January 2027) using `live.py picks` and `settle`. Turn on the price logger in early January if the user agrees, adding order-book depth to measure capacity.
4. **Lineup speed.** Look for public, keyless sources of starting lineups before matches, and measure how long markets take to price them. That's where the largest edge appears to be.
5. **Data freshness.** Use Leaguepedia's game lineups and results as a near-real-time supplement to OE.
6. **Possible later work:**
   - minute-level Kalshi candles for between-game series pricing;
   - recalibrating the kills model against market lines;
   - updating `CLAUDE.md` to describe the pipeline, which needs the user's OK.
7. **Real money only with the user's explicit decision**, a change to the ground rules, hard loss and stake limits, and only after paper results agree with the backtest.

## 10. Current state

- **Code:** committed and pushed through `f565608`. `docs/research_log.md` records every experiment.
- **Still running:**
  - the Polymarket price-history download (several hours left);
  - the Leaguepedia roster download (slow because of the rate limit).
