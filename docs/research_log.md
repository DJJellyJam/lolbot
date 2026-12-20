# Research log

What was tried, how it was measured and what came of it. Newest last.

## Evaluation protocol

- **Model accuracy**: tuned on 2024-2025 ("validation"), reported once on 2026+ ("test").
  Monthly walk-forward retraining: every prediction uses only games before its month.
- **Betting**: market prices exist only from late 2025, so strategies are scored with a
  rolling monthly walk-forward on 2026: every month's blend, threshold and league filter
  are chosen from earlier months only. Results carry a bootstrap 90% interval.
- Many ideas have now been scored on the same 2026 window, which flatters the best of
  them. The honest test is the 2027 season with rules fixed in advance.

## Win model (series log loss on 2026 test; lower is better)

| Model | All | Major leagues |
|---|---|---|
| Plain Elo | 0.5931 | 0.6234 |
| Hybrid player+team Elo | 0.5613 | 0.5954 |
| LightGBM, team form | 0.5515 | 0.5827 |
| + player form, experience, roster continuity (static) | 0.5471 | 0.5825 |
| **+ monthly walk-forward retraining (current `gbm`)** | **0.5441** | **0.5772** |
| + recency weighting (half-life 365 / 730 days) | 0.5449 / 0.5433 | 0.5788 / 0.5777 |
| + per-position player features + tuned LightGBM | 0.5438 | 0.5789 |
| + champion pool x patch meta | 0.5439 | 0.5774 |

The last three tie: the win model looks saturated on Oracle's Elixir data.

## Series shape (decider / totals / handicap / exact score)

Independent games overstate deciders (Bo3 2024-25: 41.3% predicted vs 36.3% actual).
`series_shape` puts a Beta distribution on the day's per-game strength (fitted on
2024-25: Bo3 kappa 7.9, Bo5 kappa 8.0). On 2026: Bo3 decider 35.2% predicted vs 35.1%
actual; decider log loss 0.6290 vs 0.6347 (independent games).

## Props

- Total kills (`props kills`): LightGBM poisson + negative binomial (r = 20.9). 2026
  over/under log loss at a league-average line 0.669 vs 0.692 (league average baseline).
  Top feature: players' combined-kills rate across all their teams.
- First blood (`props fb`): near coin flip, 2026 log loss 0.688; probabilities mostly
  0.47-0.56. Not worth betting unless markets are far off.

## Betting backtests (rolling monthly walk-forward, 2026)

| Market | Bets | ROI | 90% CI |
|---|---|---|---|
| Kalshi series winner, at start | 277 | +6.6% | -0.5% .. +13.9% |
| Kalshi series winner, 6h before (no games in between) | 174 | +19.8% | +9.7% .. +30.0% |
| Kalshi series winner, 12h before | 171 | +19.7% | +8.9% .. +30.0% |
| Polymarket series winner, 6h before (assumed 1c cost) | 185 | +24.9% | +14.2% .. +36.3% |
| Kalshi per-map winner, game 1 only | 177-272 | about 0% | -11% .. +10% |

Edge comes from minor leagues, thin markets and prices taken several hours early; in
major leagues at match time the market is better than the model.

### Kalshi games total (KXLOLTOTALMAPS), 2026

The market overprices deciders: line 2.5 market P(over) 40.5% vs actual 38.1% (model
36.0%); line 4.5 market 31.2% vs actual 23.6% (model 26.0%). Model log loss 0.6388 vs
market 0.6477 on 2,047 series; blend weights market 0.22, model 0.74.
But spreads are wide (median 6c, mean 18c): edge vs mid is +14..+27%, at ask+fee -8..-10%.
Taker under bets in tight books (spread <= 2c): +6.1% on 232 bets. Rolling walk-forward
taker: -1.5% (266 bets). Not a reliable profit source as a taker.

### Limit orders (lolbot.execution), lead 6h

Maker simulation (post at p - min_edge, fill only if a later trade went through strictly
better, cancel at start, maker fee 0.0175 P(1-P)):
- Series winner: fills earn LESS than taking the same bets at every threshold (adverse
  selection). Rolling maker +22.1% on 149 fills vs taker +19.8% on 174 bets: no gain.
- Games total: rolling maker +2.9% [-9.3% .. +14.8%] on 188 fills.
Conclusion: taking at the ask is fine; resting orders mainly fill when we are wrong.

## Lineup knowledge: how much of the edge is real? (important)

The backtests above give the model each game's ACTUAL lineup. 26% of 2026 series start
with a lineup different from the team's previous game. `lineups.py` re-predicts every
series' first game with each team's previous lineup (what a live system knows), using the
same monthly models (`gbm --alt last` -> `gbmlast`):

| 2026 test | gbm (actual lineup) | gbmlast (previous lineup) |
|---|---|---|
| Series log loss | 0.5441 | 0.5636 |
| Kalshi rolling ROI, 6h lead | +19.8% [+9.7, +30.0] (174) | +10.6% [-0.1, +21.0] (186) |
| Polymarket rolling ROI, 6h lead | +24.9% [+14.2, +36.3] (185) | +7.5% [-5.4, +20.2] (150) |

Kalshi log loss by lineup situation (same 2,550 series at every lead):

| Group | Market 12h | 6h | 1h | 0h | Model (actual lineup) |
|---|---|---|---|---|---|
| Same lineup (2,045) | 0.566 | 0.560 | 0.557 | 0.556 | 0.571 |
| Changed within split (377) | 0.551 | 0.536 | 0.526 | 0.514 | 0.506 |
| Changed after >21d break (128) | 0.607 | 0.597 | 0.600 | 0.589 | 0.603 |

- With an unchanged lineup the market beats the model at every lead: no edge there.
- Mid-split lineup changes are where the edge is; the market learns them gradually,
  mostly in the final hour. The profitable situation is knowing the lineup early.
- About half of the headline backtest ROI came from lineup knowledge. Treat ~+10% as
  the realistic Kalshi figure until lineups can be known before the market.
- Plan: Leaguepedia (public, no key) RosterChanges for announced moves; ScoreboardPlayers
  for fast results with lineups. Anonymous Cargo queries are heavily rate limited.

## Market coverage (2026)

Kalshi: KXLOLGAME 5,942 markets; KXLOLMAP 10,518; KXLOLTOTALMAPS 2,814; Worlds-only props
(first blood/dragon/baron, kills, towers, spread, exact score). Polymarket: per-game winner
($1.65B traded), series winner ($1.38B), map handicap ($94M), games total ($31M), total
kills per game ($18M, 26k markets), first blood ($2.3M). Polymarket keeps only 3-hour
price history for prop and per-game markets.

## Robustness review, part A (2026-12-20, after external review)

Setup for everything below: honest previous-lineup model, bets 6h before start, Kalshi
taker at ask + fee, Polymarket at price + 1c, rolling monthly selection (`lolbot.robustness`).

### Side leak found and fixed (important)
- `team_a` is the game-1 BLUE side. The per-best-of Platt calibration had an intercept
  (+0.10..+0.12 logit, about +2.5 points) that learned "game-1 blue wins more often".
  Game-1 sides are generally not known 6h ahead, so the model was using information the
  market did not have. Live (`live.py`) was worse: there team_a is alphabetical, so the
  intercept favoured an arbitrary team.
- Fix: `ratings.platt_fit(side_neutral=True)` (both orientations, no intercept); used by
  `live.calibrators`; `robustness neutralize` writes `<model>N` series preds.
- Evidence the side matters: 2026 Kalshi team_a markets: market 0.496, actual 0.521.
  OE 2024-26 game-1 blue series win rate 51-56% by year/format. Kalshi prices it as ~0.
  => a side signal is worth ~3 points IF the game-1 side can be known before betting
  (open question, part B).

| Honest Kalshi 6h (rolling) | bets | ROI [90% CI] | Polymarket |
|---|---|---|---|
| gbmlast (with side intercept) | 186 | +10.6% [-0.1, +21.0] | +7.5% [-5.4, +20.2] |
| **gbmlastN (side-neutral) = new honest baseline** | 213 | **+7.1% [-3.0, +16.8]** | +3.0% [-10.3, +15.7] |

### Fees (verified from Kalshi's public API `/series/{ticker}`, 2026-12-20)
KXLOLGAME, KXLOLMAP, KXLOLTOTALMAPS, KXLOLSPREAD, KXLOLKILLS: `fee_type = quadratic`,
`fee_multiplier = 1`, no scheduled fee changes for any LoL series. Taker fee =
ceil(0.07*P*(1-P)) per contract: the backtest is right. **Makers pay nothing** on these
series (the "quadratic_with_maker_fees" type is not used): `execution.py`'s 0.0175 maker
fee was too pessimistic, but maker fills still underperform taker bets (adverse selection),
so the conclusion stands.

### Closing-line value (gbmlastN, close = last mid before OE start)
- Kalshi: 213 bets, mean CLV +1.7c vs entry mid (t = 2.8), 61% positive, 8% unchanged.
  Close minus all-in cost -1.1c (fees+spread eat it at the close). ROI when CLV>0 +16.8%
  (130), CLV<=0 -8.9% (83).
- Polymarket (only Jul+ has fine prices): 92 bets, mean CLV +4.1c (t = 4.1).
- Reading: the market moves toward us after we bet, so the model carries information the
  market has not priced yet. Positive CLV is the best evidence of a real edge we have.

### Horse race: logit(close) ~ logit(price at L) + logit(model), Kalshi, 2,535 series
| L | coef price | coef model (t) | corr(model-price, move) | move direction hit |
|---|---|---|---|---|
| 12h | 0.85 | 0.20 (t 10.6) | 0.35 | 64% |
| 6h | 0.95 | 0.08 (t 6.1) | 0.17 | 57% |
| 1h | 0.99 | 0.01 (t 1.2) | 0.06 | 53% |
The model predicts price movement strongly 12h out, less at 6h, not at 1h: the market
absorbs our information during the day. Betting earlier captures more of it, but earlier
bets more often have a team play in between (guard drops ~4%).

### Where the honest Kalshi profit comes from (gbmlastN, 213 bets, +7.8 units)
- By month: Apr +3.5, May +1.4, Jun +1.4, Jul -1.6, Aug +1.8, Sep +1.0, Oct +0.4.
  Without the best month +4.3; without the best 2 months +2.5. Spread across months.
- By tier: **minor leagues +12.2% (140 bets, +8.3u); major -1.2% (73, -0.5u).**
- Favourites +5.8% (111), underdogs +9.8% (102). Price <20c: +41% on 18 bets (noise);
  excluding <20c: +6.2% (195). Not a longshot artefact.
- By league: LPLOL +5.1u of 7.8 (12 bets, +87%). **Without LPLOL +2.7u; without the best
  3 leagues -2.3u.** The profit is concentrated in a few minor leagues: fragile.
- Polymarket: minor +6.5%, major -7.6%; favourites +12%, underdogs -14%. All unverified
  (see tradability).

### Blend calibration (out of sample, Kalshi)
| | log loss | slope | intercept (team_a) | ECE |
|---|---|---|---|---|
| market | 0.5565 | 1.05 | +0.15 | 0.031 |
| model (side-neutral) | 0.5735 | 0.91 | +0.14 | 0.035 |
| free blend (w 0.67 mkt + 0.44 model) | 0.5524 | 1.00 | +0.15 | 0.035 |
| sum-to-1 blend (w_model 0.38) | 0.5527 | 1.08 | +0.15 | 0.036 |
The free blend's weights summing to 1.11 just sharpens it: its slope is 1.00 (well
calibrated); the sum-to-1 blend is under-confident (slope 1.08). The remaining intercept
is the game-1 side effect that neither the market nor the neutral model knows.
Rolling bets: free +7.1% (213) vs sum-to-1 +3.5% (286). Keep the free blend.

### Integrity / late-move filter (Kalshi, gbmlastN)
- Diagnostic (uses future prices, not a rule): minor-league bets whose price fell >=5c by
  1h before start: 5 bets, all lost (-100%); the rest +9.5% (208).
- Usable rule (wait, recheck 1h before, buy at the 1h ask): all candidates +3.8%; skip
  those that moved >=5c against us +6.1% (207). Still worse than betting at 6h (+7.1%),
  because waiting gives up the CLV. Not adopted; revisit with live depth/price logging.

### Tradability (to settle before any Polymarket result counts)
- Every Polymarket figure here uses the INTERNATIONAL Polymarket (gamma-api/data-api).
  US residents are close-only there. Polymarket US (CFTC-regulated app) is a different
  venue with its own markets, fees (reported ~0.07*P*(1-P) taker from Nov 2026) and
  liquidity; reports conflict on whether it is available in Illinois. **All Polymarket
  results are UNVERIFIED** until Polymarket US availability, fees and LoL liquidity are
  confirmed from official pages.

### Trial count (variants scored on the 2026 test window)
- Win-model variants: 18 (elo, hybrid, gbm team-only, gbm+player, gbm monthly, hl365,
  hl730, gbm2, gbmchamp, gbmlast, gbmT, gbmTlast, 6 static versions).
- Betting evaluations: about 50 (5 leads x 2 venues for gbm; gbmlast, gbmTlast, meta
  blend, gbmlastN, sum-to-1 blends; per-map 0h/6h; totals rolling + tight-spread under;
  handicap; limit orders x ~4; early elo/hybrid backtests; 8 integrity rules).
- Each rolling run also searches 9 thresholds x 2 scopes internally (fixed procedure).
- With ~50 looks, a +7% result with a CI touching -3% is weak evidence. The 2027 season
  is the real test; the CLV t-stat is the most trustworthy signal we have.

## Part B: new variables. Hypotheses written BEFORE testing (2026-12-20)

Gate for keeping a variable: honest setup (previous-lineup or roster-adjusted features for
series first games), walk-forward 2024-25 series log loss AND calibration (ECE) improve,
and Kalshi CLV on 2026 does not get worse (2024-25 has no market prices, so the CLV check
necessarily uses 2026 and adds a look at it; counted in the trial log). Every result is
reported, kept or dropped. Harness: `gbm --extra <name>` (lineup-independent features
merged into every frame), `gbm --alt roster` (lineup features).

- **H1 Roster-adjusted lineups.** Applying Leaguepedia roster moves dated >= 24h before the
  bet to each team's previous lineup, and using the announced overlap with that lineup as
  `p_overlap_prev` (instead of a fixed 5), recovers part of the log-loss gap between the
  previous-lineup model (2026: 0.5636) and the actual-lineup model (0.5441), most of all at
  season start and after breaks.
- **H2 Season-start rating reset.** The hybrid rating's yearly regression (0.4) and new
  player/team offsets were tuned on all games; tuned on 2024-25 openers with honest
  lineups they improve opener accuracy without hurting the rest of the season.
- **H3 Region-adjusted transfers.** A player moving to a different league keeps a raw
  rating earned against other opponents; teams with recent imports are mis-rated in a
  consistent direction (residual of the model), fixable with a per-league-pair offset
  estimated from international results.
- **H4 Patch adaptation.** Teams differ in how fast they adapt to a new patch; a team's
  past results relative to expectation in the first games after patch changes predicts its
  results early in the next patch (feature: adaptation residual x games since patch).
- **H5 Schedule/travel.** Back-to-back days, games in the last 3 days and playing an
  international event outside the team's home region affect results beyond rest days.
- **H6 Side by patch.** The blue-side advantage varies by patch; a rolling pre-game
  patch-level blue win rate improves per-game predictions where the side is known
  (games 2+, per-map markets).
- **H7 Fearless pool depth.** In Fearless draft, champion-pool depth matters more in games
  3-5; pool depth adds information for later games even though it did not help overall.
- **H8 Game-1 side known in advance.** Kalshi prices the game-1 blue side at ~0 while it
  wins 52-53%; if a public schedule (Leaguepedia MatchSchedule Team1) reliably names the
  game-1 blue side before betting, the side intercept becomes legitimate (+~3 points).
