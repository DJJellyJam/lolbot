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
