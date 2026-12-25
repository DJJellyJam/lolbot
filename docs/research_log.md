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

### Results so far (part B; honest previous-lineup features, 2024-25 walk-forward, paired)
| Trial | series log loss (base 0.5757) | diff (SE) | ECE (base 0.0216) | games 2+ diff (SE) | verdict |
|---|---|---|---|---|---|
| H4 patch adaptation (`--extra patch`) | 0.5747 | -0.00098 (0.00024), t -4.1 | 0.0216 | -0.00018 (0.00031) | **keep** (pending CLV check) |
| H5 schedule/travel (`--extra schedule`) | 0.5757 | -0.00001 (0.00016) | 0.0218 | +0.00020 (0.00020) | drop |
| H6 side by patch (`--extra side`) | 0.5761 | +0.00034 (0.00019) | 0.0218 | -0.00005 (0.00024) | drop (no per-game gain either) |

- **H2 season-start reset** (hybrid rating, honest previous lineups, 36 settings; game-level
  log loss on series first games): current (regress 0.4, new player -200, new team -100):
  openers 2024-25 0.6114, rest 0.6063, 2026 openers 0.6419. Best on 2024-25 openers
  (regress 0.4, new player -300, new team -200): openers 0.6072 (-0.004) but rest 0.6085
  (+0.002); weighted over all games +0.001 worse; 2026 openers 0.6405 (-0.001). **Dropped**
  (mixed). Openers are mainly a lineup problem, not a rating-reset problem.
- **Season openers** (first 28 days of leagues starting Jan-Feb), series log loss:
  honest model 2024 0.5795 vs rest 0.5755; 2025 0.5834 vs 0.5737; 2026 0.5847 vs 0.5600.
  Kalshi 2026 openers at 6h: market 0.639, model 0.643 (vs 0.554 / 0.571 the rest of the
  year): both are much worse at season start and the model has no edge there.
- **H3 transfers, diagnostic** (gbm residual win - p per team-game, 2024-26, actual
  lineups): teams fielding a player in his first 20 games after moving to a weaker tier
  beat the model by +2.1 points (1 mover, se 0.6) / +1.6 (2+); every year +1.7 to +2.0.
  Moving up: -0.3 to -0.9 (not significant). Mechanism: the yearly rating regression pulls a
  player toward his NEW league's mean. Feature `--extra movers` built from the assumed
  lineup (previous or roster-adjusted) and the team's league; trial running.
- **Roster moves (H1 data)**: with the 24h rule, announced Leaguepedia moves change 3.1% of
  series-first-game lineups, while 25.7% actually differ from the previous game: announced
  moves explain only a small part of lineup changes (most are subs/benchings decided late).

### 2027 team identity (`lolbot.identity`, Leaguepedia 2027 rosters + roster moves)
- 53 teams in the January main events (LCK Cup, LPL League Cup, LEC Winter, LCS Lock-In,
  CBLOL Cup): all but 4 match an OE team by name. No history: OpTic Gaming (LCS; 2 of 5
  players have OE history), Trace Esports (LPL; 3 known), plus "TBD" and Xi Lai Gaming (LPL
  League Cup, no roster yet). These are rated from their players' histories (80% of
  strength), team rating starts at league mean - 100; unknown players at league mean - 200.
- "Same name, rebuilt roster" (<=1 player from the 2026 lineup): BNK FEARX, Kiwoom DRX,
  Nongshim RedForce (LCK), Disguised, FlyQuest (LCS), Keyd Stars (CBLOL), Top Esports, Weibo
  (LPL), GIANTX, SK Gaming, Team Heretics, Team Vitality (LEC) and more. Player ratings
  follow the players, but TEAM FORM features carry the 2026 team's stats: a known weak spot
  at season start (candidate: decay team form by roster overlap).
- Lower-tier leagues: 77 teams with moves since Oct 2026 are new or unmatched (34 with no
  player history at all). Many 2027 LPL/CBLOL rosters are still incomplete on Leaguepedia;
  rerun `python -m lolbot.leaguepedia season` and `python -m lolbot.identity` in January.
- `data/leaguepedia/team_aliases.json` (Leaguepedia name -> OE key) now feeds live team
  mapping.

### 2027 rule and format changes (web sources, to re-check in January)
- LEC 2027: three splits, no Bo1 (Bo3 round robin, Bo5 playoffs), Fearless + "First
  Selection" (a team chooses side OR first pick) carry over.
- LCK Cup 2027: 10 teams, two groups, Hard Fearless.
- LPL 2027: split 1 replaced by a 16-team "League Cup" in four city conferences, amateur
  teams included (new teams with no history), home-and-away Bo5 quarterfinals.
- LCP 2027: becomes a bracket stage fed by PCS/VCS/LJL qualifiers (league labels change).
- LCS 2027 Lock-In: 8 teams (two groups, Bo3); CBLOL Cup: Bo1 round robin, Bo5 playoffs.
- Impact on variables: best-of mix shifts (more Bo3 in LEC, Bo1 in CBLOL) - handled per
  best-of. "First Selection" means the team with priority may take first pick instead of
  blue side, so game-1 side is decided at the draft: another reason the side intercept
  must stay off unless the side is published in advance. Game number keeps its meaning;
  Fearless (already in 2025-26 data) makes later games depend on pool depth (H7).

### Polymarket US (web, unverified affiliate sources)
- polymarket.us lists LoL match markets (including minor leagues) and futures; reported
  $5k liquidity rewards per LoL/CS2 match; taker fee ~0.07*P*(1-P) from Nov 2026, makers 0.
- Illinois availability: sources conflict. Our backtest uses the international venue only.
  Polymarket results stay UNVERIFIED.
- **H6b (added after the game-number check, before testing).** Blue-side value by game
  number moves with side-selection rules (major leagues, game-2 blue win: 2025 47%, 2026
  60%); a rolling pre-game blue win rate per game number (all leagues and per tier)
  tracks these shifts faster than monthly retraining and improves per-game predictions.

### Part B results, round 2 (paired vs `trbase`, 2024-25 walk-forward, 11,010 series)
| Trial | lineups | series log loss | diff (SE, t) | ECE | verdict |
|---|---|---|---|---|---|
| base | previous | 0.5757 | - | 0.0216 | |
| **H1 roster-adjusted lineups** | roster | 0.5720 | -0.0037 (0.0013, t -2.8) | 0.0213 | **keep** |
| H3 movers | previous | 0.5752 | -0.0005 (0.0004, t -1.2) | 0.0216 | drop |
| H3 movers | roster | 0.5715 vs 0.5720 | -0.0006 (0.0004, t -1.4) | 0.0210 | drop |
| **H1 + H4 patch** (`trpr`) | roster | 0.5710 | -0.0010 vs roster (0.0002, t -4.1) | 0.0210 | **keep (adopted)** |
| H1 + H4 + H3 (`trpm`) | roster | 0.5706 | -0.0014 vs roster (0.0005, t -3.2) | 0.0209 | movers part not significant |
| H7 Fearless pool depth | actual (games 3-5, 2025) | per game -0.00075 (0.0006) | | | drop (series figure invalid: alt frames carry actual-lineup pool features) |
| H6b blue rate by game number | previous | 0.5754 | -0.0003 (0.0002); per game 1/2/3-5: -0.0003/-0.0001/-0.0003, all n.s. | 0.0216 | drop |
| H8 Leaguepedia Team1 = game-1 blue? | | Team1 is game-1 blue in 49.1% of 4,495 matched 2026 series (LJL 82%, LAS 86%, LCS 30%) | | | drop: the schedule does not reveal sides; side intercept stays off |

Movers were the strongest diagnostic (+2 points residual) but add little once player
form across teams is in the model; worth revisiting with a real league-strength scale.

**2026 market check of the kept set (Kalshi, 6h, rolling; 3 more looks at 2026):**
| model | bets | ROI [90% CI] | mean CLV (t) | CLV>0 | Polymarket (unverified) |
|---|---|---|---|---|---|
| trbaselast (= gbmlastN) | 213 | +7.1% [-3.0, +16.8] | +1.73c (2.8) | 61% | +3.0% |
| trbaseroster (H1) | 292 | +5.3% [-1.5, +12.4] | +1.37c (3.0) | 63% | +6.5% |
| **trprroster (H1+H4, adopted)** | 287 | **+8.3% [+1.1, +15.8]** | +1.60c (3.2) | 65% | +11.6% [-0.3, +23.2] |
CLV is not worse (per-bet mean within noise, t higher). Adopted as the live model
(`live.LIVE_NAME = "trpr"`, `CALIB_SOURCE = "trprroster"`, roster moves and patch
features computed live, strategy refrozen: Kalshi minor leagues, edge >= 6c).
Breakdown of the adopted model's Kalshi bets: majors +30% (37 bets), minors +5.1% (250);
underdogs +24.5% (97), favourites +4.5% (190); <20c -61% (18 bets) - excluding them +9.4%;
profit +13.9u, without the best month +6.0u, **without the best 2 months +1.1u** (time-
concentrated), without the best league +11.0u, without the best 3 leagues +6.2u.
Horse race unchanged (model coef t 10.8 at 12h, 5.8 at 6h, 1.4 at 1h).
Live replay (2026-08-15, 44 series): live vs backtest mean |diff| 0.014 (was 0.007): live
assumes the league's latest patch and playoffs = False (3 of 44 were playoffs); both are
real live-information gaps, not bugs.
- **H9 (before testing) Coaching changes.** A new head coach at season start shifts a team's
  results vs expectation in its first weeks (direction unknown a priori); a flag for
  "head coach changed since the team's last game" improves opener predictions.
- **Polymarket US, official pages (read 2026-12-20).** docs.polymarket.us/fees.md: app/web
  taker fee = theta*C*p*(1-p), theta 0.11 below $10k trailing-30-day volume (0.10 / 0.09 /
  0.0695 at higher tiers); API takers 0.0695 (70% rebate through 2026-12-31). Makers pay
  nothing (rebates only at very high volume). That is HIGHER than Kalshi's 0.07 for a
  small account: a 50c contract costs ~2.75c in fees vs 1.75c on Kalshi. LoL match pages
  exist (e.g. Cupid vs Disguised, LCS Promotion, Oct 2026) with match winner, games
  handicap, total games and per-game lines; the LoL hub was empty on 2026-12-20
  (offseason); no volume is shown. Neither the legal nor the FAQ pages list restricted
  states, so **Illinois availability is still unconfirmed**. Backtest Polymarket results
  assume +1c and no fee, which is too optimistic for Polymarket US: re-cost before use.
  Re-costed (same 161 bets, adopted model, fee rounded up to the cent on top of the +1c
  spread): theta 0.0695 -> +7.3% [-4.2, +18.5]; theta 0.11 -> +5.4% [-5.8, +16.4] (was
  +11.6% fee-free). This assumes Polymarket US prices and liquidity track the international
  venue's, which is unverified.

### Data freshness (`lolbot.freshness staleness`, live pipeline, Feb-Oct 2026, 4,047 paired series)
| data age | series log loss | extra vs fresh (SE) | mean abs change in p |
|---|---|---|---|
| 0 days | 0.5672 | - | - |
| 1 day | 0.5748 | +0.0076 (0.0022) | 0.021 |
| 3 days | 0.5808 | +0.0136 (0.0029) | 0.033 |
| 7 days | 0.5902 | +0.0230 (0.0043) | 0.068 |
One day of missing results costs about twice what roster-adjusted lineups gained. Routine
(`scripts/update_daily.ps1`, ~3 min of processing after the OE download): OE download,
`data` 88s, `ratings --no-tune` 5s, `features` 37s, patch features 3s, Leaguepedia roster
moves (incremental) and recent results, identity, picks, settle. Rebuilds verified
byte-identical. **Freshness guard** in `live.picks`: a match is skipped when Leaguepedia
shows either team played after the last OE game (OE lags; a full Leaguepedia-to-OE
supplement is not built because Leaguepedia lacks the 15-minute stats the features use).
**Season-opener guard**: the rolling backtest placed no bets before April 2026 (it needs 3
months of history), so January openers are untested; on Kalshi 2026 openers the model
lost to the market (0.654 vs 0.639). Live logs openers but does not pick them unless
`--include-openers`.
**End-to-end test**: `live picks --simulate <time>` replays archived Kalshi prices through
the live code (2026-04-12, 2026-07-18, 2026-08-14 ran clean).
- **H9 coaching changes** (`--extra coach`, 7,501 Leaguepedia coach moves since 2023-06,
  "new coach / new head coach in the last 60 days", roster lineups + patch): series
  +0.00014 (SE 0.0002) vs the adopted model; openers +0.00004 (0.0005). **Dropped.**

### Trial count update (2026-12-21)
- Feature trials gated on 2024-25 only: 11 (H1, H3 x2, H4, H4+H1, H4+H1+H3, H5, H6, H6b,
  H7, H9) + H2 (36-setting grid) + H8 (data check). Their gbm runs also print 2026 test log
  loss, which was not used for decisions.
- Looks at 2026 MARKET results: about 80 so far (the ~50 before this review, plus: CLV /
  breakdown / blend / 8 integrity rules on gbmlast and gbmlastN, sum-to-1 blends x2, 3 kept-
  set checks, Polymarket US re-cost x2, opener split). Kept features were chosen on
  2024-25, not on these looks; the strategy rule itself (thresholds, minor scope) was.

## Draft and ban variables. Hypotheses written BEFORE testing (2026-12-21)

Data: Oracle's Elixir team rows carry ban1-5 (bans made BY that team) and player rows the
champion played. All player states use games strictly before the one predicted; for
series first games they are computed for the assumed lineup (previous or roster-adjusted),
same honest setup and gate as part B (2024-25 walk-forward series log loss and ECE).

- **H10 Ban absorption.** A player's "top champions" (top 3 by recency-weighted picks)
  draw enemy bans; the recency-weighted average number of enemy bans per game spent on
  them, summed over the team, measures how much the opponent must respect the team in
  draft. Teams that absorb more bans are stronger than their form says.
- **H11 Ban resilience.** Players whose results (win vs expectation, gold diff at 15) hold
  up when their top 2 champions are banned are worth more; the shrunk difference between
  banned-out and available games adds information.
- **H12 Meta-weighted Fearless pool depth.** The number of distinct champions a player has
  played well recently, each weighted by its strength on the current patch, matters more
  in games 3-5 of Fearless series than raw pool depth (H7, no gain).
- Overlap check for H10-H12: correlation with the existing player-form and champion-pool
  variables, and the paired gain over the adopted model.
- **H13 Post-draft game model.** After the draft, per-map win probability improves on the
  pre-draft probability by adding each player's proficiency on the champion actually
  picked (games on it, recent results on it, its patch strength) and whether a player was
  banned off his best champion.
- **H14 Draft-window pricing.** Kalshi KXLOLMAP prices move in the minutes after a draft
  locks; the post-draft model beats the last price before the game starts.
- Data check (done): Kalshi serves 1-minute candles (`period_interval=1`) and trade lists
  for KXLOLMAP, archived and recent markets alike; backfill started
  (`market_history kalshi-minute`).

### Draft and ban results (2024-25 gate, paired vs the adopted model trpr, honest lineups)
Overlap with existing variables (2024+ games; R^2 of the new variable on 10 existing
player-form / pool variables): absorb 0.13, resilience 0.03-0.06, meta depth 0.80 (corr
0.85 with player win rate; the meta weighting barely changes it: corr 1.00 with the
unweighted count).
| variable | series d log loss, roster (t) | previous lineup (t) | games 2+ | decision |
|---|---|---|---|---|
| H10 ban absorption | +0.00009 (0.5) | +0.00008 (0.4) | -0.00008 | dropped |
| H11 ban resilience | +0.00053 (2.6, worse) | +0.00051 (2.5) | +0.00024 | dropped |
| H12 meta-weighted Fearless depth | -0.00010 (-0.5) | -0.00009 (-0.5) | games 3-5: +0.00015 (0.0004) | dropped |
Absorption is mostly new information but does not predict; resilience is noise that hurts;
meta depth is a disguised player-quality measure the model already has.

### H13 post-draft game model (`lolbot.draft postmodel`, monthly walk-forward logistic on
logit(pre-draft p, actual lineup) + draft diffs; 18,105 games 2024-25, 9,992 in 2026)
| added to pre-draft p | 2024-25 d log loss (t) | ECE | 2026 d (t) |
|---|---|---|---|
| games on the champion picked | -0.00005 (-0.3) | 0.0096 | -0.00006 |
| win rate on the champion picked | -0.00008 (-0.5) | 0.0116 | +0.00020 |
| champion strength on this patch | **-0.00129 (-4.0)** | 0.0094 | **-0.00166 (-3.2)** |
| players on a top-3 champion | +0.00015 | 0.0092 | +0.00005 |
| player's best champion banned | +0.00004 | 0.0089 | +0.00003 |
| all together | -0.00145 (-3.6) | 0.0126 (worse) | -0.00163 |
Keep only champion patch strength (all-together does not beat it and calibrates worse).
Player proficiency on the picked champion adds nothing beyond the pre-draft pool features.
The post-draft gain is small: log loss 0.6068 -> 0.6056 per game.

### H14 draft-window pricing (`lolbot.draft_window`, Kalshi KXLOLMAP 1-minute candles, 2026)
Backfill complete: 645,210 1-minute candles for 9,846 map markets; 3,778 maps with prices
15 min before and 1 min before the OE game start (t0).
- Prices do move in the draft: mean |move| t0-15 -> t0-1 is 0.020 vs 0.011 in a quiet
  window (t0-45 -> t0-30); t0-1 -> t0+3 is 0.035.
- Map-level log loss: price at lock 0.6078, price at t0-15 0.6092, post-draft model 0.6178,
  pre-draft model 0.6198. The market at lock beats the model by 0.010 per map.
- The model still has information: it predicts the move across the draft (coef 0.022, t 3.7)
  and after lock (logit(mid t0+3) ~ 0.948 lock + 0.058 model, t 7.9). Walk-forward blend
  (monthly logistic, coefs about 0.74 price + 0.31 model): log loss 0.6007 vs lock 0.6015.
- Taker at the lock ask, fee included, one bet per map, series-clustered bootstrap 95% CI:
| edge source | >=0.02 | >=0.04 | >=0.06 | >=0.08 |
|---|---|---|---|---|
| post-draft model | +0.1% [-4.1, +4.2] (1780) | +1.4% [-3.8, +6.2] | +2.8% [-3.4, +8.7] | +5.1% [-2.5, +12.7] (690) |
| pre-draft model | -3.1% [-7.4, +1.1] | -0.6% | +3.0% | +3.9% [-3.6, +11.1] |
| walk-forward blend | +7.3% [-0.2, +15.4] (526) | +7.8% [-5.2, +19.9] (263) | +5.2% (137) | +7.8% (69) |
  Model-edge ROI comes from the first half of 2026 (H1 +6.5 to +11.3%, H2 about 0%).
**Decision: H14 not adopted.** No threshold is significant; the draft adds little over the
pre-draft model for betting (same ROI pattern). The blend at 2c is the only candidate worth
paper-tracking. Trial count: +12 market looks (3 edge sources x 4 thresholds), about 92 in all.

### Kalshi games total with the honest adopted model (`ext_backtest --model trprroster`, 2026-12-21)
`series_shape --model trprroster`: Bo3 a 0.995 kappa 7.5, Bo5 a 0.843 kappa 7.5; 2026 decider
35.2% pred vs 35.1% actual (Bo3), 25.8% vs 24.4% (Bo5).
| lead | n | market ll | model ll | rolling taker | 1st/2nd-half blend |
|---|---|---|---|---|---|
| at start | 2,047 | 0.6477 | 0.6393 | +4.3% [-3.6, +12.3] (236) | +6.2% [-8.6, +21.4] (109) |
| 6h | 1,992 | 0.6435 | 0.6385 | +0.3% [-7.8, +8.2] (257) | +3.8% [-12.4, +19.7] (102) |
Same picture as with gbm (actual lineups): the model forecasts totals better than the market,
but wide spreads eat it; no taker rule is reliable. Trial count +4 looks.

### Polymarket series-shape, per-game and prop markets (`ext_backtest --model trprroster`, 2026-12-21)
Backfill complete (41,990 ext markets, 383,851 price points). Settlement agrees with OE on
99.6-100% of linked markets. Props models (fb, kills) are monthly walk-forward.

**Leak found and fixed:** prop/per-game history mostly comes in 3h buckets (resolution
300s: 164k points, 1800s: 79k, 10800s: 139k). The game-2+ guard checked the bucket END
against the previous game's end, so a 3h bucket could carry a price set before the previous
result the model already knows (game-2+ per-game winners showed +81%). The guard now
requires the bucket START after the previous game ended; this drops almost all game-2+ rows
(per-game winners kept: game 1 1,603, games 2-4: 51).

| venue | n | market ll | model ll | rolling ROI (90% CI), bets |
|---|---|---|---|---|
| poly_total | 1,546 | 0.6365 | 0.6429 | +10.7% [-1.8, +22.3] (104) |
| poly_handicap | 1,395 | 0.6313 | 0.6548 | +28.4% [+7.9, +49.2] (78) |
| poly_game (game 1 mostly) | 1,620 | 0.6058 | 0.6115 | +35.0% [+18.4, +50.7] (80) |
| poly_fb | 492 | 0.6998 | 0.6948 | +21.1% [-2.2, +44.6] (68) |
| poly_kills | 614 | 0.6815 | 0.6783 | +24.2% [+2.2, +45.9] (72) |

**Not credible as is.** The market is the better forecaster on totals, handicaps and
per-game winners, yet high-threshold bets show large ROI: the signature of prices that
were not executable. Polymarket's price history is a mid or last-trade series in 3h
buckets with an assumed 1c cost; thin prop books likely had much wider asks. Price-age
check (edge >= 0.10, one bet per unit): per-game winners +8.6% with price age <= 1h (85)
vs +19.1% older (340); handicap +25.0% (76) vs +13.2%; kills +52.9% (19) vs +31.4%.
Fresh samples are small. Also still subject to the Tradability caveat (international
Polymarket). **Decision: nothing adopted.** The next step needs real order-book snapshots of
these markets (`price_logger --include-props` on a schedule) before any of this counts.
Trial count: +5 venues x 3 rules = 15 looks, about 111 in all.

## Part C (2026-12-21, after second review). Hypotheses written BEFORE testing

Same gate as part B: honest roster-adjusted lineups, 2024-25 walk-forward series log loss
AND ECE improve (paired vs the adopted `trpr` / `trprroster`), and Kalshi CLV on 2026 does
not get worse. Section A checks (edge decay, executable CLV, integrity, rule sensitivity,
playoffs) are diagnostics only: no rule or threshold is chosen from them.

- **H15 Roster-overlap decay.** Team-form features (exponentially weighted team stats)
  describe the roster that produced them. Shrinking each team-form difference toward the
  league mean by (1 - overlap/5), with overlap = players of the assumed lineup who played
  the team's last game(s) that built the form, improves predictions, most of all on season
  openers (first 28 days of leagues starting in Jan-Feb). Scored on the opener slices of
  2024 and 2025 (gate) and reported on 2026 openers, also against the Kalshi price there.
  If the model then beats the market on 2026 openers, report whether the opener guard can
  be loosened (decision left to the user).
- **H16 Rotation risk.** Late substitutions follow team habits. For each team and role, the
  probability that each candidate player starts is estimated from the team's recent history
  (recency-weighted share of starts among players on the team in the last N games). The
  series first-game prediction becomes the probability-weighted mix over the most likely
  lineups instead of the previous (or roster-adjusted) lineup alone.
- **H17 League-strength scale.** A cross-region league offset fitted on international
  games (worlds, MSI, EWC, FST and other cross-league events) by a rating model with a
  per-league term, applied to players who move league in their first games after the move,
  removes the +2-point residual that movers showed (H3) and improves the gate, which the
  crude per-tier movers flag did not.
- **H18 Market efficiency by league (blend variable).** Kalshi's error relative to the model
  differs by league in a way that is stable over time. A rolling, shrunk per-league
  estimate of (market log loss - model log loss), from earlier months only, used as an
  interaction in the blend (weight on the model rises where the market has been weaker),
  improves out-of-sample blend log loss and CLV. No hand-picked league filter.
- **Lineup speed (research, no variable).** Public, keyless sources that publish starting
  lineups before matches, and how early, per league.

### Part C, section A results (`lolbot.checks all`, adopted `trprroster`, Kalshi, 6h; diagnostics only)
**A1 Edge decay (yes, it shrinks).**
| quarter | rolling bets | ROI [90% CI] | mean CLV (t) | series ll model - market (SE), all series |
|---|---|---|---|---|
| Q1 | - (rolling starts in April) | | | +0.0137 (0.0138), n 457 |
| Q2 | 104 | +16.5% [+4.0, +28.7] | +2.11c (3.1) | +0.0058 (0.0085), n 886 |
| Q3 | 176 | +4.0% [-4.6, +12.7] | +1.33c (1.9) | +0.0121 (0.0088), n 1,146 |
| Q4 (Oct-Nov) | 7 | +2.6% | +0.79c (0.9) | +0.0917 (0.0337), n 123 |
At 6h the model is less accurate than the market in every quarter (the edge is in the
blend, not the model alone); minor leagues were the model's best tier in Q2 (-0.006) and
turned worse in Q3 (+0.013) and Q4 (+0.132, offseason events). **Most recent full quarter
(Q3): +4.0% [-4.6, +12.7], CLV t 1.9. Realistic January estimate: about 0 to +4%**, not +8%.

**A2 CLV against executable prices.** 287 bets; entry spread+fee averages 2.9c, an exit at
the closing bid costs another 3.0c.
| | CLV vs entry mid (t) | close mid - our all-in cost | sell at close bid, net of fee (t) | share > 0 |
|---|---|---|---|---|
| all | +1.60c (3.2) | -1.34c | -4.34c (-8.4) | 11% |
| favourites (178) | +1.25c (2.2) | -1.59c | -4.51c | 9% |
| underdogs (109) | +2.17c (2.4) | -0.93c | -4.06c | 14% |
| major (37) / minor (250) | +1.64c / +1.60c | -0.84c / -1.42c | -3.43c / -4.47c | 3% / 12% |
Price buckets: CLV is largest at 35-50c (+3.0c; close - cost -0.2c) and smallest under
20c and over 65c. **CLV-implied ROI** (EV if the closing mid were the true probability):
-2.3% (Q2 -1.7%, Q3 -2.6%), vs +8.3% realised. The price moves our way by about half of
what we pay to enter, so the bet only pays if the model knows something the CLOSE does not:
on all 2,611 Kalshi series, won ~ logit(close) + logit(model) gives model coef 0.26
(t 3.6; minor 0.30, t 3.3; major 0.18, t 1.6). On the 287 bets alone t 1.0. Holding to
settlement is required; there is no exit edge.

**A3 Integrity.** Diagnostic (uses future prices): minor-league bets whose price fell >= 5c
by 1h before start: 13 bets, -43.9%; the rest +10.6% (273). Usable rules: (a) wait and
recheck at 1h, buy at the 1h ask, skip >=5c moves against: +7.0% (273) vs +5.9% buying all
at 1h, both below betting at 6h (+8.3%); (b) bet at 6h and SELL at the 1h bid when a
minor-league price moved >= 5c against: 13 exits, ROI +8.0% [+0.9, +15.4] vs +8.3% holding
(exiting realises -51% on those bets vs -44% held, because of the exit spread and fee).
Neither helps. The late moves are information (likely lineups/news) we cannot act on in time.

**A4 Rule sensitivity** (blend refitted monthly on earlier months, fixed rule, Apr-Nov):
| min edge | minor | all leagues | major |
|---|---|---|---|
| 0.02 | +6.3% (316) | +4.0% (502) | +0.2% (186) |
| 0.04 | +10.6% (143) | +7.5% (232) | +2.7% (89) |
| 0.05 | +8.8% (102) | +3.4% (167) | -5.0% (65) |
| **0.06** | **+9.0% [-9.7, +28.8] (74)** | +0.4% (114) | -15.4% (40) |
| 0.07 | +15.8% (54) | +5.5% (83) | -13.9% (29) |
| 0.08 | +9.3% (39) | +1.2% (62) | -12.5% (23) |
| 0.10 | +13.3% (27) | +24.4% (38) | +51.8% (11) |
The minor-league scope is positive at every threshold (+6 to +16%), but no 90% CI excludes
zero, and "all leagues" at the same threshold is about 0. The current rule makes only 74
bets in 8 months; without its best month +0.75u, **without its best two months -0.30u**,
without its best league +0.80u (from +3.14u). Fragile: the sign rests on one or two months.

**A5 Playoffs and Bo5.** OE `playoffs` is a model input but barely matters (rank 48 of 49
by gain; flipping it on 2026 playoff openers moves p by 0.0008 on average, max 0.0034).
Kalshi rows at 6h (series log loss market / model): regular Bo3 0.536 / 0.552 (1,425),
**regular Bo5 0.566 / 0.607 (247; model much worse)**, playoff Bo3 0.627 / 0.596 (79),
playoff Bo5 0.581 / 0.579 (312). Rolling bets: playoffs 24 bets (+12% Bo5, +36% Bo3),
regular Bo5 15 bets (-3%). Too few bets to act on; the weak spot is regular-season Bo5
(mostly LCK/LPL-style formats and minor-league finals tagged non-playoff by OE).
Live: `live.picks` now sets the flag from the market's league text or the Leaguepedia
schedule (`is_playoff_stage`; matches OE's flag on 92.6% of 4,041 matched series since
Dec 2025, misses mostly OE's own inconsistencies, e.g. LJL weekly series flagged playoffs,
EMEA Masters knockouts not). Replay `--simulate 2026-08-14` runs clean.
Trial count: +about 40 diagnostic looks (A1-A5), about 150 in all. None chose a rule.

### H15 roster-overlap decay (`extra_features formdecay`, `gbm --name trfd --alt last --alt roster --extra patch --extra formdecay`)
Form overlap = sum over the lineup of each player's recency-weighted share (halflife 8
games, as team form) of the team's previous games; the 22 team-form differences are
rebuilt with each side shrunk toward a running league mean by overlap/5, and the overlap
difference is added as an input. Assumed lineups (previous / roster-adjusted) for series
first games. Paired vs `trpr` on 2024-25 (11,010 series):
| lineups | series log loss | diff (SE, t) | ECE (base) | games 2+ |
|---|---|---|---|---|
| roster | 0.5722 | +0.00117 (0.00033, t +3.5) | 0.0214 (0.0210) | +0.00005 |
| previous | 0.5757 | +0.00099 (0.00032, t +3.1) | 0.0218 (0.0216) | +0.00005 |
Season openers (roster lineups; diff vs trprroster): 2024 +0.0021 (0.0012, n 1,018),
2025 -0.0000 (0.0015, n 797), 2026 +0.0004 (0.0013, n 829); rest of season +0.0008 to
+0.0015. **Dropped**, openers included, so the season-opener guard stays. Reading: team form
is not only the players' (org, coaching, style persist), and the player-form features already
carry who moved; shrinking throws away information.

### Lineup speed (web research, 2026-12-21; to verify by logging in January)
- LCK: lineups "not typically confirmed until about 1 hour before" (fantasy-sports site
  observation, rotogrinders); teams sometimes announce changes hours ahead via statements
  (T1 2025). Inven Global reports announced starters per match.
- LPL: media lineup posts (17173, from the official announcement) appear on match day
  around 10:00 China time for 17:00 / 19:00 matches, i.e. about 7-9h before start: earlier
  than our 6h bet. This is the most promising early source.
- LEC / LCS: no documented timing found; official X accounts post lineups, but X has no
  keyless API.
- lolesports.com (Riot's esports API) needs a shared x-api-key header, so it is out under
  the no-key rule. Rotowire has a public "expected and starting lineups" page for LPL/LCK/
  LEC/LCS; whether automated reading is allowed has to be checked before use.
- Leaguepedia publishes lineups only after games (ScoreboardPlayers); no pre-match field.
- Plan (no code yet): in January, log when lineups first appear (17173 / LPL posts,
  Rotowire) against the Kalshi price path, before building anything on them.
Sources: rotogrinders.com LCK lineups article; invenglobal.com/articles/21528;
news.17173.com 2026 LPL lineup posts; sheepesports.com (T1 Smash start); rotowire.com/esports.

### H18 market efficiency by league (`lolbot.mkt_eff`, Kalshi 6h, adopted model)
e_L = shrunk (K = 200 series) mean of (market - model) series log loss in league L over
earlier months only (history from Oct 2025); used as interactions with logit(market) and
logit(model) in the no-intercept blend, refitted monthly on earlier months.
- Stability: 10 leagues with >= 40 series in both halves of 2026; corr(H1, H2) of the
  per-league difference +0.15. The market beats the model in most leagues in both halves
  (LCK -0.029/-0.039, LEC -0.025/-0.028, EM -0.030/-0.014); the model's best leagues flip
  (PRM +0.022 -> -0.033, LFL +0.005 -> -0.022). Not stable.
- Out of sample, 2,155 series: base blend 0.5515 (ECE 0.0349) vs with league efficiency
  0.5517 (0.0350). Rolling bets: 287 bets +8.3% [+1.1, +15.8], CLV t 3.20 vs 293 bets
  +8.4% [+1.3, +15.1], CLV t 3.23.
**Dropped.** The per-league signal is mostly noise at this sample size.

### H16 rotation risk (`lolbot.rotation`, `gbm --name trrot --alt roster --alt rot_<side>_<role> x10 --extra patch`, `rotation mix`)
Diagnostic (series first games, team-role rows): the roster-adjusted starter is right
94.3% of the time per role; an alternative with recent starts (last 30 days) exists for
10.0% of rows. q = share_b / (share_a + share_b) is informative but overstated (2024-25:
q > 0.5 -> b starts 18.4%, q 0.2-0.3 -> 8.2%; 2026: 25.1% / 7.2%), and 3.7-4.3% of starters
change where no alternative exists (players with no recent start for the team). q was
calibrated on 2020-23 only: P(b starts) = sigmoid(-2.87 + 2.21 q). Mixture over the
roster lineup and the 10 single-role swaps (independent, renormalised): 20,201 first
games with a weight, mean weight off the roster lineup 0.24.
| 2024-25, paired vs trprroster | series log loss | diff (SE, t) | ECE |
|---|---|---|---|
| trrotroster (sanity, must equal) | 0.5710 | 0.0 | 0.0210 |
| **H16 mixture (`trrotmix`)** | 0.5707 | -0.00038 (0.00016, t -2.5) | 0.0209 |
| control: same mixture, p_alt shuffled within year x side x role | 0.5707 | -0.00032 (0.00015, t -2.0) | 0.0210 |
The control keeps the amount of mixing and breaks who rotates: it recovers 85% of the
gain. The rotation information itself is worth about -0.00006. **Not adopted**: the gain is
generic softening of first-game predictions, which the market blend already provides.
(No 2026 market look was taken.)

### H17 league-strength scale (`extra_features xfer`, `gbm --name trxf --alt last --alt roster --extra patch --extra xfer`)
Monthly ridge-logistic league offsets from earlier international games (rating gap,
side, tier and league terms; halflife 730 days). Latest offsets (logit, vs mean): LCK
+1.55, LPL +1.42, LCKC +1.37, LDL +0.78, LEC +0.60, LCS +0.53 ... CBLOL -0.16, LLA
-0.29, LJL -0.62. Feature: sum over movers in their first 20 games of (origin - new
league offset) x fade, blue - red.
| 2024-25, paired vs trpr | series log loss | diff (SE, t) | ECE (base 0.0210 / 0.0216) | games 2+ |
|---|---|---|---|---|
| roster | 0.5704 | -0.00060 (0.00030, t -2.0) | 0.0212 (worse) | -0.00017 (0.00032) |
| previous | 0.5743 | -0.00045 (0.00029, t -1.5) | 0.0217 (worse) | |
**Dropped by the gate** (log loss improves, ECE does not). Closest to useful of part C; a
calibrated variant (e.g. the offset entering the hybrid rating instead of the GBM) is a
candidate new hypothesis, not tested.

### Part C summary and trial count
Kept: nothing. Live change: playoffs flag. Dropped: H15, H16 (control), H17 (ECE), H18.
Gate trials: 4 (+1 control). 2026 market looks: about 45 (section A ~40, H18 ~4). Total
looks at 2026 market results about 155.

## Part D (2026-12-21): Polymarket US, automated data, LPL announced lineups

User decisions this round:
- Polymarket US is available to the user and is a tradable research venue.
- Rule change: logins the user sets up are allowed for read-only data access only.
- Price logger approved, starting 2027-01-02.

### Polymarket US: what it lists and its API
- Public keyless gateway `gateway.polymarket.us`. LoL is league `lol` (sport `esports`,
  series 33). There are 1,845 events from 2026-04-15 to 2026-11-14 with 1,873 match-winner
  markets (`esports_match_winner` 1,595, `moneyline` 278) and 98 futures. No props or
  per-game markets were seen.
- Price history: `/v1/price-history?symbol=<slug>&fidelity=1` with a start/end window of at
  most 24 h gives about 1-minute points for settled markets. `INTERVAL_ALL` returns only
  daily points for old markets.
- `longPrice` = YES display price, normally the best ask. `shortPrice` = NO display price,
  normally 1 − best bid. Both are buy prices before fees, so unlike international
  Polymarket (mid/last-trade buckets) this history is executable.
- Fee: taker θ·p·(1−p), θ 0.11 for app users below $10k a month (0.0695 for API takers).
  Makers pay nothing.
- Backfill: `lolbot.polyus fetch` takes the windows [−48 h, −24 h] and [−24 h, +2 h] around
  each listed start, plus the settlement.

### Pre-match lineup sources (checked 2026-12-21): none usable
- lpl.qq.com: the public schedule/score JSON (`LOL_MATCH2_MATCH_HOMEPAGE_BMATCH_LIST_*.js`,
  `searchBMatchInfo`) has no lineup field. The official news feed (wmp tag 2083) has no
  lineup posts. Lineups are published as Weibo images and in media reposts (17173, Sina).
  The 17173 terms page could not be read, and robots.txt disallows `/qqhcs/`.
- Rotowire (LPL, LCK, LEC, LCS expected/starting lineups): Terms of Use Art. VI forbid
  automated access without written consent. Excluded.
- lolesports API: needs x-api-key. Excluded.
- Leaguepedia: lineups only after games.
- Naver / lck.co.kr / LEC / LCS / LTA / LCP / ERLs: nothing found.

### LPL announced-lineup test (upper bound)
Hypothesis (written before running): if the LPL lineup announced 7–9 h before a match were
known at the 6 h bet, LPL bets would improve. Upper bound: honest `trprroster`
predictions, except LPL series use `trpr` (actual lineups), as if every announcement were
right. Model `trlpl`.
- Series log loss, actual minus honest lineups, LPL: 2024 −0.0060 (se 0.0051), 2025
  −0.0021 (0.0026), 2026 +0.0071 (0.0128). All leagues: −0.0066 / −0.0085 / −0.0133. LPL
  lineups are predictable from the last game and roster moves; knowing them adds about
  nothing.
- Kalshi 6 h, LPL rows (243 series): market 0.6175, honest 0.6246, announced 0.6318.
  Rolling strategy (all leagues): +8.3% (287 bets) honest vs +8.1% (289) announced.
  LPL-only bets with a monthly refitted blend: edge ≥ 3c 25 bets +18.5% (honest) vs 27 bets
  +13.9% (announced).
- Where knowing the lineup pays (2024–26, sum of log-loss gain): KeSPA Cup, LAS, LPLOL,
  NEXO, EBL, LRS, AL, LJL, Hitpoint Challengers, LCP. These ten account for 56% of the total
  gain. They are minor and regional leagues, and none has a usable pre-match source.
- **Conclusion:** an LPL lineup feed is not worth building. The lineup edge sits in minor
  leagues and the KeSPA Cup, where no lineup source exists.

### Polymarket US backtest (adopted `trprroster`, real asks + taker fee 0.11·p·(1−p))
- Backfill: 1,873 markets, 4.93M one-minute points. Quotes with yes_ask + no_ask − 1 above
  0.15 are dropped as empty books (about 10% of points). The median spread is 1c.
- Matching: 89.4% of markets matched to OE series; settlement agrees with OE 99.9% (n 1,663).
- Accuracy, model alone vs market (Polymarket US rows): at the start 0.5761 vs 0.5496 (1,639
  series); 6 h 0.5751 vs 0.5571 (1,537). The market is the better forecaster, as on Kalshi.
- Rolling monthly strategy (choices from earlier months only; needs 3 months, so bets run
  Jul–Oct only):

| lead | Kalshi | Polymarket US |
|---|---|---|
| 0 h | 326 bets +6.9% [+1.0, +12.5] | 235 bets +11.7% [+3.5, +19.3] |
| 6 h | 287 bets +8.3% [+1.1, +15.8] | 213 bets +12.6% [+4.3, +20.7] |
| 12 h | 235 bets +13.6% [+5.5, +21.5] | 213 bets +9.7% [+2.5, +17.5] |
| 24 h | 369 bets +0.9% | 143 bets +9.9% [−1.6, +21.1] |

- 6 h Polymarket US details:
  - By month: Jul 169 bets +7.7%; Aug 26 bets +43.7%; Sep 17 bets +43.5%; Oct 1 bet. Units
    +15.9; without the best month +7.7; without the best two +2.8.
  - CLV vs mid +2.64c (t 4.2, 59% > 0). Selling at the closing bid net of fee −2.78c (21% > 0).
    The close mid is about equal to our all-in cost (−0.04c), so CLV-implied ROI is +1.0%
    (Kalshi −2.3%).
  - Entry cost minus mid: 2.7c on Polymarket US vs 3.9c on Kalshi.
- Frozen rule (minor, edge ≥ 6c) applied unchanged, blend refitted monthly, Jun–Nov: 94 bets
  +35.5% [+17.8, +53.0]. Minor at 3/4/5/8c: +19 / +26 / +34 / +42%. On Kalshi over the same
  Jul–Oct months the same rule gives 63 bets +8.1%.
- Why the difference: on the 52 series both venues bet (minor, ≥ 6c), returns are equal
  (Kalshi +10.8%, Polymarket US +11.4%). The excess is 41 bets only Polymarket US
  triggered, at +65%. 29 of them had a Kalshi quote; in 93% of those our side was cheaper on
  Polymarket US than on Kalshi (mean gap 4.4c).
- Quote checks:
  - Polymarket US mids track Kalshi (mean |gap| 1.1c, corr 0.994; 1,479 series).
  - Spread at bet time: median 1c, p90 1c.
  - 31% of bet quotes did not move in the 6 h before the bet. Those bets made −7.4% (65);
    bets on quotes that moved made +21.9% (148).
- Model-free cross-venue rule (buy on Polymarket US when ask + fee ≤ Kalshi mid − x): 6 h
  +12.2% (102 bets) to +22.6% (56), CIs include 0; 12 h −7% to −28%. On its own it is not
  an edge.
- **Reading:** Polymarket US prices are executable, tighter than Kalshi and slightly
  softer, especially for minor leagues. The same model signal earns more there, partly
  from occasional gaps to Kalshi. The weak points: 4 months; quote size unknown (the
  history has no depth); 31% of quotes were static. **Not adopted as a strategy change**
  until the price logger's depth snapshots (from 2027-01-02) show the asks have size. It is a
  candidate second venue for paper trading.

### Leaguepedia bridge validation (paired: fresh OE vs OE 3 days stale vs stale + bridge)
- July 4–21 (199 series, maps from June only): too small to see anything; stale vs fresh
  was −0.0053 (se 0.0090). Teams mapped 61%, players 56%. Name fallbacks (normalized
  team name, player name within team) then raised this to 92% / 85%.
- Aug 1 – Sep 30, 1,016 series. Maps came from games before Jul 29 (only June–July
  scoreboards were fetched then). The bridge supplied 6,866 of 7,690 missing OE games.
  - fresh 0.5788; stale +0.0161 (se 0.0060); bridge +0.0122 (se 0.0046). Bridge vs stale
    −0.0038 (se 0.0055), so 24% of the staleness cost is recovered.
  - On the 322 series where staleness moves p by more than 2 points: stale +0.0497, bridge
    +0.0355. The mean |p − p_fresh| falls from 0.086 to 0.046.
  - The gap to fresh p closed, by league: LCK 90%, LCS 88%, CBLOL 82%, LEC 80%, CD 80%,
    LCKC 79%, LFL 76%, LES 64%, NL 60%, ROL 57%, LPL 53%, NACL 51%, AL 51%.
  - Near 0% or negative where the competition was not in the June–July maps or names
    mis-mapped: LAS, HC, HM, RL, WSCI, LIT (−24%), EBL (−63%), LPLOL.
  - Reading: the bridge works where identities map. The failures come from coverage, not
    from Leaguepedia's missing stats (gold/XP/CS diffs).
- Next: rerun with maps from all of Jan–Jul (as live use will have), queued for when the
  2026 backfill completes.

## Part E (2026-12-21, after third review). Hypotheses written BEFORE testing

Same gating as before. Model variables: 2024-25 walk-forward series log loss AND ECE must
improve with honest lineups, and 2026 Kalshi CLV must not get worse. Venue/execution rules
are tested once on the stated window; no thresholds are tuned on it (fixed in advance below).

- **H19 Best execution across venues.** For each bet the adopted rule wants (rolling blend,
  6 h, and the frozen rule minor/≥6c), buying the side on whichever of Kalshi and Polymarket
  US is cheaper after fees raises return per bet versus Kalshi alone and versus Polymarket
  US alone, on Jul–Oct 2026 where both venues have prices. Fees: Kalshi's verified series
  fee; Polymarket US API taker θ 0.0695 (and app θ 0.11 as a sensitivity). The edge
  threshold is applied per venue to that venue's all-in cost; the bet is placed where the
  edge is largest. Fixed in advance: lead 6 h, same blend and min-edge as the frozen rule.
- **H20 Cross-venue arbitrage.** Moments exist where Kalshi YES ask + Polymarket US NO ask
  (or the reverse) plus both taker fees is below $1. Reported, not tuned: how often (share of
  matched series with at least one such minute; minutes per series), size (cents per $1
  pair), duration (consecutive minutes), and when (hours before start), using Kalshi
  1-minute candles for KXLOLGAME and Polymarket US 1-minute asks. A pair counts only if both
  quotes changed in the previous 6 h (no static books) and the Polymarket US spread ≤ 15c.
  Plus a written comparison of the two venues' settlement rules (forfeits, rescheduling,
  remakes, walkovers, roster disqualification) and how often the same series settled
  differently in 2026.
- **H21 Polymarket US props.** Research only: list every LoL market type Polymarket US
  offers. If any prop or games-total market has history, rerun the matching backtests
  (kills model first) with real asks and the real fee.
- **H22 Stand-in rows without early-game diffs.** Leaguepedia stand-in rows have no
  gold/XP/CS differences at 10/15 minutes. In the current code these are NaN and the
  exponentially weighted form ignores NaN, so stand-in games leave those features at their
  last OE value while win rate, KDA etc. update. Hypothesis: this mixes fresh and stale
  stats in a way the model never saw in training, and a variant that makes training match
  — (a) a model trained with the early-diff features of the most recent k games randomly
  masked (k drawn like the stand-in gap), or (b) for series with stand-in games, recompute
  every team/player form stat from the same games (i.e. drop stand-in games from the
  early-diff stats only, which is what happens now) versus (c) dropping the early-diff
  features entirely for those series by using a model trained without them — recovers more
  of the staleness cost than the current bridge. Scored on the paired Aug–Sep 2026 bridge
  validation (fresh vs stale vs bridge vs bridge-variant), overall and for minor leagues.
  Note the gate for this one is the validation set itself (the bridge only affects
  predictions when OE is stale), reported with standard errors; it changes no model used
  on fresh data.
- **H23 Regular-season Bo5.** The model is worse than the market on regular-season Bo5
  (0.607 vs 0.566). Diagnose first (which leagues; whether the series calibration's Bo5 fit
  comes mostly from playoffs; series-shape kappa by stage; game-level vs series-level
  error). Candidate fix written now: fit the Bo5 series calibration and the series-shape
  kappa separately for regular season and playoffs. Gate as usual on 2024-25 (Bo5 slice and
  all series), then report 2026 vs the market. **Until fixed, regular-season Bo5 is
  excluded from live picks.**
- **Fee check.** Polymarket US docs (docs.polymarket.us/fees, read 2026-12-21): "A flat
  taker fee coefficient of 0.0695 applies to all API taker trades, with no minimum volume
  requirement." App/web θ by 30-day taker volume: 0.11 (< $10k), 0.10, 0.09, 0.0695
  (≥ $250k). New accounts pay 0.0695 for their first 7 days. A 70% API taker rebate runs
  only to 2026-12-31 (ignored). Makers pay nothing on straights. Fees rounded to the cent
  (banker's rounding) per fill. So API takers pay θ 0.0695, not 0.11; backtests are rerun
  with both.

### Fee check result: Polymarket US API vs app (docs.polymarket.us/fees, 2026-12-21)
- API takers pay θ 0.0695 flat; app users pay 0.11 below $10k 30-day volume. Every LoL
  market's own `feeCoefficient` field says 0.11, which is the app rate. Fees are rounded to
  the cent per fill.
- The rolling backtest at the API fee (`backtest --model trprroster --polyus-theta 0.0695`).
  Kalshi is unchanged. Polymarket US by lead:
  - 0 h: 298 bets +9.8% [+2.4, +16.5]. At the app fee: 235 bets +11.7%.
  - 6 h: 264 bets +12.3% [+4.7, +20.0]. App fee: 213 bets +12.6%.
  - 12 h: 162 bets +20.9% [+10.8, +30.8]. App fee: 213 bets +9.7%.
  - 24 h: 135 bets +13.4% [+1.5, +25.4]. App fee: 143 bets +9.9%.
  - The lower fee mostly adds bets; return per bet barely moves at 0 h and 6 h. The 12 h
    figure jumps because the rolling rule picked different thresholds; it is not a fee
    effect to rely on.
- Live paper picks keep the app fee (0.11) as the conservative default. `polyus.taker_fee`
  now takes θ, and `API_TAKER_THETA` = 0.0695.

### H21 Polymarket US props: none exist
- Every LoL market on the gateway (1,845 events, Apr–Nov 2026) and the one event open
  now: `esports_match_winner` (moneyline) 1,529, `moneyline` 278, `drawable_outcome` (Bo2,
  3-way) 66, `futures` 98.
- There are no totals, handicaps, kills, first blood or per-game markets. CS2 and Dota 2
  list moneylines only too.
- So no prop or games-total backtest is possible on Polymarket US. Those markets exist
  only on international Polymarket (no order book) and Kalshi (games totals).

### H19 best execution (Kalshi vs Polymarket US, 6 h, frozen rule minor/≥6c, Jul–Oct 2026)
`scripts/research/best_exec.py`. The blend is refitted monthly per venue on earlier months.
API fee θ 0.0695. There are 1,196 series with quotes on both venues.

| Rule (series on both venues) | Bets | ROI [90% CI] | Units |
|---|---|---|---|
| Kalshi only | 63 | +8.1% [−11.5, +27.5] | +2.5 |
| Polymarket US only | 103 | +30.3% [+13.5, +47.6] | +13.7 |
| Polymarket US only, quote moved in last 6 h | 76 | +36.7% [+16.2, +56.4] | +12.6 |
| **Best execution (registered: largest edge, own blends)** | 109 | **+25.4% [+9.9, +41.7]** | +12.6 |
| Kalshi signal, cheaper venue | 127 | +19.6% [+6.7, +33.7] | +12.3 |

- Best execution picks Polymarket US for 80% of bets. By month: Jul 23 bets +19.7%, Aug 50
  +25.0%, Sep 30 +37.0%, Oct 6 +3.2%.
- At the app fee (θ 0.11): best execution 92 bets +23.6%; Polymarket US only 81 bets +28.3%.
- With the Kalshi signal, the cheaper venue saves 1.6c per bet on average.
- **Reading.** Taking the better price clearly beats Kalshi alone (+25% vs +8%), so H19
  holds against Kalshi. It does not beat Polymarket US alone: when Kalshi's blend showed
  the larger edge, those bets did worse. With one quarter of data and the depth unknown,
  the practical rule is to check both venues and buy on the cheaper one. Nothing is adopted
  until the depth logs arrive.

### H23 regular-season Bo5
`scripts/research/bo5_diag.py` and `bo5_fix.py`.
- **Counts.** Regular-season Bo5: 180 (2024), 321 (2025), 325 (2026). Playoff Bo5: 450,
  456, 436. The Bo5 calibration was fitted on 2024-25 Bo5, 64% of them playoffs.
- **Raw calibration slope** (side-neutral, 2024-25): regular Bo5 0.52, playoff Bo5 0.77,
  regular Bo3 0.86. After the shared Bo5 Platt, regular Bo5 is still overconfident (slope
  0.80, ECE 0.061 vs 0.036 for playoffs). In 2026 the slope is 0.93.
- **What "regular-season Bo5" is.** Much of it is international events, where OE's
  playoffs flag is false: MSI, Worlds, EWC, First Stand, EMEA Masters, KeSPA Cup, Asia
  events. In 2026 that is 104 of 325 series.
- **Vs Kalshi at 6 h, 2026:**
  - regular Bo5: market 0.5663, model 0.6066 (247 series);
  - playoff Bo5: 0.5809 vs 0.5788 (312, model as good);
  - international regular Bo5: 0.5525 vs 0.6107 (101);
  - domestic regular Bo5: 0.5758 vs 0.6037 (146).
- **Worst leagues:** LCS 0.517 vs 0.703 (15), EWC 0.502 vs 0.823 (7), LPLOL 0.410 vs 0.573
  (10), EM 0.442 vs 0.502 (28), KeSPA Cup (3). The model is less confident than the market
  there (mean |p − 0.5| 0.165 vs 0.22) and still less accurate. The market knows more, not
  just better calibrated.
- **Registered fix (separate regular vs playoff Bo5 Platt), cross-fitted on 2024↔2025:**
  - regular Bo5 log loss +0.0172 (se 0.0060), worse;
  - Bo5 overall +0.0047, worse;
  - all series +0.0006, worse.
  - In 2026, regular Bo5 0.6143 → 0.6153, with ECE 0.078 → 0.071.
  - **Fails the gate. Dropped.** Regular-season Bo5 is too few and too unstable from year
    to year for its own calibration. The weakness is in information (international
    strength, rosters), not calibration.
- **Live change (registered in advance).** `live picks` now never picks a regular-season
  Bo5. These rows are logged with `reg_bo5: true`. Kalshi and Polymarket US titles don't
  give the best-of, so `picks` now takes BestOf from the Leaguepedia schedule (same pair
  within 12 h), before the old default of 3.

### H20 settlement rules (both venues' public market text, 2026)
- **Kalshi KXLOLGAME** (`rules_secondary`):
  - postponed and not started within 48 h of the original time: fair market price;
  - cancelled before play: fair market price;
  - forfeit before any play: fair market price;
  - forfeit after play begins: the official result from the organizer.
- **Polymarket US** (market `description`, contract terms AEC.pdf; Bo2 3-way markets ATC.pdf):
  - no result, abandonment or cancellation with no official winner: last fair market price;
  - tie or draw (Bo2): $0.50;
  - forfeit, disqualification or concession before the match: last fair market price;
  - after it begins: the official result;
  - insufficient play: last fair price;
  - delayed or postponed beyond 2 days (some older markets say two weeks): last fair price.
- **Risks for a two-venue position:**
  1. Each venue sets its own "fair market price", so a voided match settles at two
     different prices. The pair is then not riskless.
  2. Postponement windows differ (48 h vs 2 days or two weeks). A match played 3 days late
     can be voided on Kalshi and settle on the result on Polymarket US.
  3. Polymarket US settles a drawn Bo2 at $0.50. How Kalshi handles a Bo2 draw isn't
     checked.
- **Observed 2026** (1,582 series on both venues that settled):
  - Kalshi fair-price (scalar) settlements: 1. Polymarket US non-0/1 settlements: 4 (0.50,
    0.28).
  - Of 1,578 binary on both, 1 disagreed: ROL The Bandits vs Myth Esports, 2026-07-28. OE
    and Polymarket US say The Bandits won 2–1; Kalshi settled Myth Esports YES.
  - So about 0.3% of series had a settlement mismatch between venues.

### H20 arbitrage scan (`scripts/research/arb_scan.py`; Kalshi KXLOLGAME 1-minute candles, new)
- **Data:** 2.37M one-minute Kalshi candles for 3,163 markets, from 48 h before to 2 h after
  the start of every series Polymarket US also listed. Quotes are carried forward at most
  10 minutes. There are 4.78M minutes with both quotes across 1,577 series.
- **Cost of the pair:** Kalshi YES ask on one team + Polymarket US ask on the other team.
  Fees are for 100 contracts: Kalshi rounds up per order; Polymarket US at the API θ 0.0695.
- **Registered filter** (both quotes changed in the previous 6 h):

| Pair cost below | Minutes | Series (of 1,577) | Median minutes per series |
|---|---|---|---|
| $1.00 | 9,046 | 475 (30.1%) | 5 |
| $0.99 | 4,948 | 334 (21.2%) | 3 |
| $0.98 | 3,472 | 267 (16.9%) | 3 |
| $0.95 | 2,426 | 157 (10.0%) | 5 |

- **Episodes** (consecutive minutes below $1): 1,117.
  - Duration: median 2 minutes, p90 17, max 340. 395 lasted at least 5 minutes, 60 at least 30.
  - Best profit per episode: median 1.3c, p90 11.8c per $1 pair.
  - Timing: median 13.6 h before the start (p10 0.3 h, p90 40.8 h).
  - Most frequent: EM (50 series), KeSPA Cup, NLC, LPLOL, HM, LCK, LRN, WSCI.
- **App fee (θ 0.11):** 364 series (23.1%) below $1, 237 (15.0%) below $0.98.
- **Sensitivity (not registered; both quotes changed in the last hour):** 387 series (24.5%)
  below $1, 130 (8.2%) below $0.95. Median episode 1 minute; 25 episodes of 30 minutes or more.
- **Upper bound:** if one pair per series were filled at the best moment, the total is 32
  dollars per contract pair over 7 months, before any depth limit. That is about $3,200 at
  100 contracts.
- **What the large gaps are.** Example: HM Onion Team vs NightBirds, 2026-08-11. In the three
  hours before the 14:16 start, Kalshi moved Onion Team from 51c to 7c on volume. The
  Polymarket US quote sat at 65c/36c, last changed earlier that day. The gap (28c) is one
  venue not reacting to news. The resting Polymarket US order was probably small or would
  have been pulled.
- **Caveats:**
  - Minute-close asks, not simultaneous.
  - Depth unknown; the price logger records it from 2027-01-02.
  - Settlement mismatch risk is about 0.3% of series (see the settlement rules above).
  - Fair-price settlements can differ between venues.
- **Reading.** Small crossings (≤ 2c, a minute or two) are common and are timing noise.
  Larger ones (≥ 5c, in 8–10% of series) come from one venue lagging news and are rare.
  Nothing here can be acted on until the depth snapshots show whether those quotes had
  size. When they appear, they look more like a signal (the lagging venue is wrong) than
  like arbitrage. That overlaps with H19.

### H22 stand-in rows without early-game diffs (`lp_bridge validate --start 2026-08-01 --days 61 --lag 3`)
Paired, 1,016 series, OE 3 days stale. Names are matched from all of Jan–Jul 2026 (as in
live use): teams 96.0%, players 91.7% mapped. The stand-in supplied the missing OE games.

| Variant | Log loss | ECE | vs fresh (se) | Staleness cost recovered: all / major (274) / minor (742) |
|---|---|---|---|---|
| fresh OE | 0.5788 | 0.032 | — | — |
| stale OE | 0.5948 | 0.045 | +0.0161 (0.0060) | 0% |
| **stand-in, current (diffs carried forward)** | 0.5868 | 0.041 | +0.0081 (0.0038) | **50% / 56% / 47%** |
| stand-in, model without the 14 inputs (c) | 0.5874 | 0.041 | +0.0086 (0.0039) | 46% / 74% / 34% |
| stand-in, masked-trained model, inputs blanked (a) | 0.5888 | 0.036 | +0.0100 (0.0040) | 38% / 61% / 27% |

- How the missing inputs are handled now: 14 inputs, 11.6% of the model's gain
  (gold/XP/CS diffs at 10/15/20, first blood/dragon/herald/tower/baron, control wards,
  player gold/XP/CS diffs at 15). They are NaN in stand-in rows. The exponentially weighted
  form skips NaN, so they keep the value from the team's or player's last OE game.
- Neither alternative beats the current handling overall. Without the 14 inputs it does
  better on major leagues (74% vs 56%) but worse on minor ones. The masked model is better
  calibrated (ECE 0.036) but has worse log loss. All differences are within one standard
  error. **H22 rejected: keep the current carry-forward.**
- Full-season name matching doubled the recovered share, from 24% (June–July names, same
  window) to 50%. Minor leagues are now at 47%. The earlier shortfall was name matching,
  not the missing stats.
- Remaining gap: the stand-in still costs +0.008 vs fresh OE. Part of that is the 3–4% of
  unmapped teams and 8% of unmapped players. Competitions Leaguepedia names differently
  from OE are skipped as "not covered", e.g. "2026 Season World Championship". Worth fixing
  before Worlds 2027.

## Part F (2026-12-21, after fourth review). Hypotheses written BEFORE testing

Concern: H19 sent 80% of bets to Polymarket US, and the HM example (Kalshi 51→7c while
Polymarket US sat at 65c) suggests the cheaper venue may be the one that has not seen the
news yet (adverse selection). Common setup, fixed now: Jul–Oct 2026, series with prices on
both venues, 6 h lead and the frozen rule (minor leagues, edge ≥ 6c) unless stated, Kalshi's
verified fee, Polymarket US API taker θ 0.0695 (app θ 0.11 as a sensitivity). Mids from the
1-minute data: Kalshi (bid+ask)/2 from KXLOLGAME candles, Polymarket US
(yes_ask + 1 − no_ask)/2, empty books (spread > 15c) dropped, a quote carried forward at
most 10 minutes. Nothing below is tuned on the window. Every result is a look at 2026.

- **H24 Two-venue blend.** Logistic, no intercept, on logit(model), logit(Kalshi mid) and
  logit(Polymarket US mid) at the bet time, refitted each month on earlier months (≥ 150
  series with both prices), exactly like the single-venue blends. Compared paired, on the
  same series, with the model+Kalshi and model+Polymarket US blends: series log loss and ECE
  (paired se). Returns: H19 best execution with the two-venue probability used for both
  venues' edges, vs H19 with each venue's own blend. **Pass:** log loss lower than both
  single-venue blends, ECE not worse, and best-execution ROI not lower than H19's on the
  same series. Only then does it go into the 2027 paper strategy.
- **H25 Divergence filter.** At the bet time t, for the venue and team we would buy:
  "own venue static" = that venue's mid for our team moved less than 1c from t − 60 min to
  t; "other venue moved against" = the other venue's mid for our team fell by ≥ 3c over the
  same hour. Bets with both are skipped (if either mid is missing, the bet is kept and
  counted). Re-run H19 best execution with the filter. Report flagged bets and their ROI,
  and the filtered ROI with a 90% CI. Also reported, not a rule: bets where the other venue
  moved ≥ 3c *toward* us. **Pass:** flagged bets return less than unflagged ones and the
  filtered ROI is higher than unfiltered. Sensitivity, not registered: N = 180 minutes.
- **H26 Follow the leader (no model).** On the 1-minute grid from 48 h before the OE start
  to 10 minutes before it. Trigger at minute t: one venue's mid for a team moved ≥ X = 5c
  between t − Y and t, with Y = 10 minutes; the other venue's mid for that team moved less
  than 1c over the same 10 minutes; both quotes at most 10 minutes old. Bet: buy the side
  the move points to (the team if it rose, the opponent if it fell) on the lagging venue at
  its ask one minute later (t + 1), plus taker fee, only if that all-in cost is below the
  leading venue's mid for that side at t and between 2c and 98c. Hold to settlement. One
  bet per series (the first trigger); all triggers reported too. Report: triggers, share of
  series, ROI with 90% CI, by leading venue and by move size, hours before start, and the
  lag = minutes until the lagging venue's mid closes half of the gap to the leader (capped
  at the start). Fees per contract (Kalshi rounded up to the cent, Polymarket US θ·p·(1−p)).
  **Pass (candidate for paper trading only):** ROI > 0 with the 90% CI above 0, at the API
  fee. Fixed now: X 5c, Y 10 min, 1-minute delay, hold to settlement.

Other part F items (not hypotheses): fix Leaguepedia tournament names that the stand-in
skips (e.g. "2026 Season World Championship") and check every January 2027 event on the
Leaguepedia schedule maps to an OE league; keep a running count of looks at 2026 in every
report; write the 2027 paper strategy down before the season (`docs/strategy_2027.md`).

**Look count before part F.** About 155 after part C (above). Part D's Polymarket US
backtest added about 20 (4 leads, by month, CLV, the frozen rule at 5 thresholds, the
both-venue split, the static-quote split, the model-free cross-venue rule). Part E added
about 30 (the API-fee rerun at 4 leads, H19 rules on two pools plus by month and app fee,
H20's three filters, H23's Kalshi slices). **About 205 before part F.**

### H24 two-venue blend (`scripts/research/cross_venue.py`)
1,479 series had 6 h prices on both venues; 1,231 had both 1-minute mids at the bet time;
988 of those, Jul–Oct, were scored with blends fitted on earlier months.

| Probability | Log loss | ECE | vs two-venue blend (se) |
|---|---|---|---|
| model alone | 0.5937 | 0.038 | +0.0327 (0.0076) |
| Kalshi mid alone | 0.5602 | 0.018 | −0.0008 (0.0025) |
| Polymarket US mid alone | 0.5596 | 0.025 | −0.0014 (0.0025) |
| model + Kalshi | 0.5613 | 0.034 | +0.0003 (0.0007) |
| model + Polymarket US | 0.5607 | 0.037 | −0.0003 (0.0004) |
| **model + Kalshi + Polymarket US** | 0.5610 | 0.038 | — |
| Kalshi + Polymarket US, no model | 0.5616 | 0.016 | +0.0006 (0.0024) |

- Weights on logits (all data, for reading only): model 0.17, Kalshi 0.11, Polymarket US
  0.76. With both prices present, Kalshi's price adds almost nothing to Polymarket US's.
- Returns (best execution, same 988 series): own blends 28 bets +4.5% [−23, +33]; two-venue
  blend 29 bets +3.5% [−24, +31]. App fee: −7.8% and −23.4% (21–22 bets).
- **H24 fails:** not lower than the model + Polymarket US blend, ECE worse, ROI lower.
- Noted: on series where both venues had a fresh 1-minute price at the bet time, the
  market alone beat every blend with the model in log loss (differences within 1 se).

### H25 divergence filter
H19 replicated exactly (111 bets, +23.8% [+9.0, +40.0], 77% on Polymarket US).
- Registered filter (our venue moved < 1c in 60 minutes while the other fell ≥ 3c for our
  team): **0 bets flagged.** Mids were known for 68 of the 111 bets. Not registered, at 180
  minutes: still 0. At the app fee: 0.
- Reported only: the other venue moved ≥ 3c toward us: 4 bets +33% (9 bets +24% at 180 min).
  Our own venue moved ≥ 3c against us: 4 bets +42% (10 bets −23% at 180 min).
- **H25 fails** (the filter never binds). The adverse-selection pattern in the HM example
  does not appear among the bets the model makes.

**Diagnostics (not registered; about 10 more looks): where H19's edge comes from.**

| H19 bets | Bets | ROI [90% CI] |
|---|---|---|
| both venues had a fresh 1-minute mid at the bet time | 82 | +10.1% [−8.6, +27.9] |
| Kalshi had no usable quote (empty book or none for 10+ min) | 29 | **+65.1% [+34.1, +99.1]** |
| on Polymarket US, quote changed < 1 h before | 26 | +49.2% |
| on Polymarket US, changed 1–6 h before | 35 | +30.1% |
| on Polymarket US, unchanged for 6 h or more | 24 | +4.7% |
| on Kalshi, changed < 1 h before | 20 | +13.9% |

- The extra return of best execution is not from routing to the venue that has not seen
  the news. It is concentrated in series where **Kalshi had no usable price**, and Polymarket
  US had a live quote. Those 29 bets carry 8.3 of the 12.1 units. With prices on both venues,
  the edge is about +10%, the same as Kalshi alone.
- Stale Polymarket US quotes (6 h or more unchanged) earn nothing, as in part D.
- So the useful rule, if any, is "bet the market where only one venue is pricing it", which
  is the 41-bet effect from part D, seen again. It rests on 29 bets and on quotes whose size
  is unknown. Not adopted; the depth logs decide.

### H26 follow the leader (`scripts/research/follow_leader.py`)
1,295 series with 1-minute data on both venues, Jul–Oct; X 5c, Y 10 min, 1-minute delay.
- Triggers: 1,682 in 265 series (20.5%). First trigger per series (registered): 265 bets
  **−0.6% [−9.2, +8.4]**. All triggers: 1,682 bets −6.0% [−9.6, −2.3].
- Kalshi leading: 193 bets −3.8%. Polymarket US leading: 72 bets +7.9% [−8.7, +23.9].
- By move size: 5–8c −6.3% (195), 8–15c +14.3% (58), 15c+ +18.6% (12).
- By time to start: 24–48 h −12.6% (123), 6–24 h +9.6% (90), 1–6 h +24.6% (29), < 1 h −14.0%.
- Median trigger 21.8 h before the start. Room (leader's mid minus our cost): median 3.1c.
- Lag: the lagging venue closed half the gap before the start in 76% of cases; median 71
  minutes (p25 17, p75 293).
- App fee: 247 bets −0.2%; all triggers −5.9%.
- **H26 fails.** Moves of 5c are mostly noise that the other venue rightly ignores. The
  subgroups that look positive (large moves, Polymarket US leading, 1–24 h) are post hoc,
  have CIs that include zero, and are not adopted.

### Tournament names (part F item 2)
- Cause: the stand-in learns "Leaguepedia tournament → OE league" from games both sources
  have, and the map file was rebuilt only weekly from games before a cutoff. A competition
  OE had not yet published (any yearly event in its first days, and every league whose 2026
  games came after the cutoff) was skipped. Its teams then looked stale to the live
  freshness guard, so their matches were skipped too.
- Fix (`lp_bridge.py`): a fixed table `KNOWN_LEAGUES` (48 tokens, learned from all 2026
  games: LCK CL, LIT, EBL, Rift Legends, Hitpoint Winter, Worlds, KeSPA Cup, WSCI, First
  Stand, Demacia Cup, DCGI, Americas Cup, Asian Games...). The learned map overrides it, and
  is now rebuilt daily. Two provisional 2027 page names: "First Stand: All In" → FST,
  "LJL Elite" → LJL.
- New check: `python -m lolbot.lp_bridge names --since 2027-01-01 --until 2027-02-01`.
  Leaguepedia has 99 January matches posted so far (LEC, CBLOL, Shark Gaming-Ligaen,
  Omnicup, REKT Genesis). All 48 in covered competitions map to an OE league, and all their
  teams map to OE teams.
- 2027 tournament pages (refreshed 2026-12-22, 87 pages): every competition OE covered in
  2026 maps (LCK Cup, LCK CL Kickoff, LPL, LEC, LCS Lock-In, CBLOL Cup, LFL, LES, PCS, VCS,
  LJL, MSI, First Stand). Not mapped: Esports Nations Cup, Balkan Legends League, Liga Żabki,
  LJL Rising, Omnicup, Predator League, REKT Genesis Series, RTV, UKIC. Two may be renamed
  versions of competitions OE covered (UKIC, maybe instead of NLC; Liga Żabki, Polish, maybe
  instead of Rift Legends). Not guessed; the daily learned map adds them once OE has games.
  Until then those teams are skipped by the freshness guard, which is the intended
  behavior, and January matches fall under the season-opener guard anyway.
- **Live league label fixed** (`live.py`). Picks labeled a match with the team's last OE
  league. 103 of 339 teams' last league is an event (EM, WLDs, DCGI, WSCI...). KT, JDG,
  Vitality and others last played in DCGI, so their January LCK / LPL / LEC matches would
  have been labeled DCGI: wrong for the minor-league scope, the season-opener guard and the
  model's league input. Now: the league of the Leaguepedia tournament for that pair, else
  the team's home league (last non-event league). On the January schedule, 21 of the 48
  LEC / CBLOL rows changed from DCGI / WLDs to the right league. Replay of 2026-08-14 ran
  clean.

**Look count after part F:** about 205 before; part F added about 40 (H24 about 6, H25
about 8, diagnostics about 10, H26 about 16). **About 245 looks at 2026 market results.**

## Part G (2026-12-22): more edges for a real-money season. Hypotheses written BEFORE testing

Context: the user plans to trade the 2027 season with real money on Kalshi and Polymarket
US. The search is for edges that hold up, not for the best 2026 number. Same rules: fixed
in advance, one run each, every result is a 2026 look.

- **H27 Entry timing (bet when the price is there, not at a fixed 6 h).** Series Jul–Oct
  2026, minor leagues, each venue separately with its own rolling monthly blend (as H19). The
  model probability is the series' pre-match prediction, valid only at times after both
  teams' last game before the series. Check every 10 minutes (the 2027 logger cadence) from
  T − 24 h to T − 30 min (T = OE start), using the 1-minute quote at most 10 minutes old,
  spread ≤ 15c. Bet the first time the edge (blend − all-in cost) is ≥ 6c on either team;
  one bet per series and venue, held to settlement. Also registered: the same from T − 12 h.
  Compared on the same series with the fixed 6 h rule. **Pass:** ROI and units both higher
  than the 6 h rule, Polymarket US at the API fee (θ 0.0695), Kalshi at its fee.
- **H29 Single-venue pricing, out of window.** The part F diagnostic (Polymarket US bets
  earned most when Kalshi had no usable quote) is re-tested on months it was not found in:
  Apr 16 – Jun 30 2026, 6 h, minor leagues, edge ≥ 6c, API fee. Blend for Polymarket US =
  the Kalshi blend fitted on Jan–Mar 2026 Kalshi rows, applied to the Polymarket US mid.
  "Kalshi absent" = Kalshi didn't list the series, or had no 1-minute quote ≤ 10 minutes old
  with spread ≤ 15c at the bet time. **Pass:** the Kalshi-absent group has ROI > 0 with the
  90% CI above 0, and higher than the group where Kalshi was quoting.
- **Capacity (descriptive):** Kalshi contracts traded in the 6 h before the start, and
  Polymarket US quote changes, for markets the frozen rule bets. This is not a return test;
  it sizes how much money the edge can absorb.

### H27 entry timing (`scripts/research/entry_timing.py`) — PASSES
Minor leagues, Jul–Oct 2026, each venue's own rolling monthly blend, 10-minute checks,
1-minute quotes ≤ 10 minutes old, spread ≤ 15c, only after both teams' last game.

| Venue | Rule | Bets | ROI [90% CI] | Units |
|---|---|---|---|---|
| Kalshi (866 series) | fixed 6 h | 63 | +8.1% [−12.7, +28.3] | +2.5 |
| | **first edge ≥ 6c from T − 24 h** | 151 | **+26.1% [+14.8, +37.2]** | +21.1 |
| | first edge ≥ 6c from T − 12 h | 126 | +22.3% [+10.2, +35.1] | +14.8 |
| Polymarket US, API fee (858) | fixed 6 h | 117 | +35.9% [+20.1, +50.4] | +18.5 |
| | **first edge ≥ 6c from T − 24 h** | 260 | **+45.0% [+34.4, +55.3]** | +53.4 |
| | first edge ≥ 6c from T − 12 h | 190 | +32.8% [+21.0, +44.1] | +28.9 |

- Both registered variants beat the 6 h rule on ROI and units, on both venues. **H27 passes.**
- Entry: median 18–20 h before the start (from T − 24 h). Every 6 h bet is also taken, at an
  earlier time. Entries in the last 3 h lose (14 bets); those are rare.
- By month (from T − 24 h): Kalshi Jul +18.5%, Aug +36.4%, Sep +22.8%, Oct +3.6% (6 bets);
  Polymarket US Jul +51.8%, Aug +26.8%, Sep +84.1%, Oct +50.8% (11 bets).
- **Checks (not registered, about 25 looks):**
  - Not quote glitches: 122 of 151 Kalshi and 219 of 260 Polymarket US entry asks stayed
    within 2c for at least 10 minutes (fillable by a 10-minute logger): +22.6% and +37.3%.
  - Prices moved toward our side by the start: median +5c (Kalshi) and +6c (Polymarket US).
  - Placebo 1 (shuffled predictions, blend refitted): the blend learns to ignore the model and
    makes 0–13 bets. Placebo 2 (real blend weights, predictions shuffled across series): 400–550
    bets per variant, every one losing (−8% to −20%), on three seeds. The profit comes from the
    model's information, not from the method or the price data.
  - Accuracy by hours before the start (`accuracy_by_time.py`): the market beats the model at
    every time from 24 h to 15 minutes (minor leagues: by 0.04–0.08 log loss), and markets
    improve only slightly as the start nears. So the gain is not "early markets are
    uninformed"; it is more chances to buy at a price far enough from the model.
  - Realized ROI is still well above what the entry edge or the move to the close implies.
    The same pattern was seen at 6 h in parts D–F. It is consistent with a remaining leak that
    no check has found, or with the model knowing something the market lacks in the cases where
    they disagree. Treat the size of the edge with suspicion; the 2027 paper/real results are the
    test.
- Capacity: on Kalshi entry markets, contracts traded between the entry and the start:
  median 2,661 (about $1,500), p25 825, p10 290. In the first hour after entry: median 0. The
  entry is mostly against resting quotes whose size is unknown until the depth logs.

### H29 single-venue pricing out of window — NOT TESTABLE
Polymarket US listed only 12 minor-league series from Apr 16 to Jun 30 with a 6 h price (10
with a Kalshi quote, 2 with Kalshi listed but no usable quote). The rule made 1 bet. No
conclusion; the effect rests on the Jul–Oct diagnostic only.

**Look count after part G: about 245 + 35 = about 280.**

### Stand-in rerun with the fixed tournament table (part F item 2; `logs/bridge_validate_partF.log`)
Same paired setup as H22 (Aug–Sep 2026, 1,016 series, OE 3 days stale, names from Jan–Jul).
- Stand-in (current handling): log loss 0.5858 (was 0.5868), +0.0071 vs fresh (se 0.0038).
  Recovered share of the staleness cost: **all 56% (was 50%), major 54%, minor 57% (was 47%).**
- Variants: without the 14 inputs 55% (major 72%, minor 47%); masked-trained 45%. The current
  handling stays best overall and for minor leagues.
- The gain is from competitions the learned map missed (LCK CL, LIT, EBL, Rift Legends,
  KeSPA Cup, WSCI...). Still skipped as not covered: shows, cups and lower divisions OE never
  has (1,118 games).

## Part H (2026-12-22): is entry timing real? Checks written BEFORE running them

**Found while preparing (before any part H result):** Polymarket US price-history points are
stamped at the START of their minute but show the quote at its END. Their changes line up
with Kalshi 1-minute candles (end-stamped) one minute later (corr 0.61 vs 0.16 at the same
stamp, 388 series). So every Polymarket US backtest so far (parts D–G) used quotes up to one
minute early. Fixed in `polyus.build` (ts + 60 s, the time the quote was standing); the old
file is kept as `polyus_prices_startstamp.parquet`. Kalshi candles are stamped at the end of
their minute and the backtest uses the candle's close (yes_bid / yes_ask at the stamp): a
quote standing at a known moment. All part H runs use the fixed Polymarket US times.

Checks on H27 (first edge ≥ 6c from T − 24 h, minor leagues, Jul–Oct, Kalshi fee, Polymarket US
θ 0.0695), each reported as the share of the original +26.1% / +45.0% that survives:
1. Fixed timestamps only (the new baseline).
2. Live-code predictions made from data before midnight UTC of the day before the series.
3. Schedule-only exclusion: entries allowed only after the last Leaguepedia-scheduled match of
   either team; count entries the actual-games rule would have blocked, and their result.
4. Latency: enter at the ask 2 minutes after the signal. 5. Slippage: entry ask + 1c.
   6. Both. Reported with CLV: closing mid (last quote before the start) minus all-in cost,
   and closing bid minus cost.
Other items:
- Gap between edge and returns: H27 bets broken down by edge (6–8, 8–12, ≥ 12c), entry price
  (< 0.3, 0.3–0.5, 0.5–0.7, ≥ 0.7), hours before start (0.5–6, 6–12, 12–24) and league;
  calibration on the bets taken (mean blend probability, entry mid and closing mid vs win rate).
- Team mapping: stricter confirmation = both teams map, the pair is on the Leaguepedia schedule
  within 6 h of the market start, and that tournament's league is the league used; else skip.
  Error and skip rates on the same past-market check.
- Capacity: Kalshi stake per bet = min($100, 10% of the dollar volume traded from entry to
  start); 25% as a sensitivity. Dollars and percent. Polymarket US history has no volume.
- Season openers: model vs market in each league's first 4 weeks of the year, 2024–26 (model
  only where no prices exist), and an hourly-candle entry-timing run on January–March 2026.

### Part H results: entry timing checks (`scripts/research/entry_check.py`)
Original H27 (from T − 24 h): Kalshi +26.1% (151 bets), Polymarket US +45.0% (260).

| Check | Kalshi bets, ROI (share kept) | Polymarket US bets, ROI (share kept) | CLV vs close mid / close bid (K; PU) |
|---|---|---|---|
| 1. fixed Polymarket US timestamps (new base) | 151, +26.1% (100%) | 261, +46.1% (102%) | +4.0 / +1.6c; +10.5 / +9.8c |
| 2. live-code predictions, data from the day before | 132, +22.5% [+9.5, +34.3] (86%) | 220, +41.9% [+30.7, +52.5] (93%) | +4.4 / +2.2c; +11.5 / +10.8c |
| 3. schedule-only exclusion | 151, +26.0% (100%) | 253, +45.7% (102%) | +3.9 / +1.6c; +9.9 / +9.1c |
| 4. latency: ask 2 min after the signal | 151, +25.4% (97%) | 259, +44.0% (98%) | +3.6 / +1.3c; +9.8 / +9.1c |
| 5. slippage: ask + 1c | 151, +23.8% (91%) | 261, +43.0% (96%) | +3.0 / +0.6c; +9.5 / +8.8c |
| 6. latency + slippage | 151, +23.1% (89%) | 258, +41.3% (92%) | +2.6 / +0.3c; +9.0 / +8.3c |
| **2 + 6 (most conservative)** | **130, +19.8% [+7.1, +32.3] (76%)** | **217, +36.8% [+25.7, +47.7] (82%)** | **+3.1 / +0.8c; +9.9 / +9.1c** |

- Price used: Kalshi = the candle's close (yes_bid / yes_ask standing at the end-of-minute
  stamp). Polymarket US = the history point, now stamped at the end of its minute (fixed).
- Schedule-only rule: only 4 entries differ from the actual-games rule (2 per venue, both won).
  The exclusion was not helping the result.
- Live-code predictions differ from the backtest's by 0.038 on average (p90 0.08); 1,674 series.
- Not timing: no entry was after the venue's own scheduled start (Polymarket US game start is
  within minutes of the OE start; Kalshi's market time is about 4 h after it, its close).

**Gap between edge and returns (`entry_gap.py`).** The bets win about 10 points more often than
even the closing price says (Kalshi 67.5% vs close mid 57.6%; Polymarket US 66.7% vs 56.2%).
- Spread across edge sizes, prices, hours before the start, favourites and underdogs and most
  leagues; not concentrated in one place. Largest: Polymarket US long shots under 30c (63 bets,
  won 47.6% vs close 33.3%, ROI +148%), EM, LPLOL, EBL, CD. About zero or negative: WSCI,
  KeSPA Cup, LCK CL (international events and the Korean academy league).
- On all minor-league series (not just bets), the model's lean against the close is worth only
  a few points either way. The excess is specific to the bets the entry rule takes.
- **Major leagues, same rule (diagnostic):** Kalshi 41 bets −4.4% (won 48.8% vs close 51.9%),
  Polymarket US 63 bets +13.9% (won 52.4% vs close 52.0%). No excess where markets are deep. A
  leak in our pipeline would show in major leagues too, so the minor-league excess looks like
  real mispricing in thin markets, not a data leak. Not proven; 2027 is the test.

**Capacity in dollars (`entry_capacity.py`, most conservative version).** Kalshi dollar volume
from entry to start: median $1,941, p25 $482, p10 $221. Stake = min(target, share of that):
- $25 target, 10% cap: $3,064 staked, +$600 (+19.6%), about $150 / month.
- $100 target, 10% cap: $9,984 staked, +$1,653 (+16.6%), about $410 / month; 60% of bets at the
  full $100. 25% cap: +$2,158 (+18.4%), about $540 / month.
- $500 target, 10% cap: +$753 (+2.4%); 25% cap: +$5,023 (+11.8%). The edge doesn't scale: the
  big bets are the ones in thin markets, and they are capped.
- Polymarket US history has no volume: 217 bets at a flat $25 would be +$3,112 over 4 months,
  an upper bound until the depth logs.

**Season openers (`openers.py`).** Opener = a league's first 28 days of the year.
- Model log loss, minor leagues, openers vs the rest of Jan–Jun: 2024 0.584 vs 0.580, 2025
  0.578 vs 0.598, 2026 0.521 vs 0.548. The model itself is not worse in openers.
- 2026 openers vs Kalshi at 6 h: market 0.605, model 0.638 (488 series); minor: market 0.543,
  model 0.617 (198). The gap to the market is larger than usual.
- Entry timing on 2026 openers (hourly candles, blend fitted on Apr–Nov): minor 24 bets −4.6%
  [−43.9, +38.2]; all leagues 35 bets +9.3%.
- **The guard stays.** The new rule shows no edge in openers, and the market is far ahead of
  the model there. Small sample; revisit after the 2027 openers.

### H30 (written 2026-12-22, before the January–June Kalshi 1-minute data was downloaded)
Entry timing has only been tested on July–October. Kalshi 1-minute candles for every matched
KXLOLGAME market (`market_history kalshi-game-minute --all-kalshi`) extend it to January–June.
- **Rule, fixed in advance:** the conservative H27 version: first edge >= 6c from T − 24 h to
  T − 30 min, 10-minute checks, entry at the ask 2 minutes after the signal plus 1c, minor
  leagues, busy-team exclusion, the monthly blend (months with >= 150 earlier series), the
  season-opener guard (league's first 28 days of the year) applied as live. Backtest
  predictions (no live-code replay for these months).
- **Pass:** ROI > 0 with the 95% CI lower bound > 0, and ROI above the fixed 6 h bet on the
  same months. Also reported: CLV vs close mid and bid, by month, and major leagues as the
  diagnostic (expected: no excess).
- **If it fails:** the July–October result is treated as possibly specific to that period,
  and stakes in the 2027 plan are halved until 2027 results say otherwise.
- Looks: this is one more look at 2026 Kalshi prices (new months at 1-minute resolution).

**Team mapping (`mapping_check.py`).** Live `map_pair` vs the backtest's matching on 5,493
Kalshi markets of 2026 (about 2,750 matches; two markets per match):
- Current rule: right 93.8%, wrong 1.35% (74), skipped 4.9%.
- **With schedule confirmation** (Leaguepedia has the same pair within 6 h of the market start,
  in a covered competition whose league is one of the teams' home leagues or an event league):
  right 92.4%, **wrong 0.66% (36)**, skipped 7.0%. 98.5% of right maps confirm. Adopted in
  `live.py` (guard 4).
- Patterns removed by the confirmation: main team vs academy (Los Heretics → Team Heretics, Top
  Esports Challenger → Top Esports), sister teams (Galions / Galions Sharks, KOI / KOI Fénix, Team
  Secret / Team Secret Whales), and abbreviations (LOS → Colossal Gaming instead of LØS; LNG / LGD).
- The 36 left: 14 are teams OE gave a new ID on that very day (Bubliki, ZEN, Hooligans, Vantex,
  Dominion Goblins, DIA Ozarox, Washed): the live code can only use the old ID of the same team,
  so these are harmless. The 22 real ones: LUA Gaming → its old OE ID instead of LUA EClub (10,
  LES) and EDward Gaming Youth Team → EDward Gaming (12, AM / WSCI). True wrong rate about 0.4%.
- Tried and dropped: an academy-name guard (a Youth / Academy / Challengers name maps only to a
  team with such a name). It made mapping worse (wrong 1.78%, skipped 7.9%) and didn't fix EDG
  Youth Team.

### H31 model vs simple market bias (written 2026-12-22, before any of these numbers were computed)
Question: is the entry-timing profit the model, or a bias in minor-league prices that any
simple rule would collect?
- **Calibration (descriptive):** minor-league series, Kalshi and Polymarket US separately,
  July–October 2026 (and January–June for Kalshi once H30's data is in). Outcome vs price at
  T − 24 h (first quote at or after T − 24 h) and at the close (last quote before the start),
  in buckets <0.2, 0.2–0.3, 0.3–0.4, 0.4–0.5 for the underdog side (favourite = its mirror).
- **Baselines, same mechanics as the conservative H27** (10-minute checks from T − 24 h to
  T − 30 min, entry at the ask 2 minutes later plus 1c, fees, busy-team exclusion, one bet per
  venue and series, cost 0.02–0.98):
  - (a) **underdog:** buy the side whose mid is below 0.5 at the first check with a usable quote;
  - (b) **calibration:** buy at the first check where the calibration curve says the cost is
    at least 6c below the fair price. The curve is fitted out of sample: for each month, a
    logistic fit of outcome on logit(mid at the first quote at or after T − 24 h), on earlier
    months only (both venues pooled, minor leagues, >= 150 series), so no bet uses its own
    month's outcomes.
- **Comparison:** ROI, CI, units and CLV vs the model's conservative H27 on the same months.
  Also the model's ROI on the bets where the baseline would not have bet, and the overlap.
- **Reading, fixed in advance:** the model "clearly beats" a baseline if its ROI is higher and
  the paired difference on a per-series basis (model P&L minus baseline P&L, series either
  rule bet) has a 95% CI above 0. Otherwise the report says how much of the profit a no-model
  rule reproduces.
- Looks: about 10 more at 2026 prices.

### Polymarket US long-shot audit (`scripts/research/longshot_audit.py`) and a quote fix
**Bug found and fixed (all entry-timing runs):** the backtest dropped unusable quote points
(empty, wide or one-sided book) and then carried the last good quote forward up to 10 minutes,
past newer unusable points. In 8 of the 63 long shots the book had already gone wide or jumped
(e.g. Brod n Friends vs DMG: NO ask 0.88 at entry, backtest paid 0.169; HMBLE 0.98 vs 0.053),
mostly toward our side, and most of those won. Fixed in `entry_check.py`: a newer unusable
point voids the old quote (`--old-quotes` reproduces the old rule).

| Run (Jul–Oct, minor) | Kalshi | Polymarket US |
|---|---|---|
| Base, old quotes | 151 bets +26.1% | 261, +46.1% |
| **Base, fixed** | 145, +26.4% [+15.4, +37.4] | 250, +42.0% [+31.7, +51.6] |
| **Conservative (live preds, +2 min, +1c), fixed** | **121, +18.8% [+6.2, +31.8]**, CLV +2.1c / −0.1c | **200, +37.9% [+27.3, +48.4]**, CLV +8.3c / +7.5c |
| Fixed 6 h, same mechanics, conservative | 47, −2.7% | 94, +26.3% |
| Major leagues, base fixed | 41, −5.0% | 59, +12.8% |

**Long shots (cost < 0.30), fixed base: 58 bets.**
- Orientation and settlement are right: the venue's settlement and the OE result agree with
  `won` in 58 of 58. YES is 23, NO 35; both sides win alike (43%).
- Quotes were live, not static: the history has a point every minute and 54 of 58 asks had
  changed within the 3 h before entry; 72% stayed within 0.5c for 10+ minutes after entry. The
  4 that had stood still for 3+ hours all lost.
- With a Kalshi quote at the same time (34): Kalshi's mid for our side 0.189 vs the Polymarket US
  ask 0.201, and they won 26.5%: priced about right, no excess. Without one (24): won about 2 in 3.
- **Where the excess is:** entries in the first 6 h after a market's first usable quote.
  Long shots there won 54.8% at 20c (31 bets, +170%); later ones 29.6% at 19c (27, +61%). All
  Polymarket US bets: first 6 h +67.6% (102), later +27.4% [+16.4, +37.9] (148). Conservative:
  first 6 h +58.5% (73), later +27.7% [+14.9, +40.2] (127).
- In the 47 markets whose mid moved > 50c in the last 24 h, the first quote picked the winner
  only 34% of the time (vs 67% across all markets): new markets often open at a wrong price and
  get corrected. The model catches some of it.
- Polymarket US without long shots: base 192 bets +33.5% [+24.1, +42.2]; conservative 161 bets
  +33.0% [+23.1, +43.3].
- **Kalshi's cheap contracts did not lose:** base 18 bets +46.0% (won 33% at 23c); conservative
  9 bets +2.6%. Kalshi had no opening-book effect to exploit in its minute data (its markets
  open well before our window, and its book is two-sided from the start).
- **Reading:** a third to a half of the Polymarket US profit comes from mispriced opening books.
  That's plausible (thin new markets) but those quotes may have been for a few dollars. Until
  the January depth logs show the size at those prices, count Polymarket US at about +27%
  (entries after the first 6 h), not +38–42%.

### H30 result — FAILS (Kalshi January–June 2026, conservative entry timing, as pre-registered)
Kalshi 1-minute candles now cover 96–99% of matched KXLOLGAME markets in every month of 2026
(5,497 markets, 4.2 M candles; `market_history kalshi-game-minute --all-kalshi`).
- **Minor leagues, openers skipped:** 24 bets, ROI −3.4% [−33.6, +26.1], units −0.39, CLV vs
  close mid −1.0c, vs close bid −3.2c. Fixed 6 h, same mechanics: 7 bets, −5.7%. By month:
  Feb 1 bet, Apr 9 (−19.4%), May 10 (+18.6%), Jun 4 (−16.7%). Polymarket US: 1 bet.
- **Major leagues (diagnostic):** 17 bets +7.5%; fixed 6 h 10 bets −62.5%.
- **Fails:** the CI includes 0. Low power: the CI also includes July–October's +18.8%.
- Diagnostic (after the result): only 500 eligible minor series (no blend before February,
  openers skipped), and the model and market disagreed less (mean |model − market| at 6 h
  0.07 in April–May vs 0.09–0.13 in July–October), so few 6c edges: 24 bets from 500 series vs
  122 from about 866. At 6 h the model was slightly *more* accurate than the market in April
  and May (0.555 vs 0.563, 0.491 vs 0.502) and less accurate in July–October.
- **Consequence (pre-agreed):** `strategy_2027.md` section 6 applies: paper stakes halved
  (eighth Kelly, cap 2.5%, in `live.py`), fixed 6 h scored alongside, expectation about 0%, no
  real-money discussion before the February review.

### Monthly stability (conservative rule, quote fix, rebuilt Kalshi data)

| Month | Kalshi bets, ROI | Polymarket US bets, ROI |
|---|---|---|
| Feb–Jun 2026 (H30) | 24, −3.4% (Apr 9 −19.4%, May 10 +18.6%, Jun 4 −16.7%) | 1 (Polymarket US starts in June) |
| Jul | 46, +10.1% | 47, +36.8% |
| Aug | 51, +25.2% | 94, +26.0% |
| Sep | 17, +38.7% | 46, +81.0% |
| Oct | 8, −3.5% | 13, +11.1% |
| Jul–Oct | 122, +18.8% [+6.2, +31.1] | 200, +37.9% [+27.3, +48.4] |

No steady trend down within July–October (August and September are the best Kalshi
months), but nothing in February–June and small, weak October samples. The edge is not
established as stable across the year.

### H31 result: model vs simple market bias (pre-registered above)
Same mechanics as the conservative H27 (+2 min, +1c, fees, busy-team exclusion).
- **Calibration of minor-league prices:** side-neutral slope of outcome on logit(mid at the first
  quote from T − 24 h), fitted on earlier months: 1.37 (Apr fit), 1.23, 1.26, 1.19, 1.12, 1.15,
  1.09 (Oct fit). Slope > 1: favourites are underpriced, long shots overpriced (the usual
  favourite–long-shot bias), shrinking through the year.
- **(a) Underdog at the first usable quote:** Kalshi Jul–Oct 765 bets −18.0% [−25.6, −10.5];
  Polymarket US 823 bets −15.8%; Kalshi Jan–Jun 458 bets −20.8%. Loses heavily, as the
  calibration predicts.
- **(b) Calibration curve, edge >= 6c:** **no bets** in either period. The bias is worth at most
  about 4c before spread and fee. Diagnostic at 2c (not pre-registered): Kalshi Jul–Oct 40 bets
  +0.2%, Polymarket US 106 −8.0%; Kalshi Jan–Jun 233 −0.7%.
- **Paired (model minus baseline P&L per series, 95% bootstrap CI):** Jul–Oct, model vs
  underdog: Kalshi +0.27 [+0.18, +0.36], Polymarket US +0.31 [+0.20, +0.40]; vs calibration 2c:
  Kalshi +0.16 [+0.01, +0.31], Polymarket US +0.39 [+0.24, +0.56]. Jan–Jun: vs underdog +0.28
  [+0.17, +0.39]; vs calibration 2c −0.004 [−0.08, +0.08].
- **Reading:** in July–October the profit is the model's, not a simple price bias: no no-model
  rule makes money, and the model beats both by a clear margin. In January–June the model
  doesn't beat the calibration rule (both about 0). The model's edge, where it exists, is
  real information about teams, not a price-shape effect, but it is not present all year.

## Part I (written 2026-12-22, before any of these numbers were computed)
Same rules: no strategy change from diagnostics; model variables gated on 2024-25 (walk-forward
series log loss AND ECE improve, paired vs the adopted model; then Kalshi CLV on 2026 not
worse); every 2026 look counted. Count before part I: about 330.

**I1 (diagnostic): why January–June had few bets.** By month of 2026: Kalshi markets listed,
share with a usable quote (spread <= 15c) at any 10-minute check from T − 24 h to T − 30 min,
median spread over those checks, contracts traded T − 24 h to start, model vs market log loss
at 6 h (minor), and series reaching a 6c edge (conservative mechanics, before guards and with
them). No strategy change from it.

**H35 opening books, extended window.** First measure listing lead (first usable quote minus
start) for Polymarket US and Kalshi markets. If at least 25% of minor-league Polymarket US
markets have their first usable quote more than 24 h before the start, test the conservative
rule (live-code predictions, +2 min, +1c, quote fix, Jul–Oct, minor) with checks from listing
(capped at 72 h before) instead of 24 h. Also report the opening-book profit (entries within
6 h of the first usable quote) inside and outside the current window.
- Pass: ROI and units above the current window's on the same venue, CI lower bound > 0, and
  Kalshi not worse. Then it goes to the user before any change (frozen from 2027-01-15).

**H36 cheapest route.** For every bet of the conservative rule, the cost of the same outcome
by the other route: Kalshi = NO on the opponent's market (1 − opponent's YES bid, plus fee)
vs YES on ours; Polymarket US = NO ask vs (only one market per match, so its "other route" is
already the both-sides rule; reported for completeness). Rule: same signal, buy the cheaper
route. Report cents per bet saved, ROI. Pass: lower average cost with no fewer bets. Cost
saving is mechanical, so if it passes it is adopted as an execution note for the paper log
(the pick logs both routes).

**H37 Kalshi fee per order vs per contract.** Read Kalshi's fee schedule. If the fee is rounded
up per order, refit the backtest fee at realistic order sizes (10, 50, 100 contracts) and
report the effect. Documentation check plus arithmetic; no pass/fail.

**H38 edge-protected resting bids (low priority).** On top of the taker entry, rest a bid at
blend fair value − 6c (Kalshi YES) from the signal to T − 30 min; a fill counts only when a
later 1-minute candle trades strictly below the bid (trade_low < bid). Report fills, ROI of
filled orders, CLV. Pass: filled orders ROI > 0 with CI lower bound > 0.

**Liquidity incentives (report only):** read Kalshi's and Polymarket US's public docs for
liquidity rewards or maker incentives on LoL markets.

**H32 coach draft quality.** Per game, draft gain = H13 post-draft win probability minus
pre-draft probability, for the coached team. Head coach per team and game from Leaguepedia
tournament rosters (Coach / Head Coach role) for 2023–2026 tournaments.
- Persistence first (2023–2025 games only): split each coach's games at random into halves;
  correlation of shrunk per-coach mean draft gain across halves (coaches with >= 40 games);
  and for coaches who changed teams, correlation of old-team vs new-team mean. Persists if the
  split-half correlation is > 0.2 with p < 0.05.
- Only if it persists: pre-match variable = the current head coach's shrunk draft rating from
  games before the match (shrinkage k = 60 games toward 0), into the adopted GBM via `--extra`.
  Gate as usual. Also reported for Fearless games 3–5 (2025 onward).

**H33 aging curve at the season reset.** Player birthdates from Leaguepedia Players. For each
player with games in both seasons, the change in their per-player rating component across
the off-season (last 10 games of year Y vs first 10 of Y+1, from the model's player-level
features) regressed on age at the reset (piecewise linear, knots 20, 23, 26). Apply the
fitted change to each player's carried-over rating at the season reset.
- Evaluate: series log loss on the 2024, 2025 and 2026 openers (a league's first 28 days),
  paired vs the adopted model, and the usual 2024-25 gate. 2026 openers also vs the Kalshi
  price (one look). Pass: gate passes AND opener log loss improves in at least two of the
  three years. Loosening the opener guard needs the model to beat the Kalshi price on 2026
  openers, and goes to the user first.

**H34 mechanical meta x age:** only if H33 passes; otherwise skipped.

### Part I results (1): regime, opening books, execution, mapping

**I1 why January–June had few bets (diagnostic, `scripts/research/i1_regime.py`).**
- Kalshi listed few minor-league markets early: matched minor markets per month Jan 40,
  Feb 70, Mar 222, Apr 513, May 318, Jun 158, Jul 569, Aug 675, Sep 498, Oct 122 (two markets
  per series). Majors were listed all year (236–378 a month in Jan–May).
- Quote quality was not worse early: usable quote at some check 93–100% every month, usable
  share of checks 0.83–0.93, median spread 2–4c all year. Median dollar volume per minor
  market T − 24 h to start: Jan $278, Feb $760, Mar $868, Apr $370, May $403, Jun $711, Jul
  $524, Aug $746, Sep $949, Oct $4,371. Not a thin-early / busy-late pattern.
- Eligible minor series (blend available, conservative rule, openers kept): Feb 35, Mar 107, Apr
  256, May 150, Jun 65 vs Jul 249, Aug 332, Sep 226, Oct 59. No blend in January (needs 150
  earlier series); the opener guard removes most of Jan–Mar.
- Bets (openers kept): Feb 1, Mar 5, Apr 9, May 10, Jun 7 vs Jul 48, Aug 56, Sep 27, Oct 6. Per
  eligible series: 3.5% (Apr), 6.7% (May) vs 12–19% (Jul–Sep).
- Two causes: (1) league mix: five leagues listed only from July (EBL, WSCI, AL, NL, DCGI) gave
  34 of 137 bets; (2) within the same leagues the bet rate rose (LCK CL 3% → 17%, ROL 3% → 23%,
  LFL 0% → 10%, PRM 1% → 8%), because model and market disagreed less in spring (mean
  |model − market| 0.07 in Apr–May vs 0.09–0.13 Jul–Oct).
- Model vs market log loss at 6 h, minor: the model was slightly better than the market in
  Apr (0.555 vs 0.563) and May (0.491 vs 0.502), worse in Jul–Oct. So not a broken model in
  spring; when the model and market agreed, there was little to bet, and the few bets lost.
- **Reading:** a market regime more than a model problem: Kalshi's minor-league coverage
  expanded mid-year into new, less-efficient leagues, and in the established ones the market
  and model agreed more in spring. **Implication for early 2027:** expect few paper bets in
  January–March (few minor listings, opener guard, no blend refits needed since the weights
  are frozen); the February review will have too few bets to judge, so the April review is
  the first real read.

**H35 opening books, extended window — passes, waiting for the user.**
- Listing lead (our history starts 48 h before each match, so earlier listings are cut off at
  48 h): minor Polymarket US markets' first usable quote median 44.6 h before the start, 70%
  more than 24 h before; Kalshi minor 43.0 h, 61% (Kalshi's own open time median 71 h).
- Conservative rule with checks from 48 h (cap of the data, not 72 h): Kalshi 135 bets +21.0%
  [+9.0, +32.7], +15.45 units (current window 122, +18.8%, +12.37); Polymarket US 237 bets
  +38.1% [+27.7, +48.0], +43.88 units (current 200, +37.9%, +36.81). **Passes as written**
  (ROI and units above the current window's, CI > 0, Kalshi not worse).
- The new entries (24–48 h): Kalshi 62 bets +12.7% [−3.4, +27.7]; Polymarket US 110 bets +27.5%
  [+13.2, +42.3]. Less than the 0.5–24 h entries (+28.7%, +47.5% in this run).
- Leak check: live-code predictions are made as of the day before the match; for 38 Kalshi and
  71 Polymarket US entries that is after the entry time. Those did no better (+19.5%, +23.6%),
  so the gain is not from it, but in live use a 48 h entry uses an older prediction.
- Opening-book profit (entries in a market's first 6 h of usable quotes) outside the current
  window: Kalshi 2.45 of 9.65 units; Polymarket US 13.98 of 31.34 units (45%).
- Not adopted: a change to the frozen strategy goes to the user first (before 2027-01-15).

**H36 cheapest route — passes (small).** Kalshi conservative bets, both routes quoted: 100 of
122. NO on the opponent's market cheaper in 21, equal in 28, YES cheaper in 51. Always taking
the cheaper route saves 0.55c per bet (max 12c): ROI +17.9% → +19.1% on those 100. Jan–Jun:
0.36c. No sign that YES is systematically overpriced in these markets. Adopted as logging
only: the paper pick can record both routes' cost (execution note, no rule change).

**H37 Kalshi fee rounding.** Kalshi's fee-rounding doc (docs.kalshi.com/getting_started/
fee_rounding): fees accumulate per order across all fills, "so that the total fee converges to
what a single equivalent fill would cost". The fee PDF itself (round up(0.07 × C × P × (1 − P)))
was rate-limited (HTTP 429) and is still to confirm. If rounding is per order: fee per
contract 1.96c → 1.59c (10 contracts) → 1.54c (50+); entry timing ROI +18.8% → +19.7% (10)
→ +19.8% (50+); H30 −3.4% → −2.6%. `backtest.kalshi_fee(p, contracts=1)` now takes an order
size; the default stays the conservative per-contract bound until the PDF confirms.

**H38 resting bids — design flaw, not a pass.** A bid at blend fair − 6c sits at or above the
ask whenever the taker signal fires (the taker needs edge >= 6c after the fee), so it is
mostly extra size at about the signal price, not a resting order. With that caveat: Kalshi
Jul–Oct 110 of 122 "filled" (a later trade strictly below the bid), +17.7% [+3.7, +31.6],
won 63.6% vs 66.7% unfilled (little adverse selection); Jan–Jun 19 filled +8.4%. Verdict:
taking extra size at the signal price looks as good as the first contract; a true below-ask
resting test needs a deeper discount (e.g. fair − 10c) and order-book depth (January logs).

**Liquidity incentives (report only; public docs, 2026-12-22).**
- Kalshi Liquidity Incentive Program (help.kalshi.com, Nov 2026): all markets potentially
  eligible, active periods shown on each market page (no LoL-specific list); resting orders
  scored by size (target 100–20,000 contracts) and distance from a reference price, sampled
  each second; $1–$1,000 per market per day; U.S. members only; program ends 2027-01-01.
- Polymarket US: maker pays no fee on standard trades; maker rebates only from tier 2 (over
  $10 M maker volume); a Liquidity Incentive Program scores resting limit orders by size and
  ticks from the best price (schedule at polymarket.us/rewards, not read); taker rebates 3–30%
  by volume tier; a 70% taker rebate for API traders ran Nov 21 – Dec 31, 2026; the API taker
  rate 0.0695 is stated through 2026-12-31.
- Could the bot qualify? Only by resting orders, which it doesn't place (taker strategy, no
  execution layer). The Kalshi program ends before the season. Not pursued.

**Mapping re-check (final, `mapping_check.py`, 5,493 Kalshi markets of 2026).** With the
one-way academy guard, the academy-alias guard and `MANUAL_NAMES`:
- current rule: right 94.3%, wrong 0.87% (48), skipped 4.9%;
- with schedule confirmation (live rule): right 92.9%, **wrong 0.25% (14)**, skipped 6.9%.
- All 14 left are teams OE gave a new ID that day (harmless). Versus before: 22 wrong → right,
  4 skipped → right, no right map lost. **True wrong rate: 0 of 5,493.**

### Part I results (2): new model variables

**H32 coach draft quality — fails the gate.** (`scripts/research/coach_draft.py`, `coach_feature.py`)
- Draft gain = H13 post-draft p − pre-draft p for the coached team; 56,194 team-games
  (2024-04 to 2026-12), sd 0.022. Head coach from Leaguepedia roster changes (Join/Leave,
  Head Coach preferred; 68% of coach rows map to an OE team): 41,357 team-games, 811 coaches.
- Persistence (2024–25): split-half r = 0.378 (p 4e-9; 220 coaches with >= 40 games; mean of
  20 splits 0.360); sd of coach means 0.0036 vs 0.0026 from noise. **Persists as written.** But
  coaches who changed teams (52 with >= 20 games at two teams): r = 0.10, so most of the
  persistent part is probably the team and its players' pools, not the coach.
- Variable: current head coach's shrunk rating (k = 60) from earlier days, blue − red
  (32% of games nonzero). `gbm --name trcd --alt last --alt roster --extra patch --extra coachdraft`.
- Gate, paired vs trpr, 2024–25, 11,010 series: roster lineups +0.00019 (SE 0.00018) log loss,
  ECE 0.0212 vs 0.0210; previous lineups +0.00024, ECE equal. **Dropped.** Fearless games 3–5
  (2025): +0.00076 (SE 0.00048), no help there either. No 2026 market look made.

**H33 aging curve at the season reset — fails.** (`scripts/research/aging.py`)
- Leaguepedia birthdates: 9,457 players; unique name match for 4,867 of 10,269 OE players (47%).
- Off-season change in z-scored gold diff at 15 (first 10 games of Y+1 minus last 10 of Y, same
  league), 2,467 transitions with age. Raw means by age at the reset: <= 19 +0.18, 19–21 +0.12,
  21–23 +0.11, 23–25 +0.14, 25–27 +0.12, 27+ +0.12 (everyone who keeps a starting spot
  improves; the age gradient is small). Centred walk-forward curve applied at the 2026 reset:
  17 +0.063, 19 +0.016, 21 −0.009, 23 −0.011, 25 −0.001, 27 −0.005, 29 −0.024.
- Feature: per player curve(age) fading over the first 15 games of the year, blue − red;
  `gbm --name trag ... --extra aging`.
- Gate: roster lineups +0.00005 (SE 0.00019), ECE 0.0213 vs 0.0210; previous +0.00014.
  **Dropped.** Openers (roster, paired vs trprroster): 2024 +0.00014, 2025 +0.00068, 2026
  −0.00002 (none better). The season-opener guard stays. No 2026 market look made.

**H34 mechanical meta × age: skipped** (H33 failed, as pre-registered).

**H36 follow-up:** `live.py` picks now log `alt_route_cost` (Kalshi: NO on the opponent's market
at 1 − its YES bid, plus fee) next to `cost`, so the paper log measures the cheapest route.

**Part I trial and look count.** Model gate trials: 2 (H32, H33). 2026 market looks in part I:
about 15 (I1 ~5, H35 ~3, H36 2, H37 2, H38 2, longshot re-checks 1). Total about 345.

**H35 adopted (user decision, 2026-12-22):** entry window from 48 h, half stake for entries 24–48 h
before the start. Checked by replaying four past days (12 picks: 3 beyond 24 h at exactly half
stake, 9 at full stake; differences are cent rounding).

## Part J (written 2026-12-22, before any of these results were computed)
Same rules: no strategy change without the user; every 2026 look counted (about 345 before part J).
Only listing counts were looked at before writing this. All three tests use the conservative
mechanics of H27/H35: live-code predictions from data a day old, checks every 10 minutes from
T − 48 h to T − 30 min (after both teams' last earlier game), quotes at most 10 minutes old, spread
<= 15c, entry 2 minutes after the signal at ask + 1c, per-contract fee bound, blend weights fitted
on earlier months only (>= 150 series), 2026-07-01 to 2026-10-31, minor leagues, one bet per
series. Openers kept, as in H35; the result with the live opener and regular-season Bo5 guards is
also shown.

**H39 entry timing on games totals.** Kalshi KXLOLTOTALMAPS, both sides (Over = YES at the ask;
Under = NO at 1 − YES bid). P(over) from the series-shape model at the live per-game probability
(recovered from the live series probability by inverting its calibration). Blend: logits of mid and
model, no intercept, fitted on 6 h rows of the totals markets of earlier months. First edge >= 6c
over all of a series' lines and sides.
- Reported by line (2.5, 3.5, 4.5) and side; those splits are descriptive.
- Pass: >= 40 bets and ROI 90% CI lower bound > 0. A pass goes to the user; it isn't adopted here.

**H40 Polymarket US Bo2 three-way markets.** Listing count: 22 series (66 markets), 2026-07-07 to
2026-08-05, all from one Greek league (HLL). Win / draw / loss = E[p^2], 2E[p(1−p)], E[(1−p)^2] with the
Bo3 shape parameters (fitted 2024–25). The draw rate is first checked on Oracle's Elixir Bo2 series
of 2024–25. No blend can be fitted on 22 series, so each outcome uses the Polymarket US
series-winner blend weights of that month, renormalised to sum to 1. YES and NO asks, 0.11 fee,
first edge >= 6c over the six sides, one bet per series.
- **Cannot pass:** 22 series is below the 40-bet minimum. Descriptive only.

**H41 maker test.** Kalshi series winner (the only venue with trade prints). When a series' best
taker edge is first in [3c, 6c) and no taker entry has happened, rest a bid on that side 2 minutes
later at floor(blend − 6c) to the cent, or 1c below the ask if that is lower. No maker fee (Kalshi
API, `quadratic`). It stays unchanged until T − 30 min, and is cancelled when the taker signal
(edge >= 6c) fires on the series. Filled only when a later minute's trade LOW is strictly below the
bid. One position per series: a fill blocks a later taker entry.
- Second version (reported, not the verdict): the bid is re-priced every 10 minutes and pulled when
  the edge leaves [3c, 6c).
- Report: orders, fills, ROI and units of fills, mid move 60 minutes after the fill, CLV vs closing
  mid, win rate of filled vs unfilled orders, and taker-only vs combined units (paired bootstrap
  over series).
- Pass: >= 40 fills, fill ROI CI lower bound > 0, and combined minus taker-only units CI > 0.

**J2 evaluation plan and J6 coverage** are arithmetic on existing predictions and mapping results:
no pass or fail. J2 needs per-series spreads of CLV and log loss from 2026, counted as looks.

### Part J results (2026-12-22)

**H39 entry timing on games totals — fails.** (`scripts/research/totals_timing.py`) 598 minor series,
461 with a usable quote, median spread 3c. 68 bets, +16.2% [−1.1, +33.2], +6.01 units; CLV vs closing
mid **−1.1c**. With the live guards 56 bets, +13.9% [−5.3, +32.8].

| Line, side | Bets | ROI | Units |
|---|---|---|---|
| 2.5 over | 5 | +72% | +0.84 |
| 2.5 under | 43 | +10.9% [−7.1, +29.2] | +2.95 |
| 3.5 over | 8 | −47% | −1.79 |
| 3.5 under | 11 | +81% [+23, +142] | +3.59 |
| 4.5 over | 0 | | |
| 4.5 under | 1 | won | +0.42 |

- By month: Jul −15% (21), Aug +32% (32), Sep +41% (13), Oct +8% (2). Entered 24–48 h before: +8.0% (31).
- The lower bound just misses 0, and prices moved against the bets on average, so nothing supports the
  positive ROI. Not adopted.

**H40 Polymarket US Bo2 three-way — descriptive.** (`bo2_threeway.py`) 22 series listed, all HLL (Greece),
2026-07-07 to 08-05; 21 linked to OE, 20 with quotes; one was voided at 0.33 / 0.33 / 0.34. Most had
only a few dozen usable quote minutes in 48 h (median about 24). **2 bets** (both NO on a team, both
won). Says nothing about an edge.
- OE infers best-of from the score, so only 1–1 series are labelled Bo2. The draw-rate check planned on
  "OE Bo2 series" was therefore invalid and was replaced by league splits really played as Bo2
  (>= 10 draws, no third game; 229 series of 2024): draws 29.3% actual, 34.9% by the shape model, 39.4%
  independent. The shape model overprices draws. HLL 2026 settled 4 draws in 21.

**H41 maker test — fails.** (`maker_test.py`) 866 series; the taker side reproduces H35 (135 bets, +15.45).
- Static bid: 244 orders, 91 filled (37%), +15.9% [+1.3, +32.2], +7.01 units; with live guards 70, +11.1%
  [−4.7, +27.2]. Win rate minus blend p: filled +0.9 points, unfilled −1.1.
- After the fill: the mid is 2.5c below our bid at the fill and 2.6c below 60 minutes later (it doesn't
  come back); CLV vs closing mid +1.2c.
- Combined vs taker only: +18.73 vs +15.45 units, difference +3.28 [−2.32, +9.08]. 28 fills replaced a
  later taker entry. **The combination criterion fails.**
- Re-priced every 10 minutes: 61 fills, +5.3% [−15.8, +25.9]; combined −0.63 units vs taker only.

**J2 sample sizes** (`eval_power.py`; one-sided 5%, 80% power): in `docs/strategy_2027.md` section 5a.
Spreads: Kalshi CLV sd 15c per bet, ROI sd 0.83; log loss difference per series sd 0.29 (market −
model), 0.10 (market − blend). Horse-race model weight 0.363, SE 0.087 on 1,499 series.

**J6 coverage** (`coverage.py`, `alias_check.py`; 379 of 5,493 markets skipped, 6.9%):

| Reason | Markets | Series | Minor-league markets | H35 bets on them |
|---|---|---|---|---|
| Name ambiguous or unknown | 188 | 94 | 94 | 4 |
| Pair not on the schedule within 48 h | 86 | 43 | 22 | 2 (both wrong maps) |
| Team has no OE game in the last 180 days | 79 | 40 | 69 | 4 |
| Schedule league is not a home league | 26 | 13 | 6 | 0 |

- Leagues: CBLOL 100 (41% of its markets), LES 42 (30%), EM 40, LPLOL 32 (24%), LCK 30, EWC 24.
- **Safe recovery: four names** (LOS → LØS, Vivo Keyd Stars → Keyd Stars, Los Heretics [and "(OLD)"] →
  Team Heretics Academy, DRX → Kiwoom DRX). Re-running mapping and confirmation: 198 markets (99 series)
  recovered, all right, no new wrong map, none lost; skips 6.9% → 3.3%. **Extra bets July–October: 1** (of
  the 10 of 135 backtest bets on skipped series), because most recovered markets are CBLOL and other
  major leagues or gave no edge. Not applied: a guard change goes to the user first.
- **Not safe: a second venue as confirmation.** It confirms 66 of the 86 unscheduled markets, but 16 of
  those are wrong maps.
- Not recoverable: teams without recent OE games (the model has nothing to rate them on).

**J7 Kalshi LoL market types** (public API, 2026-12-22; 34 LoL series exist). Open now: only futures
(`KXLOL` 40 markets) and `KXLOLQUALIFIERS` (40).

| Type | Series | 2026 history |
|---|---|---|
| Series winner / map winner / games total | KXLOLGAME, KXLOLMAP, KXLOLTOTALMAPS | all year (5,942 / 10,518 / 2,814 markets) |
| Game spread | KXLOLSPREAD | 106 markets, 33 series, Oct 10 – Nov 15; $3.1M |
| Exact score | KXLOLSCORE | 78, 13 series, Oct 15 – Nov 15; $1.4M |
| Team kills, dragons, towers per map | KXLOLKILLS, KXLOLDRAGONKILLS, KXLOLTOWERS | 196 / 784 / 170, Oct 15 – Nov 15; $75–256k |
| First blood / dragon / baron per map | KXLOLFBLOOD, KXLOLFDRAGON, KXLOLFBARON | 294 each, Oct 15 – Nov 15; $78–578k |
| Worlds specials (MVP, champions, game length, pentakills, region) | KXLOLAWARD and others | one event each |
| Defined, never listed | KXLOLFHERALD, KXLOLTOTAL | none |

- Volumes are in contracts ($1 payout). Price history (candlesticks) exists for every type that settled
  (checked on the most traded market of 11 series). **There are no player-stat markets** (no player kills,
  assists or CS); kills are team totals.
- Everything beyond winner, map and total ran only around Worlds, a major-league event: too little to
  backtest a minor-league strategy.

**J8 Kalshi fee rounding — confirmed by the docs, not the PDF.** The fee PDF is behind a browser check
(HTTP 429 three times) and was not read. docs.kalshi.com fee_rounding, read in full: for a direct
member (account opened on Kalshi itself) the fee is rounded up to $0.000001 and balances to $0.0001;
only accounts through a broker round to the cent, once per order. So part I's "rounds up per order to
the cent" was itself too high for a direct member. `kalshi_fee(p, contracts=None)` gives the exact fee.
- Effect on the same bets: H35 Kalshi +21.0% → +22.0% (+15.45 → +16.03 units), H30 −3.4% → −2.6%, H39
  +16.2% → +17.0% [−0.5, +34.1] (still fails). 0.4c per contract.
- The default and the live rule keep the conservative bound: a lower fee makes more signals fire, which
  is a strategy change.

**Part J look count.** H39 3, H40 1, H41 3, J2 2, J6 2, J8 fee re-runs 3: 14. Total about 360.

**J6 follow-up (2026-12-22):** the user approved the four names; they are in `live.MANUAL_NAMES`.
Re-checked with the live table itself: 5,298 right (96.5%), 14 wrong (unchanged, harmless), 181 skipped (3.3%).

## Part K (2026-12-22): readiness for January

No new look at 2026 betting results: the dry runs replay a few archived moments only to check the code. Look count stays about 360.

**K1 dry run.** No venue had an open LoL match market on 2026-12-22 (Kalshi 0, Polymarket US 0; 209 futures/props on
Polymarket). So `scripts/dry_run_live.py` replays the venues' raw 2026 responses through the real live code (fetch,
map, guards, price, log, settle) with the clock set back. Two moments pass every check (2026-08-05 and 2026-07-21, 06:03 UTC):
fees, YES/NO sides, cheapest route, half stake, no guard broken, one pick per series, settlement. Model probabilities differ
from the archived live predictions by 0.008 (median); the largest gap (0.34, Gen.G–Hanwha Life) is the archive's earlier
snapshot, taken when both teams' last lineup was their reserves. The price logger and its depth were checked on open Kalshi
Dota 2 markets, and the Polymarket US price and book formats on an open UFC future. **Not tested:** a real open LoL match market.

Bugs found and fixed:
- Kalshi's rules text says "wins the ...", the code looked for "in the ...": 0 of 5,942 start times were readable, so live picks
  would have dropped every Kalshi market without a message. Now read on all 15,832 winner, map and total markets opened since April;
  unreadable ones print a warning.
- `playoff_flags` and `schedule_best_of` crashed (`window_h` undefined) on the first market found in the schedule.
- The price logger used Kalshi's `occurrence_datetime` as the start; it is about 3.85 h after the actual start (median).
  Rows now carry the start from the rules text, plus `start_source` and `occurrence`.
- Invisible characters in market names; the 15c spread limit on Kalshi; void settlements (73 of 5,942 Kalshi markets settled
  between 0 and 1) stayed open for ever; the schedule covered only 3 days, less than 48 h plus a stale refresh.

**K1 missed runs.** `lolbot.runs` records every run, keeps the laptop awake while a task works, and the daily check lists gaps.

**K1 2027 OE file.** Simulated: before it exists the 2026 download still works and 2027 is only a warning; once it appears, under the
usual or a slightly different name, it is saved next to 2026 and both years load. From February only 2027 is downloaded.

**K1 schedules (2026-12-22).** Leaguepedia has matches for LEC Winter (41, from January 15) and CBLOL Cup (31, from January 23);
every team maps (only "TBD" slots don't). LCK Cup, LPL and LCS Lock-In matches are not posted yet: re-run then.

**K1 Bo2: excluded** from picks (strategy guard 7).

**K2.** `docs/strategy_2027.md` holds the final text for the 2027-01-15 freeze.

## Part L (2026-12-23): outside review — reliability, early listings, backtest corrections

An outside review re-scored `entry_check_h35.parquet` and read the live code. Every claim was checked first.

**L-A1 the update of 2026-12-23 02:05 UTC.** Confirmed: the OE download failed at once (getaddrinfo) and was not retried. **It
was worse than reported:** a Windows shutdown at 20:06 local killed the whole update during the next step, so it wrote no error file and
nothing said the data was old. Also, the task had started at 20:01 (31 minutes late) and was suspended for four minutes.
- "hybrid ratings" 22,344 s on 2026-12-22: **sleep, not slow.** The step began 14:58:51Z; the lid closed at 14:58:55Z (on battery), the
  laptop slept, then hibernated, and resumed at 21:11:04Z; the step ended at 21:11:15Z. The ratings calculation itself takes 4.4 s.
- Fixed: waits up to 30 min for the network; download steps get 4 tries (30 s, 2 min, 5 min); `update_state.json` and a lock that Windows
  frees when the process dies show a killed run; `lolbot.watch` runs failed, killed and missed updates again. Tables are now
  written to a temporary file and swapped in, since updates and picks can overlap.

**L-A2 freshness guard.** Confirmed: `oe_end = games.date.max()` was global. Now per team (`lolbot.freshguard`): a finished
Leaguepedia match must be in the data with all its games. Also found: the busy-team guard ignored a match that had started more than 3 h ago
and was still running (a long Bo5), and the freshness guard didn't see it either, as it had no result yet. Fixed.

**L-A3 considered.jsonl.** Confirmed: one missed run at the top of the hour lost the series. Now the first run 5.5–6.5 h before the start writes it,
once. Pick rows were repeated every 10 minutes; now once per venue and series. Rows carry `kind` (`all_series` / `pick`).

**L-A4 bets the per-team guard would have blocked** (`entry_fresh.py`; 372 H35 bets; blocked = a team's previous match was over but not in
the data yet; the time Leaguepedia needs to post a scoreboard isn't known, so three guesses):

| Scoreboard posted after | Twice-daily updates | Plus an update after each match (45 min) |
|---|---|---|
| 0 h | 19.4% | 10.2% |
| 1 h | 21.2% | 12.1% |
| 3 h | 23.7% | 16.4% |

Above the 5% limit, so the update after each match was added. Blocked bets are mostly delayed, not lost: when they wait for the data (1 h case),
twice daily gives Kalshi 134 bets +22.1%, Polymarket US 222 bets +34.9%; with the extra update 135 at +21.4% and 233 at +37.8% (no guard: 135 at +21.0%,
237 at +38.1%). This assumes updates run on time; on 2026-12-22 both scheduled updates were late or killed.

**False alarms of the guard** (`guard_check.py`: real 2026 schedule against complete game data, so nothing is merely late): 51 of 372 bets (13.7%) are blocked
because of a match OE never got: 27 in competitions OE covers but with that match missing (7.3%), 24 in competitions it doesn't cover (6.5%, the older 4-day rule).
Those 51 bets made 2.5 of the 59.3 units. The rule is kept as asked (any missing match blocks). Live, the Leaguepedia stand-in fills some of the covered gaps, so the
real share should be lower. The check also found a bug in the new guard, fixed with a test: matches against an opponent whose name can't be mapped always blocked
(1,744 covered matches: 107 flagged before, 76 after). These blocks come on top of the late-data blocks in the table above.

**L-A5 price logger.** Confirmed: depth only within 48 h of the start, and only the top 10 levels. Now full books for every open LoL match market on Kalshi (100 per
request) and Polymarket US, plus `first_seen` / `first_two_sided`. Checked on 42 open Dota 2 markets (no LoL match is listed): the best offer equals the quoted
ask on 42 of 42. **Started 2026-12-22 23:12 local** instead of January 2.

**L-B1 early listings: reproduced** (`early_listing.py`). H35 Polymarket US bets by whether Kalshi had a usable quote at entry:

| Reading of "Kalshi quoting" | Not quoting | Quoting |
|---|---|---|
| Either of the match's two contracts (used from now on) | 128, +61.1% [+47.0, +76.7], cost 48.0¢, close 64.9¢, 37.6 of 43.9 units | 109, +11.8% [−2.9, +25.8], close 52.6¢ |
| One contract (matches the review's 142 / 95) | 142, +56.5%, cost 48.6¢, close 64.3¢, 39.0 units | 95, +10.6% [−4.7, +26.8] |
| Range over all 11 readings tried | 127–163 bets, +49% to +61% | 74–110 bets, +7% to +14%, every CI includes 0 |

- The review's exact +57.2% / +9.3% was not hit, only the same bet counts within 1 point of ROI; the conclusion doesn't depend on it.
- Of the 128, 82 were on matches Kalshi had listed with an unusable book, 35 listed with no quote yet, 11 never listed. 97 came in the market's first 6 h.
- Majors: 20 early bets +34.7% [+3.8, +65.5], 39 with Kalshi quoting −0.5%. One-contract reading: 26, +27.3% and 33, −0.9%, as in the review.
- Counted as 60 looks, as instructed. H42 (strategy 5c) is the pre-registered 2027 test.

**L-B5 faster polling (backtest): not worth it.** Of the 128 early entries, 23.4% had an ask more than 2¢ higher or gone 10 minutes later (review: 27%, on its 142).
Checking every 2 or 1 minutes with the same delay saves 0.14–0.15¢ per bet (0.20–0.25¢ when entering a minute sooner). In the early group it gains nothing: 35.7–36.6
units against 37.6 at 10 minutes. The whole track shows +5 to +8 units (43.9 → 49.2–52.4), but on about 20 series that swap in or out, not from better prices. No live poller was built.

**L-A tests.** 23 unit tests pass (`python -m unittest discover tests`). Two dry runs of the live path on archived moments (2026-07-21 and 2026-08-05,
06:03 UTC) pass, 1 and 8 picks, no duplicate rows. On 2026-12-23 05:34 UTC the new watcher task found the killed update by itself and ran it: 12 of 12 steps, 11.5 minutes.
The new tables match the old ones except where the sources changed. **Not tested yet:** a real open LoL match market, and a shadow-book row from the live path
(neither dry run had one; writing and settling are unit-tested).

**L-C backtest corrections** (`asof_preds.py`, `entry_fresh.py --only C`; H35, July–October 2026, report only). The script first reproduces the published 372 bets
exactly. C1: predictions rebuilt for 250 update times (00:30 and 12:30 UTC) from games finished by then; the fast rebuild equals the plain live code exactly at the
times compared. C2: the previous match must have ended, plus 5 min. C3: Polymarket US fee 0.11 instead of 0.0695.

| Minor leagues (the rule) | Kalshi | Polymarket US |
|---|---|---|
| Before | 135, +21.0% [+9.0, +32.7], +15.45 u, CLV +3.0¢ | 237, +38.1% [+27.7, +48.0], +43.88 u, CLV +10.7¢ |
| C1 only | 137, +22.4% [+10.7, +33.7], +16.65 u | 240, +38.6% [+28.1, +48.6], +44.25 u |
| C2 only | 136, +21.3% [+9.6, +32.5], +15.79 u | 236, +38.2% [+27.9, +48.2], +43.66 u |
| C3 only | not affected | 192, +40.4% [+28.4, +52.4], +37.13 u |
| **All three** | **137, +23.3% [+11.5, +34.3], +17.36 u, CLV +3.4¢** | **197, +41.7% [+29.6, +53.0], +38.56 u, CLV +10.6¢** |
| Entered 24–48 h before: before | 62, +12.7% [−3.4, +27.7] | 110, +27.5% [+13.2, +42.3] |
| Entered 24–48 h before: all three | 59, +13.4% [−3.3, +29.2] | 85, +24.8% [+6.5, +43.0] |

- C1 and C2 were real flaws in the method but change little: the 24–48 h predictions move by 0.003 (median), 0.018 (90%), 0.22 (max).
- C3 costs Polymarket US 40–45 bets and about 5–7 units; ROI per bet doesn't fall, because the higher fee removes the thinnest edges.
- Major leagues, all three: Kalshi 41, −12.2% (before 41, −12.3%); Polymarket US 51, +1.4% [−23.7, +26.8] (before 58, +10.1% [−12.6, +33.3]).
- These runs assume the data is up to date at each update time; blocks by the freshness guard are not included (L-A4).
- 2027 fee: see strategy 5b. 0.11 applies to app trading below $10,000 per 30 days.

## Part M (2026-12-23): H42 amended, January readiness, major leagues

**Pre-registration, season-change monitor (written before running it).** Data: Oracle's Elixir games only; no market prices.
- **Read:** January 31, on all games from January 1; same leagues in the previous calendar year (a league needs 20 games now and 50 then; differences
  are weighted by this year's games, so a changed mix of leagues doesn't count as a shift). z from series, not games. Pooled, and major / minor.
- **Statistics and the size that matters:** game length (1.0 min), kills per minute (5%), blue-side win rate (3 points), games won by the team ahead in gold at
  15 minutes (3 points), Bo3 going to game 3 (5 points). A shift = pooled |z| above 3 **and** at least that size.
- **S1, retraining:** two or more shifts → from February to June the model is trained with a one-year half-life instead of equal weights.
- **S2, kills model:** a shift in kills per minute → its predictions are scaled by this year's actual / predicted kills so far, shrunk by n / (n + 200).
- **S3:** a side shift alone changes nothing (live predictions are side-neutral); it is reported.
- **Validation:** 2024→2025 and 2025→2026, log loss on February–June games. Adopted only if the trigger fired in at least one of the two seasons and the
  adjustment improves log loss in both, without worse calibration (ECE) overall. Shown for both seasons whether or not the trigger fired.

**Pre-registration, horse race on older prices (one test, reported once whatever it shows).** International Polymarket match winners with prices before 2026. There
are none for 2024: the history starts in April 2025, about 260 series. Price 6 h before the start (at most 6 h old); model = `trprroster` (last-known lineups with
roster moves, monthly retraining). Logistic regression of the result on logit(price) and logit(model), no intercept; bootstrap by match day. Overall and minor leagues.

### M1. Repricing between games: registered 2026-12-23, before any result was computed

Only counts and quote quality had been looked at. 2026 only: the 2025 price history (international Polymarket) has a point every 15 minutes to 12 hours.

- **Signal:** game N is over when one side's bid on Kalshi's own map-N market first reaches 97c. The score comes only from these signals, in order; if a
  game's signal is missing, the rest of that series is left out. Against the game data the signal is a median 0.6 minutes after the true end, but in 10% of games at least
  3.8 minutes early. Early and wrong signals stay in, as they would live. Series the signals say are decided are left out.
- **Prices:** Kalshi series winner, 1-minute candles, quote in force at signal + 2, 5, 10 minutes (at most 5 minutes old, spread at most 10c); before the match = 15 minutes
  before game 1 (at most 30 minutes old). Our history stops 2 hours after the start, so late Bo5 games are thin.
- **Main test:** logistic regression, no intercept: result on logit(mid after) and logit(mid before). Weight before > 0 = overreaction, < 0 = underreaction. 95% interval, whole match days resampled.
- **Looks (10, the cap):** 2 min: major, minor, Bo3, Bo5 (4). 5 and 10 min: major, minor (4). Betting rule: Kalshi, Polymarket US (2). Bo3/Bo5 at 5 and 10 minutes would break the cap and are not run.
- **Verdict:** major and minor at 2 minutes, combined by precision (no extra look): an interval clear of 0. The others only describe.
- **Known trap:** a noisy or stale price after the game gives a positive weight by itself, so a positive weight alone is not an edge. The betting rule decides that.
- **Betting rule, no model, no fitted number:** turn the pre-match mid into a constant chance per game, compute the series chance at the current score, and buy either side at
  the ask 2 minutes after the signal if that chance beats ask + fee (Kalshi taker, Polymarket US 0.11) by at least 5c. First such moment per series, $1 flat. **Pass = at least 50 bets and a 95% interval of
  the return above 0** (match days resampled). A pass goes to the shadow book only.

**M1 result (run once, 2026-12-23; `scripts/research/between_games.py --results`, `logs/partm_m1.log`).** 95% intervals.

| Kalshi, 2026 | n | weight on price after | weight on price before |
|---|---|---|---|
| 2 min, major | 1,399 | 1.22 [1.06, 1.40] | −0.28 [−0.50, −0.06] |
| 2 min, minor | 1,269 | 1.12 [0.96, 1.32] | +0.06 [−0.16, +0.29] |
| 2 min, Bo3 | 1,695 | 1.18 [1.05, 1.33] | −0.07 [−0.24, +0.10] |
| 2 min, Bo5 | 973 | 1.19 [0.98, 1.44] | −0.26 [−0.57, +0.03] |
| 5 min, major / minor | 1,391 / 1,285 | 1.21 / 1.08 | −0.27 [−0.50, −0.06] / +0.10 [−0.14, +0.30] |
| 10 min, major / minor | 1,388 / 1,258 | 1.21 / 1.10 | −0.26 [−0.47, −0.03] / +0.09 [−0.15, +0.29] |
| **Verdict: 2 min, combined** | | | **−0.11 [−0.27, +0.04]: no over- or underreaction shown** |

| Betting rule | Bets | Return | |
|---|---|---|---|
| Kalshi | 70 | −4.5% [−32.5, +25.2] | not passed |
| Polymarket US | 98 | +12.5% [−10.3, +36.9] | not passed |

- Majors lean towards underreaction at all three times, but these are the same matches three times over, one of several splits, and not the registered verdict. No follow-up on 2026 data: the cap is used.
- Nothing goes to the shadow book. Not covered: Bo3/Bo5 at 5 and 10 minutes (cap), late Bo5 games (history stops at 2 hours), and order sizes (not recorded in 2026).

### Part M, results of A and B

- **H42 amended** (strategy 5c). The design as asked (interim 99%, final 90%) passes a worthless edge in up to 7.5% of simulated seasons when the best prices have the least money.
  A stricter interim doesn't help (99.8% still gives up to 7.3%), so the final read is 94%: at most 4.9%.
- **Season-change monitor.** January shifts: none in 2024 or 2025, only kills per minute in 2026 (+5.0%, z 3.8). S1 (one-year half-life) worsens log loss
  (2026: -0.0012 [-0.0021, -0.0003]) and its trigger never fired: not adopted. S2 (scale the kills model) passes its gate (likelihood +0.0019 and +0.0002, calibration
  error 0.0208 -> 0.0092 and 0.0185 -> 0.0159), but only kills research uses it.
- **Horse race on earlier Polymarket prices (one test).** No match prices exist for 2024; from April 2025 only 77 series. Weight on price 0.79 [0.48, 1.43], on the model -0.17 [-1.36, +0.39];
  log loss 0.626 vs 0.722. No support for the model, but too small to rule out the 0.36 found in 2026.
- **January scripts:** `season_report` (weekly summary) replayed on August 2026: passed.
- **Wake test:** `scripts/wake_check.ps1` finds no task run inside a sleep period yet: not proven.
- **Late schedules (2026-12-23):** LEC 41 and CBLOL Cup 31 matches posted, all teams known except "TBD". LCK Cup, LPL and LCS Lock-In still not posted; the daily update now rechecks on Mondays and Thursdays until the end of February.
- **First real market:** `lolbot.first_market`, run by the update watcher, tested on four archived moments. In the August 5-6 replays 1-4 markets were skipped because of
  unknown team names (e.g. BIG on Polymarket US); such matches are missed, never mispriced.

**Part M look count:** M1 10, August replays 5. Total about **470**.

## Model search, 2026-12-23 (unattended job; plan written before any trial)

User's order: find better series win probabilities hours before the match. No 2026 results, no market prices: every table is cut at 2026-01-01 when it is read.
Nothing here changes the live model, the strategy or the scheduled tasks. Code: `scripts/search/`.

- **Main score:** minor-league series log loss (minor = not in `evaluate.MAJOR_LEAGUES`). Also all-series log loss and calibration error (10 bins).
- **Search window:** series of 2022-2023, predicted walk-forward from July 2021. Leaguepedia roster moves only start in mid-2023, so here every candidate AND the baseline use each team's
  **previous lineup**. Calibration: one slope per best-of, refitted monthly on earlier walk-forward predictions only.
- **Confirmation window:** 2024-2025 with **roster-adjusted** lineups (6 h before), predictions from January 2023 for the calibration. Opened once, for at most 3 finalists, which are
  written to `data/search/finalists.json` first. This window has served as a gate many times (parts B to M), and the current model's rating settings and tree count were chosen on it, so it is not fresh evidence;
  the second point favours the baseline.
- **Baseline:** the current model (trpr) in the same setup. Before that, the code must reproduce its stored 2024-25 figure (0.5710) under the old setup.
- **Trials:** random search. Screen = retrained every 6 months; full = retrained monthly, for the best 10% of each step. Steps: ratings, form fading, LightGBM, other model types,
  dropping feature groups, ensembles (at least 60 minutes).
- **Choosing within a step:** half the trial's own score, half a smoothed score (random forest over all trials' settings), then the top 3 are re-scored as the average with 6 near neighbours.
- **Luck check:** the best score is compared with the best that the same number of trials would show if none were truly better (daily differences centred at 0, match days resampled).
- **Finalists (at most 3, fixed types):** A = best single LightGBM; B = best equal-weight average of different model types and seeds; C = stacking fitted on earlier data only.
- **Pass, on 2024-25:** minor-league log loss difference to the baseline has a 90% interval entirely below 0 (paired, match days resampled); all-series log loss not higher; all-series
  calibration error not higher. Three finalists are tried, so the chance of a lucky pass is above 5%; a 98.3% interval is shown as well. Passing means **proposed**, nothing more.
- **Limits:** 8 workers with one thread each at below-normal priority, hard stop 15:45, one failed trial is logged and skipped. The patch features keep using the current ratings.
- **Leaguepedia history (separate job):** scoreboards 2020-2025 into `data/leaguepedia/history/`, not merged; table of games missing from OE by year and league.

### Results (finished 15:34; report `data/reports/model_search_2026-12-23.md`)

- 2,263 runs, 0 failed: 1,897 screens, 343 full, 23 confirmation runs. 2024-25 opened once. No 2026 results or prices; look count stays about 470.
- Minor-league log loss, difference to the baseline [90%]:

| Finalist | 2022-23 | 2024-25 | All series, 2024-25 | ECE 2024-25 (baseline 0.0216) |
|---|---|---|---|---|
| A single LightGBM | -0.0059 [-0.0075, -0.0042] | -0.0077 [-0.0101, -0.0052] | -0.0086 | 0.0196 |
| B average (LightGBM + logistic) | -0.0067 [-0.0084, -0.0049] | -0.0091 [-0.0116, -0.0065] | -0.0097 | 0.0195 |
| C stacking | -0.0062 [-0.0078, -0.0046] | -0.0088 [-0.0113, -0.0063] | -0.0094 | 0.0195 |

- All pass, also at 98.3%. **B is proposed, not adopted**; the user decides before January 15.
- Luck: best screen -0.0058 against an expected best of -0.0017 (5%: -0.0035) if no setting were better.
- Leak test: results and stats from 2023-06-14 on scrambled; ratings and form up to the cutoff unchanged (difference exactly 0).
- OE lacks 3,220 of 52,145 minor-league games in leagues it covers, but only 228 of 15,463 in 2024-25. Player rows: 23 of 72 months stored.

## Part N (2026-12-23): adoption gates for "B average" (rules written before any gate was run)

User's order: adopt B for 2027 **only if all four gates pass**; no further OK needed then. If any fails, the current model stays and B runs in the shadow book.
B is fixed as in `data/search/finalists.json` (seed 7, no retuning). "Current" = trpr settings (`engine.BASE`) in the same code. Nothing here is live until the gates are read.

**Common definitions**
- **Update times:** 07:30 and 19:30 America/Chicago, every day. A game is in an update if it ended (start + length) at least 1 hour before it (time for a scoreboard to be posted). An update's predictions can be used
  15 minutes after it. "h hours before" = the newest update usable at start - h.
- **As-of prediction:** ratings, league offsets, team form, player form, experience, patch features and last lineups from the games in that update only; roster moves dated at least 24 h before the update (the live rule, day precision).
  Patch = the league's last known patch, as live. Training: monthly, on games up to 3 days before the month, so no training game is later than any bet time.
- **Calibration:** one slope per best-of, refitted monthly on earlier fresh-data predictions (as in the search); the same slopes are used on stale predictions, as live does. Slopes refitted on equally stale predictions are shown as a check, without a verdict.
- **Difference:** B minus current on the same series; 90% interval, whole match days resampled (4,000 draws, seed 1). Minor = not in `evaluate.MAJOR_LEAGUES`.
- **Check first:** with every game before the start available, the as-of code must reproduce the search code's features.

| Gate | Test | Pass |
|---|---|---|
| 1. Stale data | 2024-25, as of 6, 24 and 48 h before every series | minor leagues, at 24 h **and** at 48 h: interval entirely below 0. 6 h is reported only |
| 2. Fresh year | 2026 to date, search setup (roster-adjusted lineups 6 h before, results up to the start), walk-forward from 2023, run once | minor-league log loss interval entirely below 0, **and** calibration error (10 bins) not higher on minor leagues **and** not higher on all series |
| 3. Market | 2026 minor leagues, Kalshi and Polymarket US, 24 h and 6 h before; as-of predictions; price at most 6 h old; series where a team plays in between left out. Blends "price + model" without intercept, one per model, venue and time, fitted on earlier 2026 months (at least 150 series, all leagues, the existing recipe) | pooled over the four cells (one row per series, venue and time): log loss of B's blend not above the current blend's. Interval and full-period weights are reported only |
| 4. Live parity | the live code against the as-of code at the same update times and with the same training games, at least 200 series | every series probability within 0.001; stand-in rows have tower margin and league on every game and agree with OE where both exist; unit tests and both dry runs (2026-07-21T06:03, 2026-08-05T06:03) pass with B |

- Gate 1 uses series where a team plays again between the update and the start as well (live would block them); results without those are shown next to it, without a verdict. Not modelled: the newest rows come from Leaguepedia and lack gold
  and XP differences at 10-20 minutes. That applies to both models.
- All four are run whatever the first ones show. 2024-25 is reopened only for gate 1, on the user's order.

**H35 with B (report only, once; it can't decide adoption).** `entry_fresh.py` mechanics with all part L corrections: previous match ended + 5 min, predictions at each 00:30 / 12:30 UTC update from finished games, trained on all games
up to then, calibration from 2024-25, Polymarket US fee 0.11, July-October 2026. Blend weights per model from earlier months. The current model runs through the same code as a check against the published 137 bets +23.3% and 197 bets +41.7%.
Reported: bets, ROI, CLV, overlap, results on bets only one model makes; majors as a diagnostic.

**Looks at 2026 market results:** every row of gate 3 and H35 counts. Gate 2 uses results but no prices; it is counted as well.

**Notes made while building the gate code, before gate 1 or 3 results existed:**
- **Backtest fault found:** `lineups.roster_adjusted` kept only each player's last-ever game per team, so in a 2024 backtest a player who still plays for that team in 2026 looked unknown after a listed roster move ("new:gumayusi").
  Live is not affected (it never sees later games). It touches both models alike, in the 3.5% of team lineups that roster moves change. Fixed; ties between moves on the same day are now broken in listing order instead of at random. Gates 1, 3, 4 and H35 use the
  fixed rule. Gate 2 was run in the search setup as registered, with the old lineups.
- **Live fault found:** `patch_resid` was always empty for upcoming matches (pandas' cumsum returns NaN on a row without a result), so live predictions differed slightly from the backtest. To be fixed with gate 4, for both models.
- The as-of code reproduces the search's inputs when every game before the start is known, except for those lineups and for matches without a patch (as-of uses the league's last patch, as live does).

**Results, gates 1-3 (each run once, 2026-12-23):** difference = B minus current, log loss, 90% interval over match days.

| Gate | Sample | Current | B | Difference | ECE | Result |
|---|---|---|---|---|---|---|
| 1, 24 h | 2024-25 minor, n 8,102 | 0.5917 | 0.5829 | -0.0088 [-0.0117, -0.0059] | 0.0239 -> 0.0234 | pass |
| 1, 48 h | same | 0.5946 | 0.5857 | -0.0089 [-0.0119, -0.0060] | 0.0263 -> 0.0234 | pass |
| 1, 6 h (no verdict) | same | 0.5845 | 0.5753 | -0.0092 [-0.0121, -0.0065] | 0.0220 -> 0.0222 | - |
| 2 | 2026 minor, n 3,026 | 0.5428 | 0.5314 | -0.0114 [-0.0172, -0.0062] | 0.0258 -> 0.0217 | pass |
| 2, all leagues | 2026, n 4,520 | 0.5575 | 0.5494 | -0.0081 [-0.0123, -0.0040] | 0.0221 -> 0.0171 | pass |
| 3, pooled | 3,769 rows, 2026 minor | 0.5326 (blend) | 0.5307 (blend) | -0.0019 [-0.0051, +0.0014] | - | pass (rule: not higher) |

- Gate 1: the gain does not shrink with older data (-0.0092, -0.0088, -0.0089). The worry that B leans more on fresh results is not confirmed.
- Gate 3 per cell (market / market + current / market + B): Kalshi 24 h 0.5503 / 0.5270 / 0.5258; Kalshi 6 h 0.5415 / 0.5347 / 0.5330; Polymarket US 24 h 0.5278 / 0.5216 / 0.5182; 6 h 0.5472 / 0.5413 / 0.5394.
  B is lower in all four cells, but every interval includes 0: **next to the price, B is not shown to be better, only not worse.** The same matches appear in up to four cells.
- Weight on the model next to the price (whole 2026, all leagues; current -> B): Kalshi 24 h 0.57 -> 0.59, 6 h 0.37 -> 0.40; Polymarket US 24 h 0.35 -> 0.37, 6 h 0.34 -> 0.36 (each about +-0.12 to 0.17).
- Looks at 2026: gate 2 counts 3, gate 3 counts 5 (four cells and the pooled figure): about 478 so far.

**Gate 4, first comparison: did NOT match.** 417 series, 7 busy updates each in February, May and August 2026: 381 agreed to about 1e-8, 36 differed by more than 0.001 (up to 0.31). Every input was compared for the worst updates; two causes, both faults:
- **Live fault (both models), fixed:** with two upcoming matches of the same team in the window, the later one counted the earlier, unplayed one as a game (rest days, number of games, patch results). The busy-team guard already keeps such matches from being picked,
  but their logged probabilities were wrong. Matches are now split into rounds in which each team appears once (`live._rounds`).
- **Reference fault, fixed:** for a team without any known game, the as-of code looked up roster moves with a team name that only later data contains. Live can't know that name. This touched 2,351 of 46,590 gate rows and 281 of 8,407 H35 rows. Those rows were predicted again;
  all other rows' inputs had to stay identical. Gates 1 and 3 are computed again on the corrected rows and both versions are reported.
- **Second live fault, fixed:** for a team without a known lineup, "players kept from the last lineup" was 0 in live and 5 in training (an empty slot is NaN, which counts as true in Python). It touches only matches with a team that has never played (`live._overlap`).
- **Gates 1 and 3 on the corrected rows** (B minus current, 90% interval; the verdicts don't change):

| Gate | First run | Corrected |
|---|---|---|
| 1, 6 h | -0.0092 [-0.0121, -0.0065] | -0.0122 [-0.0154, -0.0090] |
| 1, 24 h | -0.0088 [-0.0117, -0.0059] | -0.0118 [-0.0151, -0.0086]; 0.5967 -> 0.5849, ECE 0.0280 -> 0.0242 |
| 1, 48 h | -0.0089 [-0.0119, -0.0060] | -0.0123 [-0.0157, -0.0090]; 0.6001 -> 0.5877, ECE 0.0312 -> 0.0251 |
| 3, pooled | -0.0019 [-0.0051, +0.0014] | -0.0020 [-0.0052, +0.0013]; 0.5327 -> 0.5307 |

  Per cell after the correction (market + current / market + B): Kalshi 24 h 0.5277 / 0.5256, 6 h 0.5351 / 0.5328; Polymarket US 24 h 0.5193 / 0.5166, 6 h 0.5414 / 0.5407. Without the lineup it couldn't have known, both models are worse on first-ever matches, the current one more.
  The repeat of gate 3 counts as 5 more looks at 2026: about 483.
- The live feature code is also about 5 times faster now (form only for the teams and players in the matches), with identical output on 60 matches for both models.

**Gate 4 on the final code: PASS.** 417 of 417 series agree within 0.0000002 (rule: 0.001, at least 200 series). 39 unit tests pass; both dry runs (2026-07-21, 2026-08-05) pass with B as primary and the previous model as reference. Leaguepedia stand-in rows, four windows of 2026,
2,166 games: tower margin and league filled in every game; of the 2,121 games also in OE the league and winner always agree, the tower margin is the same in 88-100% and within 1 in 95-100%.

**All four gates passed: B is adopted for 2027** (`data/paper/strategy.json`, `docs/strategy_2027.md`). The previous model stays as the paired reference.
The new weights were fitted exactly as the old ones: the same script gives 0.7098 / 0.3628 for the previous model on Kalshi.

**H35 with B, run once (report only, not a reason for or against):** July-October 2026, all corrections of part L.

| Scope, venue | Current, published | Current, this code | B | CLV current / B | Same contract | Only current bets | Only B bets |
|---|---|---|---|---|---|---|---|
| Minor, Kalshi | 137, +23.3% | 145, +21.7% [+10.9, +33.2] | 146, +22.1% [+11.8, +32.2] | +3.0c / +3.4c | 106 | 38, +8.6% [-14.5, +31.5] | 39, +13.2% [-4.1, +29.5] |
| Minor, Polymarket US | 197, +41.7% | 207, +39.1% [+27.7, +49.9] | 198, +41.5% [+30.6, +52.6] | +10.1c / +12.2c | 158 | 45, +12.8% [-11.2, +35.8] | 36, +20.3% [-3.0, +43.0] |
| Major, Kalshi (diagnostic) | 41, -12.2% | 43, -6.1% [-29.6, +16.5] | 42, -15.0% [-37.4, +8.1] | +1.1c / +2.7c | 30 | 13, -9.3% | 12, -39.0% |
| Major, Polymarket US (diagnostic) | 51, +1.4% | 52, -3.7% [-27.6, +20.4] | 48, -0.4% [-24.7, +24.9] | +4.0c / +3.6c | 41 | 11, +6.2% | 7, +38.9% |

- The two models bet almost the same matches and earn almost the same. On the bets only one of them makes, no minor-league interval excludes 0. **Nothing here shows that B bets better.**
- "This code" differs from the published run because of the three model-input faults fixed above and the fixed roster rule.
- Looks at 2026: 24 rows here, about **507** in total.

**Part N, overnight job: rules, written before it runs (2026-12-23)**
- **B2, wider ranges.** 2022-23 only; never 2024-25 or 2026. Every prediction uses data as of the newest update usable 24 h before the start, trained monthly as in gate 1; slopes from earlier as-of predictions. New ranges: k_league 8-160, hl_team 1-6, hl_player 40-300,
  leaves 2-12; the other settings move only a little, inside their old ranges. First each of the four settings alone across its range, then random neighbours of B's two members (half-yearly refits), the best 25 of each in full.
  **Clear winner** (may run as a 2027 shadow, never replaces the model before the freeze): the pair chosen on one half of the weeks beats B on the other half by at least 0.001 on minor leagues, pooled over both directions, with the 90% interval below 0.
- **B3, extra leagues in the ratings.** Only when the Leaguepedia player rows are complete, 2022-23 only: B's ratings with and without games of competitions OE doesn't cover; the same training games, features and settings. Names are checked first: at least 95% of the players in games
  that both sources have must map to the same OE player, otherwise the test isn't run. Useful if minor-league log loss improves with the 90% interval below 0; series with a newcomer are reported apart.

**Overnight job: results (2026-12-24, 05:10; 2022-23 only, no new looks at 2026). Nothing runs as a shadow.**
- **B1:** all 72 months of player rows stored, none failed.
- **B2: no clear winner.** 13,164 trials (86 in full). Pair chosen on half the weeks, scored on the other half: -0.00081 [-0.00168, +0.00001], n 11,505; needed -0.001 with the interval below 0. The best pair on all weeks shows -0.00133, but it was chosen on the same matches.
  One setting at a time, the four edge settings gain at most 0.0002 (LightGBM, k_league 90) and 0.0004 (logistic, k_league 90): B's values were near the edge of the range but not cut off by it.
- **B3: not useful.** Names: 99.7% of players and 99.9% of teams match. 13,078 extra games. Minor -0.00044 [-0.00177, +0.00085] (n 11,505); with a newcomer -0.00106 [-0.00244, +0.00030] (n 6,513); without +0.00037 [-0.00169, +0.00238]. The direction fits the idea, but it isn't shown.

## Part O (2026-12-23): M2, futures. Rules written before any price is looked at

- **Question:** are tournament and split winner markets mispriced in a way that can be used? At most 5 looks at 2026, results to the shadow book at most.
- **Step 1, count only.** Per venue: winner events (tournament, split, season; two or more teams), how many have ended, price history, spread and volume. *Usable* = at least 90% of the event's outcomes by price have a quote or trade no older than 24 h on at least 10 days before
  the event is decided. **Fewer than 10 usable events over all venues: stop.** Events of one tournament on two venues count once for this limit.
- **Step 2, sums.** Only for complete, mutually exclusive sets (the venue says exactly one wins, or there is an "other" outcome and the outcomes cover the field). Hypothesis H43: buying every outcome costs less than $1 after fees, or selling every outcome brings more than $1 after fees, on real quotes
  (never on last trades or mid prices) at the same moment, and it lasts at least 30 minutes. Reported as a return per month until settlement, because the money is tied up.
- **Step 3, longshots.** Hypothesis H44: outcomes priced under 10c win less often than their price. One price per outcome: 7 days before the event's first match (or the first price after it). The interval resamples whole events, since only one outcome wins.
  Matters only if selling them beats spread, fee and tied-up money.
- **Step 4**, a bracket simulator with the match model, only if step 2 or 3 is promising.

**M2 results (2026-12-23). Closed: nothing usable, no simulator (step 4).**
- **Count:** winner events that have ended: Kalshi 3 with prices (Worlds, MSI, DCGI 2026), Polymarket US 2 (EWC, Worlds 2026), international Polymarket 24 with prices, 17 of them with a full field priced on 10 or more days and a settled winner. More than 10, so steps 2 and 3 were run.
  The history of the international events is a last price every 3 hours, not a quote.
- **H44, longshots: not shown, and hardly testable.** 46 outcomes under 10c, mean price 3.3c: 0 won, 1.5 expected (chance of 0 wins if the prices are right: about 22%; the resampled interval is meaningless with 0 wins). In 13 of the 17 events the first prices sum to 2.4-6.5
  instead of about 1: placeholder prices without a market behind them. Only four events look like real markets: Worlds 2024 (1.10), Worlds 2026 (1.05), MSI 2026 (1.06) and LEC Versus 2026 (1.24).
- **H43, complete sets, hourly quotes, fees included:**

| Event | Hours | Buy all: lowest | Sell all: median / highest | Sell all above $1 |
|---|---|---|---|---|
| Kalshi, Worlds 2026 (16) | 1,136 | $1.14 | 0.94 / 1.05 | 0.4% of hours, at most 3 h in a row |
| Kalshi, MSI 2026 (11) | 637 | $1.09 | 0.94 / 1.04 | 4.7%, at most 5 h |
| Kalshi, DCGI 2026 (12) | 460 | $1.05 | 0.74 / 0.96 | never |
| Polymarket US, EWC 2026 (16) | 123 | $8.75 | 0.11 / 1.31 | 4.1%, last day only |
| Polymarket US, Worlds 2026 (19) | 773 | $5.67 | 0.97 / 2.37 | 45%, but see below |

  Polymarket US shows display prices that go stale: 0.50 when nobody quotes, and bids above the ask (TES bid 0.48, ask 0.08 on October 19). 10% of the rows are crossed, and the answer depends on how they are read. Until October 28, selling the set brings a median of $1.13 as shown (85% of hours above $1), $1.04 with crossed bids lowered to the ask (68%), and $0.93 with crossed bids counted as no quote (11%). So this history can't settle it. Order sizes are unknown.
  By the letter of H43, Kalshi's MSI set did sell above $1 for longer than 30 minutes. It isn't worth pursuing: at best 3.7c on about $10 of NO contracts for three weeks (about 0.5% a month). A 4c gain on Polymarket US's 19 contracts would be about 0.2% a month on $18. Open 2027 events on international Polymarket: buying costs at least $1.11; selling brought more than $1 before fees for LCK 2027 Season (at most 1.016, 65% of snapshots, money tied up until autumn) and briefly for LPL 2027 Split 1 (1.007, 2%).
  *Corrected the same evening:* the first version of these notes gave $1.00-1.05 for Polymarket US without having calculated it, left out LPL Split 1, and called LEC Versus an international.
- **Looks at 2026: 5** (H44 one, two descriptive price bands, H43 on two venues), the cap.

## Part P (2026-12-23): M3, fan and region bias. Rules written before any outcome is looked at

- **Popularity of a team** = mean over its 2025 matches of log(1 + match volume), Polymarket series-winner markets, at least 3 matches. The previous year only, so never the same match. There is no 2024 volume, so 2025 can't be tested; everything is a look at 2026 (at most 3).
- **Sample:** 2026 series in which both teams have a popularity. One row per series: Kalshi's price if there is one, else Polymarket US, else international Polymarket; mid price 6 h before the start, at most 6 h old, no game in between.
- **H45 (look 1):** logistic regression of the outcome on logit(price) and the popularity difference (in standard deviations), no intercept. Popular teams are overpriced if its coefficient is negative with the 90% interval (whole match days resampled) below 0.
- **H46 (look 2):** the same at international events between teams of different regions, plus the difference in region popularity (mean of the region's teams). Overpriced if that coefficient's interval is below 0. Fewer than 60 such series: reported as too few, no verdict.
- **Does it matter (look 3, only if one of them holds):** the average mispricing in cents over the quarter of matches with the largest difference, against half the spread plus the fee. Smaller: noted and closed.

**M3 results (2026-12-23). Closed: no fan bias.**
- 74 teams have a 2025 popularity (263 Polymarket series). 644 series of 2026 on 235 days have both teams (632 at Kalshi's price).
- **H45: not shown.** Popularity difference: +0.000 [-0.155, +0.165] per standard deviation next to the price. At a 50% price the interval allows at most about 4c per standard deviation; the best estimate is zero.
- **H46: too few** international series between regions (43, minimum 60), not run. It can be tested again after the 2027 internationals, with 2026 volumes as popularity.
- Looks at 2026: 1. Total about **513**.
- Seen on the way, not a hypothesis: the weight on logit(price) is 0.80 [0.67, 0.95] in this sample of well-known teams, so favourites were priced somewhat too high in 2026. The blend already shrinks the price.

## Part Q (2026-12-24): research stop, new-year rehearsal, input alarm, audit

User's instructions of 2026-12-24. **Research stop:** no new betting tests on 2026 prices or results; bug checks only. New ideas: `docs/ideas_after_season_start.md`.
Looks at 2026 stay at about **513**. The overnight results are accepted: no extra shadow model for 2027. The wake test passed on 2026-12-24 on mains power.
Polymarket US support confirmed on 2026-12-23 that our use of the API is fine (the user has the reply).

**Rehearsal** (`scripts/rehearsal_2027.py`, `rehearsal_picks.py`): the real update steps and the real picks code in a copy of the project, at six moments from December 31 to
January 10. Matches and results are made up; teams and rosters are the real 2027 ones. The OE file is missing, then empty, then holds only LPL, then catches up, then falls four days behind.

Faults found and fixed (both models, all silent):
- Stand-in games that OE had published stayed in the data and counted twice (10 of 10 in the real tables of December 24: 3 CT, 7 HLL). The bridge compared with tables that already held its own copies.
- For the same reason stand-in games not yet in OE matched themselves and would have dropped out at every second update.
- Stand-in patch numbers were Leaguepedia's (26.24), not OE's (16.24). The gap is 10.0 in all 9,995 shared games; it is now learned from the newest 200.
- The season-opener guard took the year of today, not of the match: on December 31 it let January matches through.
- Short updates didn't rebuild the ratings that the patch input of the next match needs.

Result on the final code (341 matches predicted of 348 ahead):

| Moment | OE's 2027 file | Matches predicted | Skipped by the alarm | Lowest and highest probability |
|---|---|---|---|---|
| Dec 31 | none yet | 16 of 18 | 2 | 0.096, 0.890 |
| Jan 3 | none, stand-in games only | 63 of 66 | 5 | 0.078, 0.909 |
| Jan 4 | header only | 66 of 66 | 3 | 0.073, 0.870 |
| Jan 6 | LPL only | 66 of 66 | 0 | 0.138, 0.914 |
| Jan 8 | caught up | 64 of 66 | 0 | 0.131, 0.873 |
| Jan 10 | four days behind | 66 of 66 | 0 | 0.133, 0.929 |

- No probability outside 4-96%, none missing. The alarms are teams whose whole roster has left and whose new players aren't listed.
- Not predicted: a new team before its first game in the data; Oh My God (no game in 180 days, the limit for recognising a name); OpTic for one update on January 8, while its games were split between the
  provisional ID and OE's new one. All fail safe and end by themselves.
- Yearly reset: rating gaps shrink to 61% and 55% (the two parts of B) and 71% (reference) of their December size. Blend weights are those of `strategy.json`. The opener guard blocked every pick.
- An OE file holding only one newer league cuts off the other leagues' stand-in games (108 of 321 missing). The freshness guard blocked all 61 teams concerned. Left as it is.
- The first full run failed one check at two moments (the Oh My God and OpTic skips). The check was too strict, not the code; it now names these two cases, and those two moments were run again (picks only).
- Limits: made-up results, no market behaviour. First objectives, gold differences and wards of the made-up OE games are copied from real rows.
- Unchanged model: 127 of 127 series of May 2026 match the search code (largest difference 0.0000001). Both dry runs and all unit tests pass.

**Input alarm** (`lolbot.input_check`; guard 8). Baseline: first games of 30,827 series, 2022 to 2026-12-21. False alarms measured on inputs only (`scripts/alarm_rates.py`):
baseline 2022–25, 4,528 matches of 2026: a normally present input missing 0.57%, out of range 0.27%, either 0.84%. Career game counts may exceed the backtest by 30%, because their records are broken every year.
- **The gate 4 faults:** a missing patch result is caught (never missing in the backtest); an unplayed match counted as played is caught by the rest-days check. Lineup overlap 0 for an unknown
  lineup is a normal value and is caught only through the player inputs missing with it.
- **Rolling check** over the last 200 predictions. The first version (a binomial test) would have warned in 18 of 22 blocks of 2026, a 10% limit in 8; the limit is now 15% outside the backtest's middle 98%: 1 of 22 (January 1).
  Planted faults found: stuck at 0 and half missing in every input; three times too large in 41 of 47 (B) and 39 of 46 (reference).

**Audit** (`scripts/audit_strategy.py` -> `docs/freeze_audit_2027.md`): 53 rules and numbers. Mismatches fixed: the Polymarket US API fee wasn't logged although section 1 said so; two old look counts.
**Fingerprint** (`lolbot.freeze`, `docs/freeze_2027.json`): package versions and hashes of code, model settings, calibration, weights, strategy. The daily update warns after January 15.
Each daily update also recomputes the ten newest logged predictions, which catches a changed package that a hash wouldn't explain.

**Daily market-type check (2026-12-24, `lolbot.market_types`).** Kalshi defines 36 LoL series; the logger followed three. Most of the others (team kills, towers, first blood, dragons,
heralds, barons, spreads, scores) were used around Worlds 2026 and have no open market now. Open today: LEC Winter winner (KXLOL) and Worlds qualification (KXLOLQUALIFIERS), 40 markets each, not
logged until now. No player-kills, deaths or assists type exists on either venue. The logger now takes its list from the daily scan: a known type is logged at the latest an hour after its
first market opens, a brand-new one at the latest at the next daily update (12 hours).

## Part R (from 2026-12-24): improving the match model, player props

Rules (user): no 2026 results or prices; plan first; tune on 2022-23, confirm once on 2024-25; only information known 24 h before the match; minor leagues reported separately. Pass for R1 and R2:
minor-league log loss better with the 90% interval (whole match days resampled) below 0, calibration not worse. R3: no loss of accuracy. Nothing goes live before the user has seen the result.
**Caveat, written before any test:** 2024-25 has been the gate for more than 20 earlier ideas, so a narrow pass there is weak evidence.

### R3 plan: matches Oracle's Elixir never gets (written before running)

- **Cause of the blocks, from the code:** a stand-in game is used only if it started later than 2 days before OE's newest game. A match OE never gets is filled at first and dropped two days
  later; its teams then stay blocked until the match is 10 days old.
- **Change:** keep the stand-in row of every game in a covered competition that Leaguepedia has in full (ten players with role and champion, game length) and OE lacks, for the whole season.
  The guard itself stays: it already counts stand-in games as present.
- **Accuracy** (model B, as of 24 h before, `scripts/search/asof.py` tables). Affected matches = first games of series where a team has such a game in the 10 days before. On exactly these matches:
  log loss with the stand-in games in the data minus without them. 2022-23 first, as a check of the code; then 2024-25 once. **Pass:** the 90% interval on 2024-25 doesn't lie above 0 and
  its upper end is at most +0.005, minor leagues; all other matches change by at most 0.0005.
- **Is it safe to lift the block?** Also reported: how much worse affected matches are than the same teams' other matches, model with stand-ins. Description, no verdict.
- **Blocks recovered:** 2026 schedule and game data only, no prices and no results of predictions: share of minor-league matches the guard blocks when OE is complete, with the old and the new rule.
- **From January:** for each finished match, the time each source first has it, logged by the 10-minute watcher and the daily update.


**R3, found before the accuracy test (2026-12-24).** 2026 schedule and game lists only. The guard calls 314 covered matches missing although OE is complete: 60 are in OE under a second ID of the
same team, 56 are in full on Leaguepedia, 198 have no full scoreboard anywhere (mostly qualifiers). Minor-league matches blocked: 331 of 3,029 (10.9%) now; 325 (10.7%) with the stand-in rows kept;
260 (8.6%) if teams with two IDs are also recognised; 181 (6.0%) come from competitions OE doesn't cover and stay. So the stand-in rows alone recover little, the double IDs more.

**Added to the plan, before running:** arm "ids" = stand-in rows plus one ID per team: two OE team IDs (or an ID and a bare name) with exactly the same team name are joined when their games lie at most
180 days apart and they never met. Joined in the data, not only in the guard, because the team's form and rating otherwise miss those games. Accuracy: matches of 2022-23, then once 2024-25, in which a
team is touched by the joining, against the same matches in "base". Same pass rule as the stand-in rows.

**B1 plan: predict the starting lineups (written 2026-12-24, before any result).** Sources that post lineups early for EM, LPLOL, AL, NL, EBL, ROL or NLC: none found (searched again today). Some
organisers collect lineups the day before the match (EM rulebook 2024), but no public page that shows them was found.
- *Question.* For each team in a series, who starts game 1 in each role, using only what is known 24 h before the match (and our own data one hour after a game ends).
- *Data.* All Leaguepedia player rows 2020-25 (second divisions and leagues OE lacks included), OE's rows, and dated roster moves from 2019-07 on (the ones before 2023-10 fetched today; moves count from
  24 h after their date, as live). Tables as in R3 "base" with the older moves added.
- *Now ("now").* Last lineup plus the dated moves.
- *New.* Candidates per team and role: the present guess, everyone who started in the role in the team's last 20 games, players listed as joined, and players of a sister team (same organisation name, or 3
  or more shared players in 180 days) who played for the team before. A small boosted-tree model gives each candidate a chance to start from: recent start shares, starts in a row, days since the last start
  here and elsewhere, a newer game for another team, moves in and out, substitute status, the team's own rate of changes, days since the last match, days since the season's first match, league tier.
  Trained on earlier matches only, again every 6 months; chances add to 1 per role.
- *Arms.* (a) single best guess; (b) average of the prediction over the likely lineups (each role's swaps with a chance of 3% or more, as in H16); (c) control for b: the same weights shuffled between
  matches within year, side and role, among those with an alternative.
- *Reported.* Share of teams with all five right (now against new; minor, major, first 4 weeks), and log loss of series predictions with B unchanged.
- *Pass.* Tuned on 2022-23, then 2024-25 once: minor-league log loss difference with its 90% interval below 0, calibration error not worse, and for (b) also better than its control (90% interval below 0).
  Passing only by softening is not a lineup gain and doesn't count.

**B2 plan: start of season (written 2026-12-24, before any result).** Not H15 (which faded the team-form
inputs by roster overlap); these arms act on the ratings and on the uncertainty. The measurement is done on 2022-23 first; 2024-25 is described only after its one look.
- *First a measurement* (2022-25): log loss, calibration error and the log loss of a favourite-free guess, for the first 4 weeks of each league's split after a break of 21 days or more, by week, against the rest.
- *Arms*, all on the rating or its use, B's members retrained with them: (a) more weight on player ratings when k of 5 starters are new to the team: w = w0 + (w1 - w0) x k/5; (b) team rating pulled to its
  league's mean by the share of the roster that changed since the team's previous split instead of a fixed yearly amount; (c) more uncertainty: the series logit is multiplied by 1 - c x (mean share of new
  starters of the two teams), fading over each team's first 10 games. Values from a short list each, chosen on 2022-23 minor matches of the first 4 weeks; the best single arm or the best pair goes to 2024-25 once.
- *Pass.* As B1, on minor matches of the first 4 weeks, and all other minor matches not worse by more than 0.0005. The 4-week guard stays in 2027 either way; a pass runs as a shadow.

**C plan: player kills, deaths and assists (written 2026-12-24, before any result).** Side project in `lolbot.player_props`; nothing in the match-winner bot reads it. No prices anywhere.
- *Model, one map.* (1) Winner from our map chance. (2) Kills of winner and loser: negative-binomial counts whose means come from each team's kill rate in wins or losses, what the opponent gives up, the
  league's recent level, the patch's level and the map chance; a shared factor makes a map bloody or quiet for both teams and stands for the length of the game (kill rates enter per map; expected length enters
  through both teams' recent lengths). (3) Kills are shared out over the five players, deaths (the other team's kills plus executions) likewise, with shares from the player's recent share in wins or losses pulled to
  the position's normal, times what the opponent gives up to that position; shares vary from map to map (Dirichlet). (4) Assists: chance to assist on each kill of a team-mate, per player, varying per map.
  Recent form = averages with a half-life in games, tuned. Everything as of 24 h before the match, with the lineup assumed at that time.
- *Series.* The series-shape model gives the map chance per series draw; players keep a small series-wide factor. 10,000+ runs, so team-mates and opponents move together. Unplayed maps are a setting:
  "void" (needs all maps), "played" (counts what was played), "zero-out same as played" is not assumed; the user confirms the rule later.
- *Tests.* Tuned on 2022-23, 2024-25 once, 2026 player stats once. Scores: log score of the exact count (map 1), and over/under log loss at a stand-in line (median of the last 10, at .5), for map 1 and maps 1-2.
  Against (i) the last-10 average as a count distribution with fitted spread, (ii) the same adjusted for opponent and win chance. Calibration by position, league group, favourite/underdog. Joint check: correlation
  of team-mates' and opponents' counts, simulated against real, and how often 2-, 3- and 5-pick entries of stand-in lines hit against the simulated chance.
- *Pass.* Both scores better than (ii) with the 90% interval (by match day) below 0 for kills, deaths and assists, calibration slope 0.9-1.1. Beating stand-in lines doesn't show that real lines can be beaten:
  whoever sets real lines knows the lineups, the opponent and more.

### R3 result: PASSED, but it matters rarely (2026-12-24)

| Minor leagues, series log loss | 2022-23 | 2024-25 (one look) |
|---|---|---|
| Affected (a team's match missing from OE in the last 10 days) | 0.6257 -> 0.5920, -0.034 [-0.057, -0.010], n 114 | 0.5927 -> 0.4954, -0.097 [-0.134, -0.061], n 76 |
| Not affected | -0.0001 [-0.0005, +0.0004] | -0.0043 [-0.0073, -0.0018] |
| Major leagues | +0.0004 [+0.0000, +0.0006] | -0.0003 [-0.0009, +0.0003] |

- The 2024-25 gain looked too good, so it was checked for a leak (after the look; nothing was changed). No stand-in game has the ten champions of any OE game; the gain sits in teams with a filled game in
  their past and is nil for teams without one; it comes from tournaments OE skipped entirely in autumn 2023 (PRMP, NLC Aurora Open) that were played by the same teams a year later. 6 of 1,050
  stand-ins (all 2022) were duplicates with a champion recorded differently; they have the same kill/death/assist lines as OE's version. The live check now looks at those lines too.
- "Other matches change by at most 0.0005" (point value) fails in 2024-25 only in the good direction. In 2025, when OE lacked 2 covered games, the effect on all minor matches is -0.0005 [-0.0018, +0.0006].
- With the rows, affected matches are predicted as well as the same teams' other matches (0.592 against 0.591 in 2022-23; 0.495 against 0.571), so lifting the block is safe.
- **Blocks recovered: few.** 331 -> 325 of 3,029 minor matches of 2026. Larger: teams listed by bare name until OE gives them an ID (13 in 2026, e.g. Bubliki, Croatian Flair, Bamboo Juice) are two teams for
  the model. Joining them (`lolbot.team_ids`) with the rows: 331 -> 260 (10.9% -> 8.6%). 181 (6.0%) are due to competitions OE doesn't cover, rightly blocked.
- **Deviation from the plan:** the accuracy test of the joined names is not run. In 2020-25 only a few bare names qualify, far too few matches to measure anything; it is a repair of the data (one team, one history), not a model idea.
- State: both are written and tested but **switched off** (`data.KEEP_STAND_INS = None`; `team_ids` not used) until the user agrees. Source delays are logged since 2026-12-24 (`python -m lolbot.source_lag`).

**C, settings fixed on 2022-23 (before 2024-25).** Half-lives 25 games (player), 30 (team), 20 (league); weights of the normal 30 / 60 / 120; other outcome 0.7; opponent-by-position exponent 0.5; player factor in a
series 0.10. Results barely depend on them. Two repairs during tuning: the pace factor has its own strength for winner and loser (one common strength made counts too spread out), and deaths are shared out more evenly than by
chance. No other change after this line.

### C result: player kills, deaths, assists (2024-25 once, 2026 player stats once, no prices)

Lines = the assumed starter started and has 3+ earlier games (89% of assumed starters started). Difference in score against the stronger stand-in (last-10 average adjusted for opponent and win chance), 90% interval by match day:

| | 2024-25 count | 2024-25 over/under | 2026 count | 2026 over/under |
|---|---|---|---|---|
| Map 1 kills | -0.004 [-0.006, -0.002] | -0.005 [-0.006, -0.005] | -0.007 [-0.009, -0.004] | -0.007 [-0.008, -0.006] |
| Map 1 deaths | -0.016 [-0.018, -0.015] | -0.009 [-0.010, -0.008] | -0.020 [-0.023, -0.018] | -0.009 [-0.010, -0.008] |
| Map 1 assists | -0.024 [-0.026, -0.022] | -0.012 [-0.014, -0.011] | -0.024 [-0.027, -0.020] | -0.008 [-0.010, -0.007] |
| Maps 1-2 kills | **-0.002 [-0.005, +0.001]** | -0.008 [-0.009, -0.007] | **-0.003 [-0.007, +0.001]** | -0.011 [-0.013, -0.009] |
| Maps 1-2 deaths | -0.020 [-0.023, -0.018] | -0.012 [-0.013, -0.010] | -0.017 [-0.021, -0.013] | -0.010 [-0.012, -0.008] |
| Maps 1-2 assists | -0.015 [-0.019, -0.011] | -0.014 [-0.016, -0.013] | -0.021 [-0.025, -0.016] | -0.008 [-0.011, -0.006] |

Against the plain last-10 average the over/under gain is -0.020 to -0.047 everywhere.
- **Verdict by the written rule:** map 1 passes for all three stats. Maps 1-2 pass for deaths and assists; for kills the exact count is only level with the adjusted average (over/under is better).
- **Calibration slope** of over chances: 0.93-1.00 on map 1, 0.90-1.01 on maps 1-2 (rule 0.9-1.1); lowest by position: support deaths 0.85, bot deaths 0.87.
- **Weakness: too few overs.** Mean over chance against reality, maps 1-2: kills 0.481 / 0.509 (2024-25), 0.484 / 0.506 (2026); deaths 0.484 / 0.518, 0.475 / 0.505; assists 0.487 / 0.513, 0.501 / 0.515. Map 1: 1 to 2 points.
  Kill rates rose after the years the model leans on. Not repaired here, because that would tune on the test years; a running level correction is the first thing to try, on games from January 2027. Until then
  an "under" from this model needs about 3 points more than it shows.
- **Moving together** (simulated / multiplied single chances / real, map 1, 2026): bot kills + support assists over 34.1 / 23.7 / 35.1%; mid + bot kills over 26.2 / 21.5 / 26.3%; whole team over (5 picks) 13.2 / 3.6 / 13.0%.
  Correlations of team-mates and opponents agree within 0.05. Both mids over is underestimated (17.2 / 19.2 / 19.3%).
- **What this doesn't show.** Stand-in lines are the median of the last ten games. A real line knows the lineup, the opponent and the favourite, and moves. The hit rates at stand-in lines (65-72%) say nothing about
  hit rates at real lines, and beating stand-in lines doesn't prove real ones can be beaten. Pay-outs for entries of team-mates are also often cut because they move together.
- Maps 1-3 and 1-5 come from the same simulation but weren't scored separately. Looks at 2026 market results: unchanged (513); this was the one permitted look at 2026 player stats.

### R3, the repairs after the user's approval (2026-12-24): rule for joining, and how far other matches move

- **Rule (user).** Join a bare name to an OE ID only with at least 3 shared players, or if a clear roster move explains the change. Coded as: 3 shared players (tag before the name taken off), or at least 1 shared player and every
  new starter of the ID's first match listed as joining on Leaguepedia. 12 of 13 candidates join, all with 3 or more; Ground Zero Academy (2 shared) stays separate for the user. New cases go to `logs/team_joins.log` and the daily status.
- **Bug found while checking.** The join renamed every game ever played under the name. Bamboo Juice's 18 games of May-June 2025 had a mostly different roster and lie 240 days before the ones the evidence covers. Now only the
  stretch since the last break of more than 180 days counts and is joined (71 games instead of 89).
- **Movement elsewhere.** Compared map chances with and without each repair for matches it shouldn't affect; no results were read. Join (71 games), 4,380 matches of 2026 without a joined team: median 0.0007, 99% 0.0048, largest 0.0107. The first run (with the 18 games too many): median 0.0006, 99% 0.0045,
  largest 0.0124. Joined names alone: blocked minor matches 331 -> 288 of 3,029. Switched on 2026-12-24; the freshness guard follows a new join at once.
- **Stand-ins (filled matches), 2021-07 to 2025, 1,050 filled games:** matches without any link to a filled team or player (n 14,460): median 0.0010, 99% 0.012, 18 over 0.02, largest 0.086. With an indirect link up to 0.19.
  Causes: a new team starts from its league's level, which filled matches shift; the assumed lineup changes when a player turned up elsewhere; the trained model differs slightly. No bug found, but not "tiny" in the tail, so by the user's
  instruction it stays **off** (`KEEP_STAND_INS = None`) until they decide. Today it would change nothing: no covered match since December 1 is missing from OE.

### Part C, additions before January (2026-12-24)

- **Maps 1-3, description only (2024-25, nothing tuned; stand-in lines).** Over/under log loss against the adjusted last-10 average: best of 5 (1,407 matches): kills -0.007, deaths -0.008, assists -0.033; best of 3 with three maps played (1,675):
  -0.010, -0.019, -0.041; best of 3 counting played maps (4,611): -0.011, -0.020, -0.029. All nine 90% intervals below 0. The exact count is worse than that baseline for kills over three full maps (+0.020 [+0.011, +0.028]) and for deaths in
  a best of 3 (+0.009 [+0.001, +0.019]), so the spread of kill totals is a bit off. Too few overs again: said/real between 0.42/0.45 and 0.57/0.61, 1.3 to 3.8 points low in all nine cases.
  Slopes 0.86 (deaths, best of 5) to 1.01.
- **Running level correction.** Kills per game over what the model expected given the winner, and assists per kill likewise, all leagues together, exponentially weighted; deaths follow from kills. Grid of 12 on 2022-23 only (count log score per
  player line): best and frozen: half-life 150 games, weight 4,000 kills: -0.0020 [-0.0026, -0.0013]. The kills factor ranged from 0.94 to 1.05. Half-lives of 1,000 games and more gain almost nothing. It has not been scored on 2024-25 or 2026: the 2027 lines
  decide, next to the uncorrected model.
- **Frozen player model for 2027:** `docs/props_model_2027.json` (settings from 2022-23, coefficients fitted once on matches up to December 2026, as the monthly refits of the test did).
- **Entry tool:** `lolbot.prop_lines` (guide: `docs/props_entry.md`). The 300-line rule resamples whole matches and needs 60 matches.

### Backup (2026-12-24)

- `lolbot.backup`, as proposed: USB drive, AES-256-GCM, scrypt, key under the Windows sign-in, read back and compared, monthly test restore, 30 versions. Also copies `data/props` (typed-in lines). Waits for the drive letter.

### B2, addition to the plan, written before any B2 arm was scored (2026-12-24, 11:45 local)

- The measurement on 2022-23 showed only week 1 to be clearly worse, with a slope of 0.84. So the uncertainty arm also gets a factor k: the series logit times 1 - k in a league's first week, k in 0, .1, .2, .3, together with
  c (share of new starters) in 0, .1, .2, .3, .5. Chosen on 2022-23 with the other arms; one combination goes to the single 2024-25 look. The pass rules are unchanged.

### B1 and B2, choices made on 2022-23 (2026-12-24, 12:20 local, before any 2024-25 number)

- **B1:** all five starters of a minor-league team right: 75.4% -> 77.7% (players 88.6% -> 91.3%; first 4 weeks 70.5% -> 73.5%). Minor-league log loss, best guess: -0.0024 [-0.0043, -0.0006]. The average over likely lineups gains -0.0028, but its
  shuffled control gains nearly the same (average against control -0.0002 [-0.0006, +0.0001]). **Goes to 2024-25: the single best guess;** the average is shown beside it as planned and passes only if it beats its control.
  Knowing the true lineups would give -0.0114, so a guess recovers about a fifth.
- **B2: nothing to confirm.** All five rating variants lie within 0.0002 of today's model in the first 4 weeks of minor leagues; more uncertainty for new rosters makes it worse from the smallest step (+0.0004 to +0.012), damping week 1 too
  (+0.0001 to +0.0016). No arm goes to 2024-25; that look stays unused. The weak week 1 seen before was partly missing roster moves: with the older moves loaded its slope is 0.96 instead of 0.84.

### B1 result: PASSED, thinly (2026-12-24, the one 2024-25 look)

| 2024-25 | n | Log loss | Difference [90%, by match day] | ECE |
|---|---|---|---|---|
| Minor, best guess | 8,102 | 0.5836 -> 0.5809 | -0.0027 [-0.0054, -0.0002] | 0.0228 -> 0.0220 |
| Major, best guess | 2,908 | 0.5410 -> 0.5382 | -0.0028 [-0.0048, -0.0008] | 0.0219 -> 0.0230 |
| Minor, average over lineups against its shuffled control | 8,102 | 0.5805 -> 0.5801 | -0.0004 [-0.0008, +0.0001] | fails |
| Minor, true lineups (upper limit) | 8,102 | 0.5836 -> 0.5675 | -0.0161 [-0.0199, -0.0124] | |

- All five right, minor: 79.4% -> 81.4% of teams (players 90.3% -> 92.5%); first 4 weeks 75.5% -> 77.9%.
- By the pass rule the single best guess passes and the average doesn't. The interval only just excludes 0. (Losses here are 24 h before the match with older roster moves loaded; not the same set-up as the 0.5705 of the adoption gate.)
- Not live. The live code would need the candidate log and the lineup model added; the user decides: shadow or live by January 10, or not at all. The known-lineup row shows where the value is: a confirmed lineup is worth six times as much as a better guess.

## Part S (2026-12-24, evening): safety of the live code, full-week replay, line-up shadow

On the user's instruction after an outside read of `live.py`. No result, return or closing price of 2026 was computed: **looks stay at about 513**.

**A. Old schedule: the reviewer was right.** `picks()` never looked at the schedule's age and `run_paper_picks.ps1` ignored a failed refresh; after 12 h a match without a result left the busy guard as well. A missing file already meant no pick
and an unreadable one stopped the run, both without a line in ERRORS.txt. Now: time of the last successful refresh stored, no picks when it is missing or over 3 h old, and any guard that can't run blocks every match.
Found on the way and fixed: finished, forfeited or annulled matches could confirm a market; a match moved forward could be picked while being played; a missing best-of became Bo3; a result entered after 12 h was seen by neither guard (busy window
now 72 h); the task's 9-minute limit could stop a run during a Leaguepedia outage; two settlements at once could count a pick twice; a renamed price field gave silently no markets; the daily update was tied to winter time (one hour late from March 14).

**B. Failure tests:** `tests/test_failures.py`, 36 tests, one or more per case on the user's list, all in a temporary folder.

**C. Full-week replay** (`scripts/replay/`: `states.py`, `week.py`, `trace.py`, `compare.py`, `blocked.py`). The real `picks()` every 10 minutes from August 1 to 9 (1,296 runs), on 184 table states built with the real update code. Matches starting August 3-9
are compared with the bets of `h35_minor_b`. Assumed, because nobody recorded it in 2026: result on Leaguepedia 15 minutes after the end, scoreboard 45 minutes, OE two days behind, updates at 12:30 and 00:30 UTC plus short ones. Roster moves are today's list,
as in the backtest. Predictions are computed once per table state; 12 random runs without that shortcut were identical.

| | |
|---|---|
| Backtest bets / live picks | 61 / 47 |
| Both | **40, all on the same side**; 16 within 10 minutes; median 3 minutes later |
| Only the backtest | 21 |
| Only live | 7 |
| Entry cost, both | live 1.5c lower at the signal (the backtest adds 2 minutes and 1c); quoted price: median difference 0 |

Why they differ (24 at another time, 21 only backtest, 7 only live):
- *Live guards, 28.* Seven KeSPA Cup bets: new competition, first four weeks, which the backtest didn't exclude because it calls the KeSPA Cup minor. The others: a team still had a match to play or one whose result wasn't in the tables yet (the backtest assumes data 5
  minutes after the end of a match, and knows real start times); a Bo2; "Galions" on Kalshi, which is Galions Sharks. After the guard lifted, most were picked an hour later at nearly the same price; the rest had lost the edge.
- *Blend weights, 6.* The backtest used weights fitted on the months before August (Polymarket US 0.51 price / 0.44 model), live the frozen ones of all of 2026 (0.68 / 0.36), which trust the price more. This lowers the number of Polymarket US picks.
- *Price moved between :00 and :03, 5. Model chance, 3* (newer data live; at most 1.5 points in these).
- *Rules of the backtest, 10:* no quote younger than 10 minutes (3), match dropped because there was no quote 2 minutes after its first signal (4), window counted from the real instead of the listed start (2), match not in its data (1).
- Model chance at the same moment: median difference 0.3 points, 90% below 1.6. All differences above 20 points are the Galions case (blocked). Largest unblocked: 20 points, Lausanne v Zephyr, three new players on August 8; the stand-in row couldn't tell which "Asta" it was.
- **Lookalike names:** in competitions OE doesn't cover, the guards read "MT1 Esports" as T1, "The Bandits UK" as The Bandits and "Phoenix eSports" (Spain) as Team Phoenix, and block the real team's match. It can only cost picks (this week 2 minor-league bets and T1's). Not changed.

**No fault found that creates a wrong pick.** To expect in 2027: about a fifth to a quarter fewer picks than the backtest, 47 against 61 in this week.

**D. Fill check:** `live.fill_check`, 120 s after each pick, tried for 20 minutes; the later price is the main result (strategy 4, 5a, 5c).

**Per-league cut for stand-in games** (`data.LEAGUE_CUT_DAYS`): each league from 2 days before OE's newest game of that league, at most 14 days back.

| August 5 tables | Added games | Unrelated matches: median / 95% / largest | Matches of a team in an added game |
|---|---|---|---|
| as they were | 15 (AM) | 0.13 / 0.48 / 1.03 points (70) | none ahead |
| OE 10 days behind on LFL and NLC | 47 | 0.15 / 0.49 / 0.58 points (56) | 3.2 median, 9.3 largest (13) |
| for comparison: an ordinary full update | | 0.14 / 0.54 / 3.5 points (1,301) | |

Unrelated matches move as much as in any daily update (the trained part is fitted again whenever a game is added). No pick changed.

**Line-up shadow** (`lolbot.lineup_guess`): the candidate code moved into the package gives B1's rows again (17,598 of 17,598 identical); the model is B1's setting trained on all rows of 2021-25 and repeats B1's last fold exactly. Parity with the research on seven busy
updates each of March and September 2025: line-ups 416 of 416, series chances of 208 matches at most 1.1e-07 apart. The first run showed 12 of 208 off by up to 4 points: "players kept" for a team without any earlier game was 0 instead of 5 (shadow only, fixed), and the check
itself lacked the playoff flag.

**New-year rehearsal** (all six moments, line-up shadow on, per-league cut on): PASSED. The moment with only LPL games in OE's 2027 file, one cut for all against the cut per league: games missing 108 / 2 of 321, teams blocked 61 / 4. **Per-league cut switched on**
(the user's condition: small, safe, unrelated matches move a tiny amount). Both dry runs PASSED.

**Final checks of part S:** 132 unit tests; main-model parity 127 of 127 (May) and 78 of 78 (June), largest difference 1.3e-07; audit 66 rules, 0 mismatches; a real short update and an unlogged picks run on the finished code went through. Open for the user: exact names only
in the guards for competitions OE doesn't cover.
