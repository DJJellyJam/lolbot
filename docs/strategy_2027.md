# lolbot: 2027 paper strategy (written before the season)

**Written:** 2026-12-22, after part F. **Frozen from:** 2027-01-15. After that date nothing
below changes without telling the user first, and every change is dated in this file and in
`docs/research_log.md`. The frozen version keeps running as the reference track even if a
variant is added.

**Paper only.** No orders, no accounts, no real money. Real money would need the user's
explicit decision, a change to the ground rules, and hard loss and stake limits.

## 1. What is bet

| | Kalshi (primary) | Polymarket US (second track) |
|---|---|---|
| Market | `KXLOLGAME` series winner | LoL series winner (`esports_match_winner` / `moneyline`) |
| Price paid | ask + Kalshi taker fee ceil(0.07·p·(1−p)) | ask + taker fee 0.11·p·(1−p) (app rate, conservative; the API rate 0.0695 is recorded too) |
| Probability | blend of market mid and model, on logits: 0.710·mid + 0.363·model | 0.736·mid + 0.328·model |
| Scope | minor leagues only (not in `evaluate.MAJOR_LEAGUES`) | same |
| Minimum edge | 6¢ after the fee | same |
| Price limits | all-in cost between 2¢ and 98¢ | same, and a bid–ask spread of 15¢ or less |
| Sides | the YES side of each team's market | both sides (YES ask or NO ask) |

- **Model:** `trpr` (live training on all games before the run), calibrated with the
  per-best-of side-neutral Platt fitted on 2024–25 (`trprroster`). Roster moves and patch
  features computed live. No refits of the model's inputs during the season.
- **Blend weights:** the values in `data/paper/strategy.json` (created 2026-12-21, fitted on
  Jan–Nov 2026). Not refitted monthly; frozen for the season.
- **Timing (H27, part G):** markets are checked every 10 minutes from 24 h to 30 minutes
  before the start; a series is picked the first time the edge is 6¢ or more, then never
  again on that venue. Backtest Jul–Oct 2026: Kalshi +26% on 151 bets (fixed 6 h: +8% on 63),
  Polymarket US +45% on 260 (fixed 6 h: +36% on 117). See the research log for the checks
  and the remaining doubts about the size of the edge.
- **Stake (for reporting only):** quarter Kelly, capped at 5% of a notional 100-unit
  bankroll. ROI is reported per bet at 1 unit as well.
- The two venues are separate tracks. A series can be picked on both; each is scored on its
  own. A "best of both" view is computed afterwards for research, not as a rule.

## 2. Guards (a match is logged but not picked when any applies)

1. **Freshness:** either team played after the last game in the model's data (OE plus
   Leaguepedia stand-in rows).
2. **Season opener:** the match's league started its 2027 season less than 4 weeks ago.
   Most of January is therefore logged, not picked.
3. **Regular-season Bo5** (H23): Bo5 outside playoffs is never picked.
4. **Team mapping:** a market whose teams don't map to one unambiguous OE team pair is
   skipped. Since part H the pair must also be **confirmed by the Leaguepedia schedule**: the same two teams within 6 h of the market's start, in a competition whose
   league is one of the teams' home leagues or an international/cup event.
5. **League:** the match's league is the Leaguepedia tournament's league (part F fix), else
   the team's home league. Competitions OE doesn't cover get no stand-in rows, so their
   teams trip the freshness guard.
6. **Busy team (H27):** either team has another match on the Leaguepedia schedule before
   this one. The prediction would be out of date by the start.

## 3. What is not in the strategy (tested and not adopted)

- Best execution across venues (H19), the two-venue blend (H24), the divergence filter
  (H25), follow the leader (H26), cross-venue arbitrage (H20).
- Per-map markets, props, games totals and handicaps, Polymarket (international) bets,
  limit orders, exits before settlement, lineup-based models.
- International Polymarket prices are still logged and picked for research, but they are
  not part of the evaluation (assumed costs, not available to the user).

## 4. Running it

- `python -m lolbot.live picks` evaluates open markets starting 4–8 h from now and writes
  `data/paper/considered.jsonl` and `picks.jsonl`; `python -m lolbot.live settle` scores them.
- **Run schedule:** Task Scheduler task `lolbot-paper-picks`, every 10 minutes from
  2027-01-02, evaluates matches starting 0.5–24 h from now. Only the first pick per venue and
  series is logged. The Leaguepedia schedule and settlement refresh hourly. The twice-daily
  update no longer makes picks. Registered 2026-12-22 with the user's OK.
- The price logger (from 2027-01-02) records prices and order-book depth on Kalshi,
  Polymarket and Polymarket US every 10 minutes. Depth decides later whether Polymarket US
  picks could have been filled.

## 5. How it is judged

- **Expectation going in:** about 0% to +4% per bet on Kalshi (latest full quarter of
  2026). The full 2026 backtest figure (+8.3%) has been looked at about 245 times and is not
  the benchmark.
- **Reported monthly** (in the status report): bets, ROI with a 90% bootstrap CI, units,
  closing-line value against the closing mid and against the closing bid, by venue and by
  league; picks skipped by each guard; and the look count.
- **Review dates:** end of February and end of April 2027. A review can propose changes;
  they are told to the user before they apply, and the frozen track keeps running.
- **Before real money is even discussed:** at least 150 Kalshi paper bets, ROI CI above zero,
  CLV against the closing mid positive, and depth logs showing the bets could have been
  filled at the logged price.

## Change log

- 2026-12-22: written (part F). Frozen from 2027-01-15.
- 2026-12-22: hourly picks task registered (section 4); first pick per market kept.
- 2026-12-22: entry timing changed to "first 6¢ edge from 24 h to 30 min before" (H27 passed),
  10-minute runs, busy-team guard added.
- 2026-12-22: part H schedule confirmation added to guard 4 (an academy-name guard was tried and dropped: it made mapping worse).
