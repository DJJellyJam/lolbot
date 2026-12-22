# lolbot: 2027 paper strategy (written before the season)

**Written:** 2026-12-22, after part F. **Frozen from:** 2027-01-15. After that date nothing
below changes without telling the user first, and every change is dated in this file and in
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

## 2. Guards (a match is logged but not picked when any applies)

1. **Freshness:** either team played after the last game in the model's data (OE plus
   Leaguepedia stand-in rows).
2. **Season opener:** the match's league started its 2027 season less than 4 weeks ago.
   Most of January is therefore logged, not picked.
3. **Regular-season Bo5** (H23): Bo5 outside playoffs is never picked.
4. **Team mapping:** a market whose teams don't map to one unambiguous OE team pair is
   skipped. Since part H the pair must also be **confirmed by the Leaguepedia schedule**: the
   same two teams within 6 h of the market's start, in a competition whose league is one of
   the teams' home leagues or an international/cup event. A market name with an academy
   marker (Youth, Academy, Challengers, …) maps only to a team whose own OE names have one,
   academy aliases never join a main team, and verified renames are listed in
   `live.MANUAL_NAMES` (LUA Gaming → LUA EClub).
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

- `python -m lolbot.live picks --min-lead 0.5 --max-lead 48` evaluates open markets starting
  0.5–48 h from now and writes `data/paper/considered.jsonl` and `picks.jsonl`;
  `python -m lolbot.live settle` scores them.
- **Run schedule:** Task Scheduler task `lolbot-paper-picks`, every 10 minutes from
  2027-01-02, evaluates matches starting 0.5–48 h from now (half stake beyond 24 h; `lead_h` is logged). Only the first pick per venue and
  series is logged. The Leaguepedia schedule and settlement refresh hourly. The twice-daily
  update no longer makes picks. Registered 2026-12-22 with the user's OK.
- The price logger (from 2027-01-02) records prices and order-book depth on Kalshi,
  Polymarket and Polymarket US every 10 minutes. Depth decides later whether Polymarket US
  picks could have been filled.

## 5. How it is judged

- **Expectation going in:** Kalshi about 0% per bet, possibly slightly negative (H30 failed:
  January–June showed no edge; July–October's conservative +18.8% may be specific to that
  period). 2026 market results have been looked at about 345 times. Few bets are expected in
  January–March (Kalshi listed few minor-league matches early in 2026, the opener guard skips
  each league's first 4 weeks), so the February review will have too few bets to judge; the
  April review is the first real read. Polymarket US: unknown until the
  depth logs show the size behind opening-book quotes; plan on the after-6-h figure at most.
- **Reported monthly** (in the status report): bets, ROI with a 90% bootstrap CI, units,
  closing-line value against the closing mid and against the closing bid, by venue and by
  league; picks skipped by each guard; and the look count.
- **Review dates:** end of February and end of April 2027 (April is the first with enough bets). A review can propose changes;
  they are told to the user before they apply, and the frozen track keeps running.
- **Before real money is even discussed** (not before the end-of-February review, H30 failed): at least 150 Kalshi paper bets, ROI CI above zero,
  CLV against the closing mid positive, and depth logs showing the bets could have been
  filled at the logged price.

## 5b. Execution notes (no rule change)

- Kalshi picks log `alt_route_cost` (NO on the opponent's market) next to the YES cost; the
  cheaper route saved 0.55¢ per bet in the backtest (H36).
- Kalshi's fee is rounded up per order, not per contract (fee-rounding doc; the fee PDF is
  still to read), about 0.4¢ per contract less than the backtest's per-contract bound at
  10+ contracts (H37). The backtest keeps the conservative bound.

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
- Any real-money discussion waits for the February review at the earliest.

## Change log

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
- 2026-12-22: **H35 adopted by the user**: entry window from 48 h instead of 24 h, half stake for entries 24–48 h before the start (`live.py`, `run_paper_picks.ps1`); section 5a (pending decision) removed.
- 2026-12-22: part I: look count 345, early-2027 expectation (few bets before April), H35 pending decision (5a), execution notes (5b), `alt_route_cost` logged.
