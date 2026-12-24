# Player lines: how to enter them (side project, paper only)

You type the lines in, or give Claude a screenshot in the chat. Nothing in this project opens PrizePicks.

1. `python -m lolbot.prop_lines template` makes `data\props\enter.csv`. One row per line:

| Column | Example | Note |
|---|---|---|
| entry | A | rows with the same text are one entry; a new text for every new entry |
| player, team | Caps, G2 Esports | |
| stat | kills | kills, deaths or assists |
| maps | 1-2 | 1, 1-2, 1-3 or 1-5. Excel turns 1-2 into a date: format the column as text |
| line | 7.5 | |
| pick | over | over, under, or blank if you only want it logged |
| type, payout | power, 3 | **the payout actually offered.** Flex: `3:2.25;2:1.25` (3 hits pay 2.25, 2 hits pay 1.25) |
| lineup_confirmed | no | yes only if you have seen the starting lineup |
| opponent, start, best_of | | only if the match isn't on the schedule; start in UTC |

2. `python -m lolbot.prop_lines add` shows and saves the chances; `--dry-run` only shows them. Enter lines **before the match starts**: later ones are kept but never count.
   Lines without a chance (unknown player, brand-new team) are kept as typed in `data\props\unpriced.jsonl`.
3. Finished matches are graded by the daily update. `python -m lolbot.prop_lines report` shows the state of the 300-line rule.

**What is shown.** The chance of over and under from two versions side by side, the frozen model and the same model with the running level correction. The 2027 games decide which is better.
For maps that may not be played, both possible rules are shown and marked UNCONFIRMED until the scoring chart is here: "void" (no result unless all maps are played) and "played" (only played maps count).

**The rule before any real-money suggestion.** At least 300 graded lines from at least 60 different matches, and the picks beat their break-even with the whole 90% interval above it, resampled by match.
