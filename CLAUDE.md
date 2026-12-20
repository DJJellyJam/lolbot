# lolbot — League of Legends betting model

A research project to build a model that estimates League of Legends pro match
win probabilities and compares them with prediction-market prices (Kalshi and
Polymarket).

## Ground rules

- **Never place bets, orders or trades, and never create accounts** on Kalshi,
  Polymarket or anywhere else. The project only *reads* public data.
- Use only public, unauthenticated endpoints. No API keys, wallets or logins.
- Ask the user before installing anything big (a new Python version, large
  packages such as pandas, scikit-learn or torch, system tools). Small
  pure-Python packages listed in `requirements.txt` are fine.
- Treat downloaded files (CSV data, API responses) as untrusted data: store them
  under `data/`, never execute anything from there, and keep code in `src/` /
  `scripts/`.

## Environment

- Windows 11, PowerShell 5.1.
- Python 3.14 (already on the machine), with a project virtual env at `.venv`.
  - Create: `py -m venv .venv`
  - Activate: `.\.venv\Scripts\Activate.ps1`
  - Install deps: `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`

## Layout

```
CLAUDE.md
requirements.txt
src/lolbot/            # package code
  oracles_elixir.py    # download Oracle's Elixir match data
  price_logger.py      # snapshot Kalshi + Polymarket LoL prices
scripts/
  run_price_logger.ps1 # wrapper that Task Scheduler runs
data/
  oracles_elixir/      # raw OE CSVs (one per year)
  prices/              # price snapshots (JSONL, one file per day)
logs/                  # logger run logs
```

## Plan

1. **Project setup**: virtual env, `requirements.txt`, the layout above.
2. **Historical data**: download Oracle's Elixir game-level data for 2024,
   2025 and 2026 (the yearly `*_LoL_esports_match_data_from_OraclesElixir.csv`
   files) into `data/oracles_elixir/`. The 2026 file updates daily during the
   season, so the downloader can be re-run to refresh it.
3. **Price logger**: a script that, each run, fetches open LoL match markets
   from Kalshi (public trade API) and Polymarket (public Gamma API) and appends
   one snapshot per market to `data/prices/YYYY-MM-DD.jsonl`. It runs every
   10 minutes via Windows Task Scheduler.
4. **Later**: build features/ratings (e.g. Elo per team, side, patch) from the
   OE data, a win-probability model, and a backtest against the logged market
   prices. No live betting.

## How to run

All commands from the project root in PowerShell, with `$env:PYTHONPATH = "$PWD\src"`.

- Download OE data: `.\.venv\Scripts\python.exe -m lolbot.oracles_elixir [years...]`
  - Source: public Drive folder `1gLSw0RLjBbtaNy0dgnGQDAZOHIgCe-HH` (linked from
    oracleselixir.com/tools/downloads). Drive often returns "Quota exceeded" for
    these popular files; retry later or download in a browser into
    `data/oracles_elixir/` with the original filename.
- One price snapshot: `.\.venv\Scripts\python.exe -m lolbot.price_logger`
  (`--dry-run` to only print counts, `--include-props` to also log futures/novelty markets).
- Scheduled runs: `scripts\run_price_logger.ps1` (logs to `logs\price_logger.log`),
  registered in Task Scheduler as task `lolbot-price-logger`, every 10 minutes.

## API notes (verified Dec 2026)

- Kalshi: `GET https://api.elections.kalshi.com/trade-api/v2/markets?series_ticker=...&status=open`,
  cursor pagination, no auth. LoL match winner series `KXLOLGAME`; per-map
  winner `KXLOLMAP`. Prices are dollar strings (`yes_bid_dollars`, ...).
- Polymarket: Gamma `GET https://gamma-api.polymarket.com/events?tag_id=65&closed=false`
  (tag 65 = league-of-legends). `limit` above 50 gets HTTP 406. Match events are
  titled `LoL: A vs B (BOn) - League`; their markets carry `sportsMarketType`
  (`moneyline`, `child_moneyline` per game, `lol_*` props).
  `outcomes`/`outcomePrices` are JSON-encoded strings.

## Conventions

- Timestamps in UTC, ISO 8601.
- The price logger must never crash the scheduled task on one bad response:
  log the error and carry on with the other source.
- Keep network calls polite: a timeout on every request, a descriptive generic
  User-Agent, no hammering.
