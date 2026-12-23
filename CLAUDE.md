# lolbot — League of Legends betting model

A research project to build a model that estimates League of Legends pro match
win probabilities and compares them with prediction-market prices (Kalshi and
Polymarket).

## Ground rules

- **Never place bets, orders or trades, and never create accounts** on Kalshi,
  Polymarket or anywhere else. The project only *reads* public data.
- Use public, unauthenticated endpoints. No API keys, wallets or logins, **except** (rule
  change by the user, 2026-12-21) logins the user sets up themselves for **read-only data
  access**: the Google Drive API for Oracle's Elixir (scopes drive.readonly + drive.file;
  drive.file only for temporary copies of the OE files, deleted after download) and a
  Leaguepedia bot password. Never a
  betting/trading account. Their secrets live in `%USERPROFILE%\.lolbot\`, never in the repo
  (setup: `docs/automation_setup.md`). No keys lifted from websites (e.g. lolesports'
  shared x-api-key), and no scraping a site whose terms forbid it.
- Polymarket US (CFTC venue, available to the user) is a research venue alongside Kalshi;
  its fees and order books differ from international Polymarket.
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
  oracles_elixir.py    # download Oracle's Elixir match data (Drive API, then public link)
  gdrive.py            # read-only Google Drive API client (user's own OAuth sign-in)
  leaguepedia.py       # Leaguepedia Cargo client (optional bot-password sign-in)
  lp_bridge.py         # recent Leaguepedia games in OE format until OE catches up
  polyus.py            # Polymarket US LoL markets + 1-minute price history
  price_logger.py      # snapshot Kalshi + Polymarket + Polymarket US prices and depth
  daily.py             # scheduled daily update: steps, logs, freshness checks, ERRORS.txt
  ...                  # model, backtest and research modules (see docs/research_log.md)
scripts/
  run_price_logger.ps1 # wrapper that Task Scheduler runs (every 10 min)
  update_daily.ps1     # wrapper for the daily update task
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
- Scheduled runs (registered 2026-12-21 with the user's OK):
  - `lolbot-price-logger`: `scripts\run_price_logger.ps1` (`--include-props`), every 10
    minutes since 2026-12-22; logs to `logs\price_logger.log`.
  - `lolbot-update-watch`: `scripts\run_update_watch.ps1` -> `python -m lolbot.watch`, every 10
    minutes since 2026-12-23: reruns a failed or killed daily update, short update after a finished
    match. Log `logs\update_watch.log`.
  - `lolbot-daily-update`: `scripts\update_daily.ps1` -> `python -m lolbot.daily`, 07:30 and
    19:30 local. Problems go to `logs\ERRORS.txt` and `data\status\last_run.json`.
  - `lolbot-paper-picks` (registered 2026-12-22): `scripts\run_paper_picks.ps1`, every 10 minutes
    from 2027-01-02: Leaguepedia schedule (hourly), `live picks --min-lead 0.5 --max-lead 48` (first
    edge per series, H27), `settle` (hourly)
    (paper only; rules in `docs/strategy_2027.md`, frozen from 2027-01-15). Log `logs\paper_picks.log`.
- One-time sign-ins: `python -m lolbot.gdrive login`, and `%USERPROFILE%\.lolbot\leaguepedia.json`
  (see `docs/automation_setup.md`).

## API notes (verified Dec 2026)

- Polymarket US: public gateway `https://gateway.polymarket.us` (no key). LoL events:
  `GET /v1/events?seriesId=33`. Price history `GET /v1/price-history?symbol=<slug>&fidelity=1&timestamp.startTimestamp=..&timestamp.endTimestamp=..`
  (<= 24 h windows, ~1-minute points; longPrice = YES ask, shortPrice = NO ask). Book:
  `/v1/markets/{slug}/book`. Taker fee theta*p*(1-p), theta 0.11 (app, < $10k/month).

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
