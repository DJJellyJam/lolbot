# Hourly paper picks (never trades). Task Scheduler task "lolbot-paper-picks" runs this.
# Refreshes the Leaguepedia schedule (freshness guard, best-of, league), then evaluates open
# Kalshi / Polymarket / Polymarket US match markets starting 5.5-6.5 h from now, so each
# match is decided once, about 6 h before its start (docs/strategy_2027.md), then settles.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONPATH = "$root\src"
$env:PYTHONIOENCODING = "utf-8"
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\logs\paper_picks.log"
New-Item -ItemType Directory -Force "$root\logs" | Out-Null
# cmd redirection keeps the log UTF-8 (PowerShell 5.1's >> writes UTF-16).
function Invoke-Logged([string]$args_) { cmd /c "`"$py`" -W ignore -m $args_ >> `"$log`" 2>&1"; return $LASTEXITCODE }
cmd /c "echo === %DATE% %TIME% local === >> `"$log`""
$null = Invoke-Logged "lolbot.leaguepedia recent"
$code = Invoke-Logged "lolbot.live picks --min-lead 5.5 --max-lead 6.5"
$null = Invoke-Logged "lolbot.live settle"
exit $code
