# Paper picks every 10 minutes (never trades). Task Scheduler task "lolbot-paper-picks".
# Entry rule (H27, docs/strategy_2027.md): evaluate open Kalshi / Polymarket / Polymarket US
# match markets starting 0.5-48 h from now (24-48 h at half stake, H35); the first time a series shows the edge it is
# picked (one pick per venue and series). Refreshes the Leaguepedia schedule hourly
# (freshness, busy-team, best-of and league guards), then settles finished picks.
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
# schedule_recent.json holds the time of the last SUCCESSFUL refresh. A failed refresh is tried again by every run; the picks
# themselves check that time (live.load_schedule): older than 3 hours or missing = matches are logged, no picks, and ERRORS.txt says why.
$stamp = "$root\data\leaguepedia\schedule_recent.json"
if (-not (Test-Path $stamp) -or ((Get-Date) - (Get-Item $stamp).LastWriteTime).TotalMinutes -gt 50) {
    $c = Invoke-Logged "lolbot.leaguepedia recent"
    if ($c -ne 0) { cmd /c "echo schedule refresh FAILED with exit code $c >> `"$log`"" }
}
$code = Invoke-Logged "lolbot.live picks --min-lead 0.5 --max-lead 48"
if ((Get-Date).Minute -lt 10) { $null = Invoke-Logged "lolbot.live settle" }
exit $code
