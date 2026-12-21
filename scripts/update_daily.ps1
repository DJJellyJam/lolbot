# Daily data update (read-only, never trades). Task Scheduler task "lolbot-daily-update"
# runs this; it can also be run by hand from the project root:
#   powershell -ExecutionPolicy Bypass -File scripts\update_daily.ps1
# All steps, logging, freshness checks and logs\ERRORS.txt are in src\lolbot\daily.py.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONPATH = "$root\src"
$env:PYTHONIOENCODING = "utf-8"
$py = "$root\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force "$root\logs" | Out-Null
& $py -W ignore -m lolbot.daily *>> "$root\logs\update_daily.log"
exit $LASTEXITCODE
