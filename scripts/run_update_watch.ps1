# Update watcher (read-only, never trades). Task Scheduler task "lolbot-update-watch", every 10 minutes.
# Runs the daily update again when it failed, was killed or never ran, and a short update when
# Leaguepedia shows a finished match the model's data lacks. Log: logs\update_watch.log.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONPATH = "$root\src"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force "$root\logs" | Out-Null
# cmd redirection keeps the log UTF-8 (PowerShell 5.1's >> writes UTF-16).
cmd /c "`"$root\.venv\Scripts\python.exe`" -W ignore -m lolbot.watch >> `"$root\logs\update_watch.log`" 2>&1"
exit $LASTEXITCODE
