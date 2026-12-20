# Runs one price-logger snapshot. Windows Task Scheduler calls this every 10 minutes.
# Output is appended to logs\price_logger.log.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "py" }
$logDir = Join-Path $root "logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$env:PYTHONPATH = Join-Path $root "src"
Set-Location $root
& $py -m lolbot.price_logger *>> (Join-Path $logDir "price_logger.log")
exit $LASTEXITCODE
