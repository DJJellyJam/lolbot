# Starts a search job detached from this window: hidden, below-normal priority, output to logs\search\<name>.log
param([string]$Name, [string]$Script, [string]$Arguments = "")
$root = Split-Path (Split-Path $PSScriptRoot)
$env:PYTHONPATH = "$root\src"; $env:PYTHONIOENCODING = "utf-8"
foreach ($v in "OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","LOKY_MAX_CPU_COUNT") { Set-Item "env:$v" "1" }
$p = Start-Process -FilePath "$root\.venv\Scripts\python.exe" -ArgumentList "-u -W ignore `"$root\scripts\search\$Script`" $Arguments" -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root\logs\search\$Name.log" -RedirectStandardError "$root\logs\search\$Name.err"
$p.PriorityClass = "BelowNormal"
"$Name pid $($p.Id)"
