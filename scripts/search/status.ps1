# Progress of the unattended search: newest log lines, trial count, processes, memory
$root = Split-Path (Split-Path $PSScriptRoot)
Get-Content "$root\logs\search\search.log" -Tail 6
"finished trials: " + (Get-Content "$root\data\search\trials.jsonl" | Measure-Object -Line).Lines
Get-Content "$root\logs\search\lp_history.log" -Tail 2
Get-Process python -ErrorAction SilentlyContinue | Group-Object PriorityClass | ForEach-Object { "$($_.Name): $($_.Count) python processes, $([int](($_.Group | Measure-Object WorkingSet64 -Sum).Sum/1MB)) MB" }
"free memory GB: " + [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,1) + ", CPU load %: " + (Get-CimInstance Win32_Processor).LoadPercentage
