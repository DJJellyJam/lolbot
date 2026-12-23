# Did the scheduled tasks run while the laptop slept? Read-only.
# For every standby period of 12 minutes or more since -Days: on mains or battery, and which task runs
# started inside it. PASS needs one period on mains power with price-logger runs at least every 25 minutes.
#   powershell -ExecutionPolicy Bypass -File scripts\wake_check.ps1 [-Days 7]
param([int]$Days = 7)
$root = Split-Path -Parent $PSScriptRoot
$runs = Get-Content "$root\data\status\runs.jsonl" | ForEach-Object { try { $_ | ConvertFrom-Json } catch {} } |
    ForEach-Object { [pscustomobject]@{ task = $_.task; t = ([datetimeoffset]$_.start).LocalDateTime; battery = $_.battery; ok = $_.ok } }
$ev = Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='Microsoft-Windows-Kernel-Power'; Id=506,507; StartTime=(Get-Date).AddDays(-$Days)} | Sort-Object TimeCreated, RecordId
$from = $null; $pass = $false; $n = 0
foreach ($e in $ev) {
    if ($e.Id -eq 506) { if (-not $from) { $from = $e.TimeCreated }; continue }
    if (-not $from) { continue }
    $a = $from; $b = $e.TimeCreated; $from = $null
    if (($b - $a).TotalMinutes -lt 12) { continue }
    $n++
    $in = @($runs | Where-Object { $_.t -gt $a.AddMinutes(1) -and $_.t -lt $b.AddSeconds(-30) })
    $lg = @($in | Where-Object { $_.task -eq 'price-logger' } | Sort-Object t)
    $pts = @($a) + @($lg | ForEach-Object { $_.t }) + @($b); $gap = 0
    for ($i = 1; $i -lt $pts.Count; $i++) { $gap = [math]::Max($gap, ($pts[$i] - $pts[$i-1]).TotalMinutes) }
    $power = if (-not $in) { 'unknown power (no run)' } elseif (@($in | Where-Object { $_.battery }).Count) { 'battery' } else { 'mains' }
    $good = $power -eq 'mains' -and $gap -le 25; $pass = $pass -or $good
    '{0:MM-dd HH:mm} to {1:MM-dd HH:mm} ({2:N0} min), {3}: {4} task runs inside, longest logger gap {5:N0} min{6}' -f $a, $b, ($b - $a).TotalMinutes, $power, $in.Count, $gap, $(if ($good) { '  <- works' } else { '' })
}
if (-not $n) { 'No standby period of 12 minutes or more.' }
if ($pass) { 'WAKE TEST PASSED' } else { 'WAKE TEST NOT PROVEN YET: with the charger in, close the lid for 30 minutes, open it, run this again.' }
