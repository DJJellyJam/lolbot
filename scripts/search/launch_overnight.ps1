# Part N, B2: the overnight search with the frozen tables of the gates (see overnight.py). Usage: launch_overnight.ps1 -Until 2026-12-24T06:30
param([string]$Until)
$root = Split-Path (Split-Path $PSScriptRoot)
$env:LOLBOT_SEARCH_PROC = "$root\data\search\proc26"; $env:LOLBOT_SEARCH_PREP = "$root\data\search\prep26"; $env:LOLBOT_SEARCH_END = "2027-01-01"
& "$PSScriptRoot\launch.ps1" -Name overnight -Script overnight.py -Arguments "search --until $Until"
