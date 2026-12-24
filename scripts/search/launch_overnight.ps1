# Part N, B2 and B3: the overnight jobs with the frozen tables of the gates. Usage: launch_overnight.ps1 -Until 2026-12-24T06:30, or -Extra for the extra-leagues test
param([string]$Until, [switch]$Extra)
$root = Split-Path (Split-Path $PSScriptRoot)
$env:LOLBOT_SEARCH_PROC = "$root\data\search\proc26"; $env:LOLBOT_SEARCH_PREP = "$root\data\search\prep26"; $env:LOLBOT_SEARCH_END = "2027-01-01"
if ($Extra) { & "$PSScriptRoot\launch.ps1" -Name extra_leagues -Script extra_leagues.py -Arguments "wait" }
else { & "$PSScriptRoot\launch.ps1" -Name overnight -Script overnight.py -Arguments "search --until $Until" }
