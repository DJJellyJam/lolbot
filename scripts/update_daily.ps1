# Daily January routine (read-only): refresh data, rebuild tables, log paper picks.
# Run from the project root:  powershell -ExecutionPolicy Bypass -File scripts\update_daily.ps1
# Oracle's Elixir: if the Drive download fails ("quota exceeded"), save the 2027 CSV from
# oracleselixir.com/tools/downloads into data\oracles_elixir\ by hand first.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONPATH = "$root\src"
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\logs\update_daily.log"
New-Item -ItemType Directory -Force "$root\logs" | Out-Null
function Step($name, [string[]]$args_) {
    $t0 = Get-Date
    & $py -W ignore -m @args_ *>> $log
    $ok = $LASTEXITCODE
    $s = [int]((Get-Date) - $t0).TotalSeconds
    "{0:u}  {1,-28} exit {2}  {3}s" -f (Get-Date), $name, $ok, $s | Tee-Object -FilePath $log -Append
}
$since = (Get-Date).ToUniversalTime().AddDays(-14).ToString("yyyy-MM-dd")
Step "OE download 2027"        @("lolbot.oracles_elixir", "2027")
Step "processed tables"        @("lolbot.data")
Step "hybrid ratings"          @("lolbot.ratings", "--no-tune")
Step "features"                @("lolbot.features")
Step "patch features"          @("lolbot.extra_features", "patch")
Step "Leaguepedia roster moves" @("lolbot.leaguepedia", "rosterchanges", "--since", $since)
Step "Leaguepedia recent results" @("lolbot.leaguepedia", "recent")
Step "2027 team identity"      @("lolbot.identity")
Step "paper picks (no orders)" @("lolbot.live", "picks")
Step "settle paper picks"      @("lolbot.live", "settle")