# Same as launch.ps1, but started by Windows itself (WMI), so closing the terminal or chat can't stop the job.
param([string]$Name, [string]$Script, [string]$Arguments = "")
$cmd = "powershell.exe -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$PSScriptRoot\launch.ps1`" -Name $Name -Script $Script -Arguments `"$Arguments`""
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd }
"$Name launcher returned $($r.ReturnValue)"
