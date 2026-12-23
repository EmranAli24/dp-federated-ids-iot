# Stop Tier C safely (run as administrator: changing scheduled tasks needs it).
# Stopping is always safe: every run resumes from its last checkpoint.
#   stop_tierC.ps1            stop now; the tasks still start again at the next boot
#   stop_tierC.ps1 -Disable   stop now and do NOT start at boot any more (until -Enable)
#   stop_tierC.ps1 -Enable    allow the tasks to start at boot again (does not start them)
param([switch]$Disable, [switch]$Enable)
$ErrorActionPreference = 'Continue'
if ($Enable) { Get-ScheduledTask -TaskName 'TierC_*' | Enable-ScheduledTask | Out-Null; Write-Host 'Tasks enabled.'; exit 0 }
Get-ScheduledTask -TaskName 'TierC_*' | Stop-ScheduledTask
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -like '*tierC_run.py*' } |
    ForEach-Object { Write-Host "stopping python pid $($_.ProcessId)"; Stop-Process -Id $_.ProcessId -Force }
if ($Disable) { Get-ScheduledTask -TaskName 'TierC_*' | Disable-ScheduledTask | Out-Null; Write-Host 'Tasks disabled.' }
Get-ScheduledTask -TaskName 'TierC_*' | Select-Object TaskName, State | Format-Table -AutoSize
