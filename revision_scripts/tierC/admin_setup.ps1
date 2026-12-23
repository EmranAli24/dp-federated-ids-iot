# Tier C admin setup (needs "Run as administrator"; the user approves the UAC prompt).
#  1. Power plan on mains: never sleep / hibernate / turn off disks; hibernation off.
#  2. One scheduled task per worker, started at every boot under YOUR account with normal
#     (non-admin) rights and no stored password (S4U: runs before anyone logs in, no network
#     access, which the runs do not need), so the runs continue by themselves after a power cut.
#     Not SYSTEM on purpose: the task runs scripts from a folder you can write to.
# Examples:
#   admin_setup.ps1 -Variant full -Workers "43","44"     (2 workers in parallel)
#   admin_setup.ps1 -Variant full -Workers "43,44"       (1 worker, seeds one after another)
#   admin_setup.ps1 -Variant full -Workers "43" -Start   (also start now)
param(
    [Parameter(Mandatory = $true)][ValidateSet('full', 'lite')][string]$Variant,
    [Parameter(Mandatory = $true)][string[]]$Workers,
    [switch]$Start
)
$ErrorActionPreference = 'Stop'
$id = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $id.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Run this as administrator.' }
$tier = $PSScriptRoot
$root = Split-Path $tier -Parent
New-Item -ItemType Directory -Force (Join-Path $root 'logs') | Out-Null
Start-Transcript -Path (Join-Path $root 'logs\admin_setup_transcript.txt') -Append | Out-Null
$me = $id.Identity.Name   # the account that opened this admin window
Write-Host "Tasks will run as: $me (normal rights). If this is a separate admin account, stop and ask." 

Write-Host '1. Power settings (on mains): sleep, hibernate, disk sleep = never; hibernation off'
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /change disk-timeout-ac 0
powercfg /hibernate off

Write-Host '2. Scheduled tasks'
Get-ScheduledTask -TaskName 'TierC_*' -ErrorAction SilentlyContinue | Unregister-ScheduledTask -Confirm:$false
foreach ($w in $Workers) {
    $seeds = ($w -split ',' | ForEach-Object { $_.Trim() }) -join ','
    $name = "TierC_${Variant}_s$($seeds -replace ',', '_')"
    $arg = "-NoProfile -ExecutionPolicy Bypass -File `"$tier\run_worker.ps1`" -Variant $Variant -Seeds `"$seeds`""
    $action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $arg -WorkingDirectory $root
    $trigger = New-ScheduledTaskTrigger -AtStartup
    $principal = New-ScheduledTaskPrincipal -UserId $me -LogonType S4U -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -StartWhenAvailable `
        -RestartCount 5 -RestartInterval (New-TimeSpan -Minutes 5)
    Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Force | Out-Null
    Write-Host "   registered $name  (seeds $seeds)"
    if ($Start) { Start-ScheduledTask -TaskName $name; Write-Host "   started $name" }
}
Get-ScheduledTask -TaskName 'TierC_*' | Select-Object TaskName, State | Format-Table -AutoSize
Stop-Transcript | Out-Null
