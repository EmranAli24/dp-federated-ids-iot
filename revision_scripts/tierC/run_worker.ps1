# Tier C worker: runs the seeds in -Seeds one after another and restarts Python after a crash.
# Started at every boot by the scheduled task (admin_setup.ps1). Finished runs are skipped,
# an interrupted run resumes from its last checkpoint. Python writes its own log
# (logs\tierC\tierC_<variant>_s<seed>.log); this script logs to logs\tierC\worker.log.
param(
    [Parameter(Mandatory = $true)][ValidateSet('full', 'lite')][string]$Variant,
    [Parameter(Mandatory = $true)][string]$Seeds,      # e.g. "43" or "43,44"
    [int]$MaxRetries = 30
)
$tier = $PSScriptRoot
$root = Split-Path $tier -Parent
$py = Join-Path $root 'venv\Scripts\python.exe'
$logDir = Join-Path $root 'logs\tierC'
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir 'worker.log'
function Write-WorkerLog([string]$m) {
    Add-Content -Path $log -Value ('{0}  [{1} {2}] {3}' -f (Get-Date -Format s), $Variant, $Seeds, $m) -Encoding UTF8
}
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'

Write-WorkerLog 'worker started; waiting 60 s for the GPU driver'
Start-Sleep -Seconds 60
foreach ($s in ($Seeds -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })) {
    $tries = 0
    while ($true) {
        Write-WorkerLog "seed $s : start (try $($tries + 1))"
        & $py -u (Join-Path $tier 'tierC_run.py') --root $root --variant $Variant --seed $s *> $null
        $rc = $LASTEXITCODE
        Write-WorkerLog "seed $s : python exit code $rc"
        if ($rc -eq 0) { break }
        if ($rc -eq 3) { Write-WorkerLog "seed $s : already running in another process; this worker stops"; exit 3 }
        $tries++
        if ($tries -ge $MaxRetries) { Write-WorkerLog "seed $s : $MaxRetries failures; worker stops"; exit 1 }
        Start-Sleep -Seconds 120
    }
}
Write-WorkerLog 'worker finished all its seeds'
