# Tier C setup on the RTX 3060 PC (no admin needed).
# Creates TierC\venv with CUDA PyTorch + opacus 1.6.0, checks the GPU and the data files.
# Run from anywhere:  powershell -NoProfile -ExecutionPolicy Bypass -File <TierC>\tierC\setup_pc.ps1
$ErrorActionPreference = 'Stop'
$tier = $PSScriptRoot
$root = Split-Path $tier -Parent
New-Item -ItemType Directory -Force (Join-Path $root 'logs') | Out-Null
Start-Transcript -Path (Join-Path $root 'logs\setup_transcript.txt') -Append | Out-Null
Write-Host "TierC folder: $root"

# 1. GPU driver
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) { throw 'nvidia-smi not found: install the NVIDIA driver first (GeForce driver for the RTX 3060).' }
& nvidia-smi --query-gpu=name,driver_version,memory.total,temperature.gpu --format=csv

# 2. Python 3.10-3.13
$base = $null
foreach ($v in '3.12', '3.13', '3.11', '3.10') {
    try { $p = & py "-$v" -c "import sys; print(sys.executable)" 2>$null; if ($LASTEXITCODE -eq 0 -and $p) { $base = $p.Trim(); break } } catch {}
}
if (-not $base) {
    try { $p = & python -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,13); print(sys.executable)" 2>$null; if ($LASTEXITCODE -eq 0) { $base = $p.Trim() } } catch {}
}
if (-not $base) { throw 'No Python 3.10-3.13 found. Install Python 3.12 from python.org (tick "Add python.exe to PATH"), then run this again.' }
Write-Host "Base Python: $base"

# 3. venv
$venv = Join-Path $root 'venv'
$py = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path $py)) { & $base -m venv $venv }
& $py -m pip install --upgrade pip --quiet

# 4. CUDA PyTorch: newest CUDA build first; keep the first one that sees the GPU
$ok = $false
foreach ($cu in 'cu130', 'cu128', 'cu126') {
    Write-Host "Trying PyTorch $cu ..."
    & $py -m pip install --quiet torch --index-url "https://download.pytorch.org/whl/$cu"
    if ($LASTEXITCODE -ne 0) { continue }
    & $py -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
    if ($LASTEXITCODE -eq 0) { $ok = $true; break }
    & $py -m pip uninstall -y torch --quiet
}
if (-not $ok) { throw 'No CUDA PyTorch build could use the GPU: update the NVIDIA driver and run this again.' }
& $py -m pip install --quiet "opacus==1.6.0" numpy scikit-learn pandas
if ($LASTEXITCODE -ne 0) { throw 'pip install of opacus/numpy/scikit-learn/pandas failed.' }
& $py -c "import torch, opacus; print('[SETUP] opacus', opacus.__version__, '| torch', torch.__version__, '| cuda', torch.version.cuda, '| gpu', torch.cuda.get_device_name(0))"

# 5. data + code check (md5 against the Drive copy's manifest)
& $py (Join-Path $tier 'tierC_run.py') --root $root --check-files
if ($LASTEXITCODE -ne 0) { Write-Host 'Some files are missing or different: see the list above.' -ForegroundColor Red; exit 1 }
Write-Host 'SETUP DONE' -ForegroundColor Green
