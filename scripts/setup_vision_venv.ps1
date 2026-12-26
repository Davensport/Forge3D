# Optional setup for isolated D:\Forge3D\.venv-vision (Python 3.13) for Transformers Qwen3-VL backend.
# Preserves D:\Forge3D\.venv and D:\Forge3D\.venv-ai untouched. Does NOT download model weights.
param(
    [switch]$ForceRecreate
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvDir = Join-Path $RepoRoot ".venv-vision"

if ($ForceRecreate -and (Test-Path $VenvDir)) {
    Remove-Item -Recurse -Force $VenvDir
}

$Py313 = & py -3.13 -c "import sys; print(sys.executable)" 2>$null
if (-not $Py313) {
    throw "Python 3.13 not found via 'py -3.13'."
}

if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
    Write-Host "Creating isolated .venv-vision using $Py313 ..."
    & $Py313 -m venv $VenvDir
}

$VPy = Join-Path $VenvDir "Scripts\python.exe"
& $VPy -m pip install --upgrade pip
& $VPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
& $VPy -m pip install -r (Join-Path $RepoRoot "requirements-vision.txt")
& $VPy -c "import torch, transformers; print('CUDA:', torch.cuda.is_available(), 'transformers:', transformers.__version__, 'Qwen3VL:', hasattr(transformers, 'Qwen3VLForConditionalGeneration'))"
Write-Host "Done. No model weights were downloaded."
