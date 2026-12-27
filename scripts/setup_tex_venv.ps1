# Creates and populates the isolated Python 3.13 AI texturing worker virtual environment (.venv-tex)
# for Forge3D Milestone R2-A (Marigold-IID Lighting, Marigold-IID Appearance, MV-Adapter IG2MV SDXL).
# Does NOT touch D:\Forge3D\.venv, D:\Forge3D\.venv-ai, system Python, NVIDIA drivers, or download model weights.
# Strictly does NOT install nvdiffrast, cvcuda, pymeshlab, open3d, gradio, or spandrel.
[CmdletBinding()]
param(
    [switch]$ForceRecreate
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvDir = Join-Path $RepoRoot ".venv-tex"
$ReqFile = Join-Path $RepoRoot "requirements-tex.txt"

function Find-Python313 {
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        try {
            $exe = (& $pyLauncher.Source -3.13 -c "import sys; print(sys.executable)" 2>$null).Trim()
            if ($exe -and (Test-Path $exe)) {
                return $exe
            }
        } catch { }
    }

    $candidates = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"),
        (Join-Path $env:ProgramFiles "Python313\python.exe"),
        "C:\Python313\python.exe"
    )
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path $candidate)) {
            return $candidate
        }
    }

    throw "Python 3.13 (64-bit) was not found. Please install Python 3.13 from python.org."
}

$PythonExe = Find-Python313
Write-Host "Using base Python for texture AI worker: $PythonExe" -ForegroundColor Cyan
& $PythonExe --version

if ($ForceRecreate -and (Test-Path $VenvDir)) {
    Write-Host "Removing existing texture AI virtual environment: $VenvDir" -ForegroundColor Yellow
    Remove-Item -Recurse -Force $VenvDir
}

if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
    Write-Host "Creating isolated texture AI virtual environment at $VenvDir ..." -ForegroundColor Cyan
    & $PythonExe -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create texture AI virtual environment."
    }
} else {
    Write-Host "Texture AI virtual environment already exists at $VenvDir" -ForegroundColor Green
}

$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
Write-Host "Upgrading pip, setuptools, and wheel ..." -ForegroundColor Cyan
& $VenvPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) {
    throw "Failed to upgrade pip/setuptools/wheel."
}

Write-Host "Installing PyTorch + torchvision (CUDA 12.6 wheels) ..." -ForegroundColor Cyan
& $VenvPython -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install PyTorch CUDA 12.6 wheels."
}

Write-Host "Installing pure-Python texture AI dependencies from requirements-tex.txt ..." -ForegroundColor Cyan
& $VenvPython -m pip install -r $ReqFile
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install requirements-tex.txt."
}

Write-Host "Installing MV-Adapter pure-Python diffusion modules (--no-deps, NO nvdiffrast/cvcuda) ..." -ForegroundColor Cyan
$TmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("forge3d_mvadapter_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
$ZipPath = Join-Path $TmpRoot "MV-Adapter-main.zip"
New-Item -ItemType Directory -Path $TmpRoot -Force | Out-Null
try {
    $ProgressPreference = "SilentlyContinue"
    Invoke-WebRequest -Uri "https://github.com/huanngzh/MV-Adapter/archive/refs/heads/main.zip" -OutFile $ZipPath -UseBasicParsing
    Expand-Archive -Path $ZipPath -DestinationPath $TmpRoot -Force
    $SrcDir = Join-Path $TmpRoot "MV-Adapter-main"
    if (-not (Test-Path (Join-Path $SrcDir "setup.py"))) {
        throw "Extracted MV-Adapter archive missing setup.py at $SrcDir"
    }
    & $VenvPython -m pip install --no-deps $SrcDir
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install MV-Adapter from source archive."
    }
} finally {
    if (Test-Path $TmpRoot) {
        Remove-Item -Recurse -Force $TmpRoot -ErrorAction SilentlyContinue
    }
}

Write-Host "Verifying texture AI worker environment (NO model weights downloaded) ..." -ForegroundColor Cyan
& $VenvPython -c "import torch, torchvision, diffusers, transformers, accelerate, safetensors, einops, omegaconf, cv2, PIL, yaml, psutil; from diffusers import MarigoldIntrinsicsPipeline; from mvadapter.pipelines.pipeline_mvadapter_i2mv_sdxl import MVAdapterI2MVSDXLPipeline; from mvadapter.models.attention_processor import DecoupledMVRowColSelfAttnProcessor2_0; from mvadapter.schedulers.scheduling_shift_snr import ShiftSNRScheduler; cuda = torch.cuda.is_available(); name = torch.cuda.get_device_name(0) if cuda else 'CPU'; print('TEX_ENV_OK', torch.__version__, 'diffusers=' + diffusers.__version__, 'transformers=' + transformers.__version__, 'CUDA=' + str(cuda), name); raise SystemExit(0 if cuda else 2)"
if ($LASTEXITCODE -ne 0) {
    throw "Texture AI worker environment verification failed (exit $LASTEXITCODE)."
}
Write-Host "Forge3D isolated texture AI worker environment (.venv-tex) is ready." -ForegroundColor Green
