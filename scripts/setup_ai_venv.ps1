# Creates and populates the isolated Python 3.13 AI inference virtual environment (.venv-ai)
# for Forge3D Phase 2 (Hunyuan3D-2mv local geometry generation).
# Does NOT touch D:\Forge3D\.venv, system Python, NVIDIA drivers, or download any model weights.
[CmdletBinding()]
param(
    [switch]$ForceRecreate
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvDir = Join-Path $RepoRoot ".venv-ai"
$ReqFile = Join-Path $RepoRoot "requirements-ai.txt"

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

    if ($pyLauncher) {
        foreach ($ver in @("-3.12", "-3.11")) {
            try {
                $exe = (& $pyLauncher.Source $ver -c "import sys; print(sys.executable)" 2>$null).Trim()
                if ($exe -and (Test-Path $exe)) {
                    Write-Warning "Python 3.13 not found; falling back to $ver ($exe)."
                    return $exe
                }
            } catch { }
        }
    }

    throw "Compatible Python (3.11-3.13) was not found. Please install Python 3.13 (64-bit) from python.org."
}

$PythonExe = Find-Python313
Write-Host "Using base Python for AI worker: $PythonExe" -ForegroundColor Cyan
& $PythonExe --version

if ($ForceRecreate -and (Test-Path $VenvDir)) {
    Write-Host "Removing existing AI virtual environment: $VenvDir" -ForegroundColor Yellow
    Remove-Item -Recurse -Force $VenvDir
}

if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
    Write-Host "Creating isolated AI virtual environment at $VenvDir ..." -ForegroundColor Cyan
    & $PythonExe -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create AI virtual environment."
    }
} else {
    Write-Host "AI virtual environment already exists at $VenvDir" -ForegroundColor Green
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

Write-Host "Installing Hunyuan3D-2mv shapegen dependencies from requirements-ai.txt ..." -ForegroundColor Cyan
& $VenvPython -m pip install -r $ReqFile
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install requirements-ai.txt."
}

Write-Host "Installing hy3dgen (official Tencent-Hunyuan/Hunyuan3D-2 source, --no-deps) ..." -ForegroundColor Cyan
$TmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("forge3d_hy3dgen_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
$ZipPath = Join-Path $TmpRoot "Hunyuan3D-2-main.zip"
New-Item -ItemType Directory -Path $TmpRoot -Force | Out-Null
try {
    $ProgressPreference = "SilentlyContinue"
    Invoke-WebRequest -Uri "https://github.com/Tencent-Hunyuan/Hunyuan3D-2/archive/refs/heads/main.zip" -OutFile $ZipPath -UseBasicParsing
    Expand-Archive -Path $ZipPath -DestinationPath $TmpRoot -Force
    $SrcDir = Join-Path $TmpRoot "Hunyuan3D-2-main"
    if (-not (Test-Path (Join-Path $SrcDir "setup.py"))) {
        throw "Extracted Hunyuan3D-2 archive missing setup.py at $SrcDir"
    }
    & $VenvPython -m pip install --no-deps $SrcDir
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install hy3dgen from source archive."
    }
} finally {
    if (Test-Path $TmpRoot) {
        Remove-Item -Recurse -Force $TmpRoot -ErrorAction SilentlyContinue
    }
}

Write-Host "Verifying AI worker environment (NO model weights downloaded) ..." -ForegroundColor Cyan
& $VenvPython -c "import torch, torchvision, trimesh, safetensors, diffusers, transformers, accelerate, einops, omegaconf, skimage, scipy, cv2, PIL, yaml, pymeshlab, psutil; from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline; cuda = torch.cuda.is_available(); name = torch.cuda.get_device_name(0) if cuda else 'CPU'; print('AI_ENV_OK', torch.__version__, 'CUDA=' + str(cuda), name); raise SystemExit(0 if cuda else 2)"
if ($LASTEXITCODE -ne 0) {
    throw "AI worker environment verification failed (exit $LASTEXITCODE)."
}
Write-Host "Forge3D isolated AI worker environment (.venv-ai) is ready." -ForegroundColor Green
