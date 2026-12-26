# Creates and populates the isolated Python 3.13 virtual environment for Forge3D.
[CmdletBinding()]
param(
    [switch]$ForceRecreate
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvDir = Join-Path $RepoRoot ".venv"

function Find-Python313 {
    # 1. Prefer Windows Python Launcher (py -3.13)
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        try {
            $exe = (& $pyLauncher.Source -3.13 -c "import sys; print(sys.executable)" 2>$null).Trim()
            if ($exe -and (Test-Path $exe)) {
                return $exe
            }
        } catch { }
    }

    # 2. Check standard user/system install directories without hardcoding usernames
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

    # 3. Fallback: Python 3.11 or 3.12 via launcher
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
Write-Host "Using base Python: $PythonExe" -ForegroundColor Cyan
& $PythonExe --version

if ($ForceRecreate -and (Test-Path $VenvDir)) {
    Write-Host "Removing existing virtual environment: $VenvDir" -ForegroundColor Yellow
    Remove-Item -Recurse -Force $VenvDir
}

if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
    Write-Host "Creating virtual environment at $VenvDir ..." -ForegroundColor Cyan
    & $PythonExe -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create virtual environment."
    }
} else {
    Write-Host "Virtual environment already exists at $VenvDir" -ForegroundColor Green
}

$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
Write-Host "Upgrading pip and setuptools ..." -ForegroundColor Cyan
& $VenvPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) {
    throw "Failed to upgrade pip/setuptools/wheel."
}

Write-Host "Installing Forge3D (editable) with dev dependencies ..." -ForegroundColor Cyan
Push-Location $RepoRoot
try {
    & $VenvPython -m pip install -e ".[dev]"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install Forge3D dependencies."
    }
} finally {
    Pop-Location
}

Write-Host "Verifying key imports ..." -ForegroundColor Cyan
& $VenvPython -c "import PySide6, OpenGL, numpy, trimesh, cv2, PIL, pydantic, psutil, pytest, pytestqt; print('ALL_IMPORTS_OK')"
if ($LASTEXITCODE -ne 0) {
    throw "Import verification failed."
}
Write-Host "Forge3D virtual environment ready." -ForegroundColor Green
