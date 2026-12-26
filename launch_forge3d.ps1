# Forge3D Windows PowerShell Launcher
[CmdletBinding()]
param(
    [switch]$Diagnostics,
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "Forge3D virtual environment not found. Running setup_venv.ps1 ..." -ForegroundColor Yellow
    & (Join-Path $RepoRoot "scripts\setup_venv.ps1")
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to initialize Forge3D virtual environment."
    }
}

if ($CheckOnly) {
    Write-Host "Forge3D launcher OK: $VenvPython" -ForegroundColor Green
    exit 0
}

if ($Diagnostics) {
    & $VenvPython -m forge3d --diagnostics
    exit $LASTEXITCODE
}

& $VenvPython -m forge3d
exit $LASTEXITCODE
