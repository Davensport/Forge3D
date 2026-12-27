@echo off
setlocal
set "ROOT=%~dp0"
set "PS_LAUNCHER=%ROOT%launch_forge3d.ps1"

pushd "%ROOT%" >nul 2>&1
if errorlevel 1 (
    echo [Forge3D] Failed to change directory to "%ROOT%".
    pause
    exit /b 1
)

if not exist "%PS_LAUNCHER%" (
    echo [Forge3D] Launcher script not found: "%PS_LAUNCHER%"
    popd >nul 2>&1
    pause
    exit /b 1
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%PS_LAUNCHER%" %*
set "EXIT_CODE=%ERRORLEVEL%"
popd >nul 2>&1

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [Forge3D] Exited with code %EXIT_CODE%. Review the message above.
    pause
    exit /b %EXIT_CODE%
)
exit /b 0
