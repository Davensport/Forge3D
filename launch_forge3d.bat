@echo off
setlocal
set "ROOT=%~dp0"
set "VENV_PY=%ROOT%.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo Forge3D virtual environment not found. Running setup_venv.ps1...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\setup_venv.ps1"
    if errorlevel 1 (
        echo Setup failed. Press any key to exit.
        pause >nul
        exit /b 1
    )
)

"%VENV_PY%" -m forge3d %*
if errorlevel 1 (
    echo.
    echo Forge3D exited with an error. Review the message above.
    pause
    exit /b 1
)
endlocal
