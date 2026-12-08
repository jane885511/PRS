@echo off
setlocal
chcp 65001 >nul

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_simulator.ps1" %*
set "RC=%ERRORLEVEL%"

if "%~1"=="" (
    if %RC% NEQ 0 (
        echo.
        echo [Launcher] Exited with code %RC%.
        pause
    )
)

exit /b %RC%
