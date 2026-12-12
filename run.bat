@echo off
rem Starts the gaze tracker. On first run it creates a Python 3.12 environment
rem in .venv and installs the requirements (needs internet once).
rem Extra arguments are passed on, e.g.:  run.bat --camera 1
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto run

echo First run: setting up the Python environment...
py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo.
    echo Python 3.12 was not found. MediaPipe's face mesh needs Python 3.12 or older.
    echo Install Python 3.12 from https://www.python.org/downloads/ ^(tick "py launcher"^),
    echo then run this file again.
    pause
    exit /b 1
)
py -3.12 -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed

:run
".venv\Scripts\python.exe" gaze_tracker.py %*
if errorlevel 1 pause
exit /b

:failed
echo.
echo Setup failed. Check your internet connection and run this file again.
rem Remove the half-built environment so the next run starts setup afresh.
if exist ".venv" rmdir /s /q ".venv"
pause
exit /b 1
