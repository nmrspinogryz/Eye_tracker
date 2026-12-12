@echo off
rem Analyse a recorded session (default: the most recent one). See README.md.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run run.bat once first to set up the environment.
    exit /b 1
)
".venv\Scripts\python.exe" -m gazetrack.analysis %*
