@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Python environment is missing. See README.md.
    pause
    exit /b 1
)
if not exist "reports\index.html" (
    echo Missing reports\index.html. See README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 run_monitoring.py --open
if errorlevel 1 (
    pause
    exit /b 1
)
