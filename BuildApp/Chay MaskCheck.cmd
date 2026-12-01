@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    echo Khong tim thay moi truong Python. Xem phan Cai dat trong README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" app.py --open %*
if errorlevel 1 pause
