@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "TORCH_HOME=%~dp0.cache\torch"
set "YOLO_CONFIG_DIR=%~dp0.cache\ultralytics"
set "ULTRALYTICS_TELEMETRY=False"
if exist "%~dp0venv\Scripts\python.exe" (
    "%~dp0venv\Scripts\python.exe" app.py --demo
) else (
    python app.py --demo
)
if errorlevel 1 pause
