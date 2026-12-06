@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo 还没安装环境，请先双击 setup.bat。
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" "app.py"
