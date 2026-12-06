@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo [1/3] 创建虚拟环境...
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>nul
    if %errorlevel%==0 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
)
if not exist ".venv\Scripts\python.exe" (
    echo 创建虚拟环境失败，请确认已安装 Python 3.10-3.12。
    pause
    exit /b 1
)

echo [2/3] 安装依赖...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo 依赖安装失败，请检查网络或 Python 版本。
    pause
    exit /b 1
)

echo [3/3] 准备配置文件...
if not exist config.json copy config.example.json config.json >nul
if not exist glossary.json copy glossary.example.json glossary.json >nul

echo.
echo 完成。先确认 Ollama 已启动，并已执行：
echo   ollama pull qwen2.5:7b-instruct
echo 然后双击 run.vbs 启动。
pause
