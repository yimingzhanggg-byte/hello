@echo off
chcp 65001 >nul
setlocal

echo ==================================================
echo   BridgeFish V0.1 - 桥牌期望 IMP 分析引擎
echo ==================================================

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [错误] 未检测到 Python，请先安装 Python 3.10 - 3.12 并勾选 "Add Python to PATH"。
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] 正在创建独立虚拟环境 .venv ...
    python -m venv .venv
    if %errorlevel% neq 0 (
        echo [错误] 创建虚拟环境失败。
        pause
        exit /b 1
    )
)

echo [2/3] 正在检查并安装依赖包 (endplay / streamlit / numpy / pandas / plotly / pytest) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [错误] 依赖安装失败，请检查网络连接或 Python 版本（推荐 Python 3.10-3.12 64位）。
    pause
    exit /b 1
)

echo [3/3] 正在启动 BridgeFish 本地服务 (浏览器将自动打开 http://localhost:8501) ...
".venv\Scripts\python.exe" -m streamlit run app.py
pause
