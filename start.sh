#!/usr/bin/env bash
set -euo pipefail

echo "=================================================="
echo "  BridgeFish V0.1 - 桥牌期望 IMP 分析引擎"
echo "=================================================="

if [ ! -d ".venv" ]; then
    echo "[1/3] Creating virtual environment .venv ..."
    python3 -m venv .venv
fi

echo "[2/3] Installing / verifying dependencies ..."
.venv/bin/python -m pip install --upgrade pip >/dev/null
.venv/bin/python -m pip install -r requirements.txt

echo "[3/3] Launching BridgeFish at http://localhost:8501 ..."
.venv/bin/python -m streamlit run app.py
