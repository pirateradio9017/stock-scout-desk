@echo off
chcp 65001 >nul
setlocal
set "APP_DIR=%~dp0"
set "PYW_EXE=C:\Users\STRIX\.gemini\antigravity\scratch\quant-research-desk\.venv\Scripts\pythonw.exe"
set "PY_EXE=C:\Users\STRIX\.gemini\antigravity\scratch\quant-research-desk\.venv\Scripts\python.exe"

powershell -NoProfile -Command "if (-not (Get-NetTCPConnection -LocalPort 8799 -State Listen -ErrorAction SilentlyContinue)) { Start-Process -FilePath '%PYW_EXE%' -ArgumentList '\"%APP_DIR%backend\server.py\" --host 127.0.0.1 --port 8799' -WindowStyle Hidden; Start-Sleep -Seconds 2 }"
start "" "http://127.0.0.1:8799"
