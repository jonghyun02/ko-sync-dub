@echo off
setlocal
title ko-sync-dub dub server (chat dev mode)
rem Chat dev mode: no GPU, no models. See README.md next to this file
set "APP=%~dp0..\dubapp\"
set "DEV=%APP%devkit\"
set "DUBAPP_WORKER=%DEV%dev_worker.py"
rem Always a separate jobs folder, so a global DUBAPP_JOBS_DIR never mixes dev jobs with real ones
if defined DUBAPP_DEV_JOBS_DIR (set "DUBAPP_JOBS_DIR=%DUBAPP_DEV_JOBS_DIR%") else (set "DUBAPP_JOBS_DIR=%DEV%jobs")
if not defined DUBAPP_REMOTE set "DUBAPP_REMOTE=0"

set "PY=%~dp0..\dubpipe\.venv\Scripts\python.exe"
if exist "%PY%" goto check
set "PY=%DEV%.venv\Scripts\python.exe"
if exist "%PY%" goto check

echo [setup] First run: creating devkit\.venv
py -3.11 -m venv "%DEV%.venv" 2>nul
if not errorlevel 1 goto check
py -3 -m venv "%DEV%.venv" 2>nul
if not errorlevel 1 goto check
python -m venv "%DEV%.venv"
if errorlevel 1 goto nopy

:check
"%PY%" -c "import numpy, langchain, langgraph.checkpoint.sqlite, rank_bm25, mcp" >nul 2>nul
if not errorlevel 1 goto ready
echo [setup] Installing numpy and the agent packages into "%PY%" (one time, may take a few minutes)
"%PY%" -m ensurepip >nul 2>nul
"%PY%" -m pip install --disable-pip-version-check numpy -r "%APP%requirements-agent.txt"
if errorlevel 1 goto nopip

:ready
where claude >nul 2>nul || echo [warn] 'claude' not found on PATH. Chat agents need Claude Code installed and logged in.
if /i "%DUBAPP_DEV_TRANSLATE%"=="sample" (
  echo [dev] Chat dev mode: download/separate/ASR/TTS/lipsync are faked, translation copies the sample ^(no LLM^).
) else (
  echo [dev] Chat dev mode: download/separate/ASR/TTS/lipsync are faked, translation is real ^(claude^).
)
echo [dev] Jobs folder: "%DUBAPP_JOBS_DIR%"
cd /d "%APP%"
"%PY%" -X utf8 "%APP%server.py"
pause
exit /b 0

:nopy
echo [error] Could not create a Python venv. Install Python 3.11 and run this again.
pause
exit /b 1

:nopip
echo [error] Installing numpy failed. Check the internet connection and run this again.
echo         If it keeps failing, delete dubapp\devkit\.venv and run this again.
pause
exit /b 1
