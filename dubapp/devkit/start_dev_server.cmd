@echo off
setlocal
title ko-sync-dub dub server (chat dev mode)
rem Chat dev mode: no GPU, no models. See devkit\README.md
set "DEV=%~dp0"
set "DUBAPP_WORKER=%DEV%dev_worker.py"
if not defined DUBAPP_JOBS_DIR set "DUBAPP_JOBS_DIR=%DEV%jobs"
if not defined DUBAPP_REMOTE set "DUBAPP_REMOTE=0"

set "PY=%DEV%..\..\dubpipe\.venv\Scripts\python.exe"
if exist "%PY%" goto check
set "PY=%DEV%.venv\Scripts\python.exe"
if exist "%PY%" goto check

echo [setup] First run: creating devkit\.venv (Python 3.11 + numpy)
set "BASE=py -3.11"
where py >nul 2>nul || set "BASE=python"
%BASE% -m venv "%DEV%.venv"
if errorlevel 1 goto nopy
"%PY%" -m pip install -q --disable-pip-version-check numpy
if errorlevel 1 goto nopip

:check
where claude >nul 2>nul || echo [warn] 'claude' not found on PATH. Chat agents need Claude Code installed and logged in.
echo [dev] Chat dev mode: download/separate/ASR/TTS/lipsync are faked, translation is real (claude).
echo [dev] Jobs folder: %DUBAPP_JOBS_DIR%
cd /d "%DEV%.."
"%PY%" -X utf8 server.py
pause
exit /b 0

:nopy
echo [error] Could not create a Python 3.11 venv. Install Python 3.11 and run this again.
pause
exit /b 1

:nopip
echo [error] pip install numpy failed. Check the internet connection, then delete devkit\.venv and run this again.
pause
exit /b 1
