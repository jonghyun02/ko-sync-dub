@echo off
title ko-sync-dub dub server
cd /d "%~dp0"
set "PY=%~dp0..\dubpipe\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [error] dubpipe venv not found: %PY%
  echo Run once:  py -3.11 ..\dubpipe\Pipeline.py --setup-only
  pause
  exit /b 1
)
"%PY%" -X utf8 server.py
pause
