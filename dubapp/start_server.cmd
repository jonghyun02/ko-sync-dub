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
"%PY%" -c "import langchain, langgraph.checkpoint.sqlite, rank_bm25, mcp" >nul 2>nul
if errorlevel 1 (
  echo [setup] Installing agent packages ^(one time^)
  "%PY%" -m pip install --disable-pip-version-check -r requirements-agent.txt sentence-transformers
  if errorlevel 1 (
    echo [error] pip install failed. Check the internet connection and run this again.
    pause
    exit /b 1
  )
)
"%PY%" -X utf8 server.py
pause
