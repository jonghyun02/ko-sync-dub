@echo off
rem One-time install for dubapp on Windows with an NVIDIA GPU (see scripts\setup.ps1). Safe to run again.
rem PC-specific settings (for example DUBAPP_LATENTSYNC_DIR) go in local.cmd next to this file.
setlocal
title dubapp setup
if exist "%~dp0local.cmd" call "%~dp0local.cmd"
set "FROM="
if /i "%~1"=="--no-pause" set "FROM=-FromServer"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1" %FROM%
set "RC=%ERRORLEVEL%"
if /i not "%~1"=="--no-pause" pause
exit /b %RC%
