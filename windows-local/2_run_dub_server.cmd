@echo off
title ko-sync-dub dub server
set "HERE=%~dp0"
cd /d "%~dp0..\dubapp"
rem PC-specific settings (for example DUBAPP_LATENTSYNC_DIR) go in local.cmd next to this file.
if exist "%~dp0local.cmd" call "%~dp0local.cmd"
rem cuDNN cannot load its DLLs from a folder whose path has [ or ] (scripts\setup.ps1 refuses such a path too).
echo "%~dp0"| findstr /l /c:"[" /c:"]" >nul && (
  echo [error] This folder path has [ or ]: "%~dp0"
  echo         The GPU library cuDNN cannot load from such a path. Move the repository to a path like C:\dub.
  pause
  exit /b 1
)
set "PY=%~dp0..\dubpipe\.venv\Scripts\python.exe"
set "SETUP_OK=%~dp0..\third_party\.setup_ok"
rem scripts\setup.ps1 writes "dubapp setup <version> <time>" to third_party\.setup_ok only when every step finished.
rem Keep SETUP_VER equal to $SetupVersion in scripts\setup.ps1 so that a newer setup runs again after a pull.
set "SETUP_VER=2"
call :check_setup
if defined NEED_SETUP (
  echo [setup] Installing everything with 1_install_dubapp.cmd first ^(about 15 GB of downloads on a new PC, takes a while^)
  call "%HERE%1_install_dubapp.cmd" --no-pause
  title ko-sync-dub dub server
  call :check_setup
)
if defined NEED_SETUP (
  echo [error] Setup did not finish. Read the messages above, fix it, and run 1_install_dubapp.cmd again.
  pause
  exit /b 1
)
"%PY%" -X utf8 server.py
pause
exit /b 0

:check_setup
set "NEED_SETUP=1"
if exist "%SETUP_OK%" findstr /b /c:"dubapp setup %SETUP_VER% " "%SETUP_OK%" >nul 2>&1 && set "NEED_SETUP="
exit /b 0
