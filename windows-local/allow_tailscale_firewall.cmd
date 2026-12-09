@echo off
rem Allow the dub server port from Tailscale addresses only (asks for admin once).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\tailscale_firewall.ps1"
pause
