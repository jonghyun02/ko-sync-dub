@echo off
rem Allow the dub server port from Tailscale addresses only (asks for admin once).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tailscale_firewall.ps1"
pause
