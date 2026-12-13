@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-SteelVision.ps1"
if errorlevel 1 (
  echo SteelVision could not start.
  pause
  exit /b 1
)
