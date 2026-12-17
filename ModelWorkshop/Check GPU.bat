@echo off
setlocal
cd /d "%~dp0"
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python 3.9 or newer is required but was not found.
  pause
  exit /b 1
)
%PY% launch.py --gpu-info
echo.
pause
