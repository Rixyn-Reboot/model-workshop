@echo off
setlocal
cd /d "%~dp0"
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python 3.9 or newer is required but was not found.
  echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
echo This clean-installs the CUDA 12.8 build of PyTorch (about 2.8 GB) into the private
echo environment, then you can start the app with GPU acceleration.
echo.
%PY% launch.py --install-cuda
echo.
pause