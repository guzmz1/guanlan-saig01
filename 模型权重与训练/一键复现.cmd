@echo off
setlocal
cd /d "%~dp0"
set "PY=..\runtime\python.exe"
if not exist "%PY%" set "PY=..\..\SAIG01-V34\runtime\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -B replay.py
if errorlevel 1 (echo Check the extracted folder and Python environment.) else (echo Finished. See report.txt in the output folder.)
if /i not "%~1"=="--test" pause
