@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [Guanlan-01] Checking Python environment...
python --version || (echo Python not found. Please install Python 3.11+ & pause & exit /b 1)
echo [Guanlan-01] Starting local offline server (SQLite + ONNX Runtime)...
python -X utf8 程序\main.py
pause
