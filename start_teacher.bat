@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set MLSTUDIO_MODE=teacher
python run.py
if errorlevel 1 pause
