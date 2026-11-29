@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
where python >nul 2>nul
if errorlevel 1 (
  echo 未找到 python，请先安装 Python 3.11+ 并加入 PATH。
  pause
  exit /b 1
)
python run.py --lan
if errorlevel 1 pause
