@echo off
cd /d "%~dp0"
python -m unittest discover -s tests -v || exit /b 1
if "%~1"=="" (echo Usage: run.bat runs\new_run & exit /b 1)
python reproduce.py "%~1"
