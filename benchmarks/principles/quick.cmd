@echo off
rem Double-click to check replies. Close the window to stop; choices are saved as you go.
cd /d "%~dp0..\.."
set PYTHONPATH=src
set PYTHONIOENCODING=utf-8
python -u benchmarks\principles\pilot.py quick
pause
