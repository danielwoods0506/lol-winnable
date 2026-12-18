@echo off
rem Double-click to search players in the browser (Windows).
cd /d "%~dp0"
set "PY=python"
if exist "..\lol-match-pipeline\.venv\Scripts\python.exe" set "PY=..\lol-match-pipeline\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -m winnable.web %*
if errorlevel 1 pause
