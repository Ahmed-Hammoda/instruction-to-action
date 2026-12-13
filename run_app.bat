@echo off
rem Double-click: opens the live robot demo (window drawn by Windows; robot + model run in WSL).
start "" pythonw "%~dp0scripts\app_live.py" %*
