@echo off
rem Double-click: opens the version 2 dashboard in its own window (robot and model run in WSL).
start "" pythonw "%~dp0scripts\v2_app_open.py" %*
