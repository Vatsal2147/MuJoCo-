@echo off
"%USERPROFILE%\python\tabletennis\.venv\Scripts\python.exe" "%~dp0rail_tennis.py" %*
if errorlevel 1 pause
