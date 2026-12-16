@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo First run build.bat and wait for Setup complete.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" src\main.py 2>error.log
set "launch_exit=%errorlevel%"
if "%launch_exit%"=="0" exit /b 0
type error.log
echo Please send error.log from the project folder.
pause
exit /b %launch_exit%
