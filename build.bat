@echo off
setlocal
cd /d "%~dp0"
py -3.12 -m venv .venv
if errorlevel 1 (
    echo Install Python 3.12 64-bit with the Python launcher, then run build.bat again.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" src\generate.py
if errorlevel 1 goto failed
echo Setup complete. Start run.bat.
pause
exit /b 0
:failed
echo Setup failed. Send the error text shown above.
pause
exit /b 1
