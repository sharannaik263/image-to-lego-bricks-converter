@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Setting up for the first time...
  python -m venv .venv || goto :fail
  .venv\Scripts\python.exe -m pip install -r requirements.txt || goto :fail
)
.venv\Scripts\python.exe -m brickforge
if not errorlevel 1 exit /b
:fail
echo.
echo Something went wrong. The message above says what.
pause
