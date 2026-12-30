@echo off
cd /d "%~dp0"
echo This downloads about 5 GB and needs about 9 GB of free space.
echo If it is interrupted, run it again: finished files are kept.
echo.
if not exist .venv\Scripts\python.exe (
  python -m venv .venv || goto :fail
)
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto :fail
.venv\Scripts\python.exe ai\install.py || goto :fail
pause
exit /b
:fail
echo.
echo Something went wrong. The message above says what.
pause
