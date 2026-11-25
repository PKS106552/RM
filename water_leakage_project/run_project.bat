@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto setup_needed
.venv\Scripts\python.exe src\generate_dataset.py
if errorlevel 1 goto error
.venv\Scripts\python.exe src\analyze.py
if errorlevel 1 goto error
echo.
echo Done. Open outputs\metrics.json and outputs\pressure_timeline.png
echo.
pause
exit /b 0
:setup_needed
echo Project environment not found. Run setup_environment.bat first.
pause
exit /b 1
:error
echo.
echo Something failed. If a Python package is missing, run setup_environment.bat.
pause
exit /b 1
