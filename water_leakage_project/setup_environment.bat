@echo off
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 goto python_missing
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto setup_error
)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto setup_error
echo.
echo Environment setup complete. Run run_project.bat to generate outputs.
echo.
pause
exit /b 0
:python_missing
echo Python was not found on PATH. Install Python and enable the Add Python to PATH option.
pause
exit /b 1
:setup_error
echo.
echo Environment setup failed. Check the error message above.
pause
exit /b 1
