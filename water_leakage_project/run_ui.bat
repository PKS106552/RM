@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Project environment not found. Run setup_environment.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe -m streamlit run app.py
