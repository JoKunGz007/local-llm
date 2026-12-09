@echo off
cd /d "%~dp0"
where pythonw >nul 2>&1
if %errorlevel%==0 (
    start "" pythonw "%~dp0download_gui.py"
) else (
    python "%~dp0download_gui.py"
)
