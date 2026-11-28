@echo off
set "PYW=%LOCALAPPDATA%\KaraokeMaker\venv\Scripts\pythonw.exe"
if not exist "%PYW%" (
    echo First run: installing components, this takes a few minutes...
    call "%~dp0install.bat" || (pause & exit /b 1)
)
start "" "%PYW%" "%~dp0app.py"
