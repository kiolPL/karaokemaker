@echo off
rem One-time setup: creates the Python environment used by Karaoke Maker.
rem It lives in %LOCALAPPDATA%\KaraokeMaker so this folder can be moved freely.
setlocal
set "KM=%LOCALAPPDATA%\KaraokeMaker"
set "PY=%KM%\venv\Scripts\python.exe"

where ffmpeg >nul 2>nul || (echo ffmpeg was not found on PATH. Install it first: winget install Gyan.FFmpeg & exit /b 1)

if not exist "%PY%" (
    py -3.12 -m venv "%KM%\venv" || (echo Python 3.12 is required. & exit /b 1)
)
"%PY%" -m pip install --upgrade pip || exit /b 1
"%PY%" -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124 || exit /b 1
"%PY%" -m pip install -r "%~dp0requirements.txt" || exit /b 1
echo.
echo Setup finished. Start the app with "Karaoke Maker.bat".
