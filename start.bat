@echo off
rem Installs ServiceScope the first time, then starts it and opens the page. Double-click, or run: .\start.bat
setlocal
title ServiceScope
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto packages

set "PY="
py -3.13 -c "import sys; sys.exit(sys.maxsize < 2**32)" >nul 2>&1 && set "PY=py -3.13"
if not defined PY python -c "import sys; sys.exit(sys.version_info[:2] != (3, 13) or sys.maxsize < 2**32)" >nul 2>&1 && set "PY=python"
if defined PY goto venv
echo Python 3.13 (64-bit) is needed and was not found.
echo You can also get it from https://www.python.org/downloads/windows/ and run start.bat again.
choice /m "Install it now with winget"
if errorlevel 2 goto failed
winget install --id Python.Python.3.13 -e --scope user
set PY="%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
%PY% -V || goto failed

:venv
echo Setting up. This happens once and needs the internet and about 2 GB.
%PY% -m venv .venv || goto failed

:packages
fc /b requirements.txt ".venv\installed.txt" >nul 2>&1 && goto run
echo Installing the packages. This can take 10 minutes or more on a slow connection.
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt || goto failed
copy /y requirements.txt ".venv\installed.txt" >nul

:run
echo Starting ServiceScope. Close this window to stop it.
".venv\Scripts\python.exe" app.py --open %* && exit /b 0

:failed
echo.
echo ServiceScope could not start. The reason is in the lines above.
if not defined NOPAUSE pause
exit /b 1
