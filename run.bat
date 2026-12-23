@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>nul
set "ROOT=%~dp0"
cd /d "%ROOT%"

rem ---------------------------------------------------------------------------
rem  Catalyst Builder Agent (Moxing Zhushou) - Windows launcher (local PySide6 desktop GUI)
rem  Priority: BUILDMODEL_PYTHON > .venv > chem_env > PATH
rem  Prefer pythonw.exe so no console window stays open.
rem ---------------------------------------------------------------------------
set "PY="
if defined BUILDMODEL_PYTHON set "PY=%BUILDMODEL_PYTHON%"

if not defined PY if exist "%ROOT%.venv\Scripts\pythonw.exe" set "PY=%ROOT%.venv\Scripts\pythonw.exe"
if not defined PY if exist "D:\miniconda3\envs\chem_env\pythonw.exe" set "PY=D:\miniconda3\envs\chem_env\pythonw.exe"
if not defined PY if exist "%USERPROFILE%\miniconda3\envs\chem_env\pythonw.exe" set "PY=%USERPROFILE%\miniconda3\envs\chem_env\pythonw.exe"
if not defined PY if exist "%USERPROFILE%\anaconda3\envs\chem_env\pythonw.exe" set "PY=%USERPROFILE%\anaconda3\envs\chem_env\pythonw.exe"
if not defined PY if exist "%LOCALAPPDATA%\miniconda3\envs\chem_env\pythonw.exe" set "PY=%LOCALAPPDATA%\miniconda3\envs\chem_env\pythonw.exe"
if not defined PY if exist "%LOCALAPPDATA%\anaconda3\envs\chem_env\pythonw.exe" set "PY=%LOCALAPPDATA%\anaconda3\envs\chem_env\pythonw.exe"
if not defined PY if exist "D:\miniconda3\pythonw.exe" set "PY=D:\miniconda3\pythonw.exe"
if not defined PY if exist "%USERPROFILE%\miniconda3\pythonw.exe" set "PY=%USERPROFILE%\miniconda3\pythonw.exe"

if not defined PY (
  for /f "delims=" %%i in ('where pythonw 2^>nul') do if not defined PY set "PY=%%i"
)
if not defined PY (
  for /f "delims=" %%i in ('where python 2^>nul') do if not defined PY set "PY=%%i"
)

if not defined PY (
  echo [建模助手] Python interpreter not found.
  echo Install dependencies from requirements.txt, or set BUILDMODEL_PYTHON to pythonw.exe / python.exe.
  pause
  exit /b 1
)

rem If only python.exe was found, switch to its sibling pythonw.exe when available.
if /i "%PY:~-10%"=="python.exe" if exist "%PY:~0,-10%pythonw.exe" set "PY=%PY:~0,-10%pythonw.exe"

if not exist "%ROOT%main.py" (
  echo [建模助手] main.py not found in "%ROOT%".
  pause
  exit /b 1
)

start "建模助手" /D "%ROOT%" "%PY%" "%ROOT%main.py" %*
endlocal
exit /b 0
