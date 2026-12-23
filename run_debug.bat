@echo off
chcp 65001 >nul
rem 调试用：带控制台启动（可看到报错信息）。正常使用请双击 run.bat。
setlocal
set "ROOT=%~dp0"
set "PY="
if defined BUILDMODEL_PYTHON set "PY=%BUILDMODEL_PYTHON%"
if not defined PY if exist "%ROOT%.venv\Scripts\python.exe" set "PY=%ROOT%.venv\Scripts\python.exe"
if not defined PY if exist "D:\miniconda3\envs\chem_env\python.exe" set "PY=D:\miniconda3\envs\chem_env\python.exe"
if not defined PY if exist "%USERPROFILE%\miniconda3\envs\chem_env\python.exe" set "PY=%USERPROFILE%\miniconda3\envs\chem_env\python.exe"
if not defined PY set "PY=python"
"%PY%" "%ROOT%main.py" %*
pause
