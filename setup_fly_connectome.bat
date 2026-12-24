@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo QN-EVO FlyConnectome setup
echo ============================================================
echo This setup downloads FlyWire connectivity data and prepares a compact 1024-neuron graph.
echo The source data may require several GB of free disk space and a stable internet connection.
echo.

python --version
if errorlevel 1 goto python_error

python -m pip install --upgrade pip
if errorlevel 1 goto error
python -m pip install pandas pyarrow
if errorlevel 1 goto error

echo.
echo [1/2] Downloading source data...
python qn/fly_connectome/download_data.py
if errorlevel 1 goto error

echo.
echo [2/2] Preparing compact connectome...
python qn/fly_connectome/prepare_minimal.py --neurons 1024
if errorlevel 1 goto error

echo.
echo Setup completed successfully.
echo Start QN-EVO with start.bat
pause
exit /b 0

:python_error
echo ERROR: Python was not found. Install Python 3.10 or newer and enable Add Python to PATH.
goto failed

:error
echo.
echo ERROR: Setup failed. Read the error messages above.
:failed
pause
exit /b 1
