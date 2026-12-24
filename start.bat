@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ==========================================
echo QN-EVO V6.0-alpha3
echo Local server: 127.0.0.1 port 5000
echo Open this address in your browser:
echo http://127.0.0.1:5000
echo QN World: http://127.0.0.1:5000/world
echo Brain Observatory: http://127.0.0.1:5000/brain-lab
echo FlyConnectome dashboard: http://127.0.0.1:5000/connectome
echo Stop the server with Ctrl+C
echo ==========================================
echo.

python main.py
set "QN_EXIT_CODE=%ERRORLEVEL%"
echo.
if not "%QN_EXIT_CODE%"=="0" (
  echo The server stopped with an error. Review the messages above.
) else (
  echo The server has stopped.
)
pause
