@echo off
setlocal

echo ============================================
echo  AEI System - Starting...
echo ============================================
echo.

:: Check venv exists
if not exist venv\Scripts\activate.bat (
    echo ERROR: Virtual environment not found.
    echo Please run install.bat first.
    pause
    exit /b 1
)

call venv\Scripts\activate.bat

:: Open browser after a short delay (gives Flask time to start)
start "" cmd /c "timeout /t 3 >nul && start http://127.0.0.1:5000"

echo Starting AEI app... (browser will open automatically)
echo Press Ctrl+C to stop the server.
echo.
python app.py

pause
