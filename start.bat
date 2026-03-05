@echo off
echo ============================================
echo   Tournament Planner - Starting...
echo   Opening http://localhost:5000
echo ============================================
cd /d "%~dp0"
start http://localhost:5000
python app.py
pause
