@echo off
echo ========================================
echo   CoalGuard - Starting All Servers
echo ========================================
echo.
echo Starting Backend and Frontend...
echo.

start "CoalGuard Backend" cmd /k "uvicorn backend.main:app --reload"
timeout /t 2 /nobreak >nul
start "CoalGuard Frontend" cmd /k "python -m http.server 8001 --directory frontend"

echo.
echo ========================================
echo   Servers Started!
echo ========================================
echo.
echo Backend:  http://127.0.0.1:8000
echo Frontend: http://localhost:8001
echo.
echo Press any key to exit (servers will continue running)...
pause >nul

