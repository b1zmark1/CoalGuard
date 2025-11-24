@echo off
echo Starting Frontend Server...
echo.
echo Frontend will run on: http://localhost:8001
echo.
python -m http.server 8001 --directory frontend
pause

