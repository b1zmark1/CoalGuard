@echo off
echo Starting Backend Server...
echo.
echo Backend will run on: http://127.0.0.1:8000
echo Swagger UI: http://127.0.0.1:8000/docs
echo.
uvicorn backend.main:app --reload
pause

