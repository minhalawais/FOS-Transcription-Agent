@echo off
REM =============================================================================
REM FOS Transcription - Quick Start (Error-Free Version)
REM =============================================================================

echo.
echo ============================================
echo   FOS Transcription - Starting...
echo ============================================
echo.

REM Navigate to script directory
cd /d "%~dp0"

REM Activate virtual environment
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
) else (
    echo [ERROR] Virtual environment not found!
    echo Run setup.bat first to create it.
    pause
    exit /b 1
)

REM Kill any existing Python processes on port 8000
echo Checking for processes on port 8000...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000" ^| findstr "LISTENING"') do (
    echo Killing process %%a on port 8000...
    taskkill /F /PID %%a 2>nul
)

REM Wait a moment
timeout /t 2 /nobreak > nul

REM Check if Ollama is available (optional - for LLM extraction)
where ollama >nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo [WARNING] Ollama not found - LLM extraction will not work!
    echo Download from: https://ollama.ai/download
    echo.
) else (
    echo Checking Ollama server...
    curl -s http://localhost:11434/api/version >nul 2>&1
    if %errorlevel% neq 0 (
        echo Starting Ollama server in background...
        start /B "" ollama serve >nul 2>&1
        timeout /t 3 /nobreak > nul
    ) else (
        echo Ollama server already running.
    )
)

echo.
echo ============================================
echo   Starting FOS Transcription API...
echo ============================================
echo.
echo API Docs:  http://localhost:8000/docs
echo Health:    http://localhost:8000/api/health
echo Frontend:  Open frontend\index.html in browser
echo.
echo Press Ctrl+C to stop the server.
echo.

REM Start the API server
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
