@echo off
REM =============================================================================
REM FOS Transcription - Windows Setup Script
REM =============================================================================

echo.
echo ============================================
echo   FOS Transcription - Setup
echo ============================================
echo.

REM Navigate to script directory
cd /d "%~dp0"

REM Check Python version
python --version 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Please install Python 3.10 or 3.11
    echo Download from: https://www.python.org/downloads/
    pause
    exit /b 1
)

REM Create virtual environment if not exists
if not exist "venv" (
    echo [1/5] Creating virtual environment...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create virtual environment
        pause
        exit /b 1
    )
) else (
    echo [1/5] Virtual environment exists
)

REM Activate virtual environment
echo [2/5] Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo [3/5] Upgrading pip...
python -m pip install --upgrade pip

REM Install dependencies
echo [4/5] Installing Python dependencies...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install dependencies
    pause
    exit /b 1
)

REM Create directories
echo [5/5] Creating directories...
if not exist "uploads" mkdir uploads
if not exist "outputs" mkdir outputs
if not exist "models" mkdir models
if not exist "logs" mkdir logs

REM Create .env if not exists
if not exist ".env" (
    copy .env.example .env
    echo.
    echo [IMPORTANT] Created .env file from template
)

REM Check for FFmpeg
ffmpeg -version 2>nul
if %errorlevel% neq 0 (
    echo.
    echo [WARNING] FFmpeg not found!
    echo Install with: winget install ffmpeg
    echo Or download from: https://ffmpeg.org/download.html
    echo.
)

REM Check for Ollama
ollama --version 2>nul
if %errorlevel% neq 0 (
    echo.
    echo [WARNING] Ollama not installed!
    echo Download from: https://ollama.ai/download
    echo After installing, run: ollama pull qwen2.5:14b
    echo.
)

echo.
echo ============================================
echo   Setup Complete!
echo ============================================
echo.
echo IMPORTANT: Before first run:
echo.
echo   1. Edit .env and add your HuggingFace token
echo      Get token from: https://huggingface.co/settings/tokens
echo      Accept model terms: https://huggingface.co/pyannote/speaker-diarization-3.1
echo.
echo   2. Install Ollama and pull the model:
echo      ollama pull qwen2.5:14b
echo.
echo   3. Run the application:
echo      start.bat
echo.

pause
