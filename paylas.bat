@echo off
chcp 65001 >nul
cd /d "%~dp0"

rem Python environment: .venv in the project, or %USERPROFILE%\.venvs\rag_demo (kept outside OneDrive)
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=%USERPROFILE%\.venvs\rag_demo\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo Python environment not found. See "Quick start" in README.md.
  pause
  exit /b 1
)

echo Starting Glassbox RAG with a share link... close this window to stop sharing.
echo.
"%PYTHON%" -X utf8 share.py
pause
