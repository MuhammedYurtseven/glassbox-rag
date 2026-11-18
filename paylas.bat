@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "VENV=%USERPROFILE%\.venvs\rag_demo"
if not exist "%VENV%\Scripts\python.exe" (
  echo Python ortami bulunamadi: %VENV%
  echo Kurulum adimlari icin README.md dosyasina bakin.
  pause
  exit /b 1
)

echo Demo paylasim icin baslatiliyor...
echo Paylasimi bitirmek icin bu pencereyi kapatin.
echo.
"%VENV%\Scripts\python.exe" -X utf8 share.py
pause
