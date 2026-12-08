@echo off
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
  echo Create venv and install dependencies as described in README.md
  pause
  exit /b 1
)
start "IntelliStress Backend" cmd /k "venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000"
powershell -NoProfile -Command "$ok=$false; for($i=0;$i -lt 40;$i++){try{if((Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/api/health -TimeoutSec 2).StatusCode -eq 200){$ok=$true;break}}catch{};Start-Sleep 1};if(-not $ok){exit 1}"
if errorlevel 1 (echo Backend unavailable. & pause & exit /b 1)
start "IntelliStress Frontend" cmd /k "venv\Scripts\python.exe -m http.server 5500 --bind 127.0.0.1 --directory frontend"
timeout /t 2 /nobreak >nul
start http://127.0.0.1:5500
