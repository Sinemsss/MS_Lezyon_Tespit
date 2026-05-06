@echo off
REM NeuroSonic - Windows baslatma script'i
cd /d "%~dp0"
echo ============================================================
echo NeuroSonic - MS Lezyon Tespit ^& Sonifikasyon Sistemi
echo ============================================================

echo [1/3] Bagimliliklar kontrol ediliyor...
pip install -q -r requirements.txt

if not exist "frontend\static\samples\01_saglikli.png" (
  echo [2/3] Ornek MR goruntuleri uretiliyor...
  python backend\generate_samples.py
) else (
  echo [2/3] Ornek MR goruntuleri mevcut.
)

echo [3/3] Web sunucu baslatiliyor...
echo.
echo   ^>^> Tarayicinizdan acin: http://127.0.0.1:5000
echo.
python backend\app.py
pause
