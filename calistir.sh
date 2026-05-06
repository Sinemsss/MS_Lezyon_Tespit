#!/bin/bash
# NeuroSonic basit baslatma script'i
cd "$(dirname "$0")"
echo "============================================================"
echo "NeuroSonic - MS Lezyon Tespit & Sonifikasyon Sistemi"
echo "============================================================"

# Bagimliliklari kur
echo "[1/3] Bagimliliklar kontrol ediliyor..."
pip install -q -r requirements.txt 2>&1 | tail -2

# Ornek goruntuler yoksa uret
if [ ! -f "frontend/static/samples/01_saglikli.png" ]; then
  echo "[2/3] Ornek MR goruntuleri uretiliyor..."
  python backend/generate_samples.py
else
  echo "[2/3] Ornek MR goruntuleri zaten mevcut."
fi

# Sunucuyu baslat
echo "[3/3] Web sunucu baslatiliyor..."
echo ""
echo "  >> Tarayicinizdan acin: http://127.0.0.1:5000"
echo ""
python backend/app.py
