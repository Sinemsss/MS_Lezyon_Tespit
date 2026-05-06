# NeuroSonic — MS Lezyon Tespit & Sonifikasyon Sistemi

> Bilgisayar Mühendisliği Fikir Yarışması başvurusu için geliştirilmiş, FLAIR MR görüntülerinden Multipl Skleroz lezyonlarını otomatik tespit eden ve her lezyonu eşsiz bir frekansa dönüştürerek "beynin sesini" duymanıza olanak sağlayan hibrit yapay zekâ tabanlı klinik karar destek sistemi.

## Projenin Özgünlüğü

Tıpta görüntüleme tabanlı pek çok karar destek sistemi var, ancak hiçbiri **lezyonları sese çevirmiyor**. Klinisyen yalnızca *gözüyle* bakar. NeuroSonic; lezyonun konumu, büyüklüğü, morfolojik özelliklerini akustik bir imzaya dönüştürerek:

- Görme engelli klinisyenlerin de tetkikleri değerlendirebilmesini,
- Hasta takibinde değişimin zamansal olarak *işitsel* karşılaştırılmasını,
- Sınıf eğitiminde MS yükünün sezgisel kavranmasını sağlar.

## Yarışmada Öne Çıkaran Özellikler

| Özellik | Açıklama |
|---|---|
| **PDF'teki algoritmanın tam Python implementasyonu** | Ekşi vd. (2015) FCM + morfolojik işlemler yöntemi sıfırdan kodlandı |
| **Hibrit AI sınıflandırıcı** | RandomForest + McDonald 2017 klinik kriter analizi |
| **Adaptif hiperintensite eşiği** | WM histogram modu + 0.18 ile FLAIR'e özel eşik |
| **Web Audio API ile gerçek zamanlı sonifikasyon** | Her lezyon → frekans, pan, vibrato, dalga formu |
| **WAV indirme** | Üretilen sesi dosya olarak kaydedebilme |
| **4 farklı klinik senaryolu örnek MR seti** | Sağlıklı / hafif / orta / ileri MS |
| **Modern medikal koyu tema arayüz** | Türkçe, animasyonlu, tamamen responsive |
| **Görüntü işleme adım adım sergileniyor** | Orijinal → İyileştirilmiş → Maske → Lezyon overlay |

## Çalıştırma

### Linux / macOS
```bash
chmod +x calistir.sh
./calistir.sh
```

### Windows
```cmd
calistir.bat
```

Ardından tarayıcınızdan açın: **http://127.0.0.1:5000**

### Manuel kurulum
```bash
pip install -r requirements.txt
python backend/generate_samples.py   # Örnek MR'ları üret
python backend/app.py                # Sunucuyu başlat
```

## Mimari

```
MS_Lezyon_Tespit/
├── backend/
│   ├── app.py                  # Flask sunucu + REST API
│   ├── lesion_detector.py      # FCM + morfolojik segmentasyon (PDF Bölüm 2)
│   ├── ms_classifier.py        # RandomForest + McDonald kriterleri
│   ├── sonification.py         # Lezyon → ses parametreleri haritalama
│   └── generate_samples.py     # Sentetik FLAIR MR üreticisi
├── frontend/
│   ├── templates/index.html    # Ana sayfa
│   └── static/
│       ├── style.css           # Medikal koyu tema
│       ├── app.js              # UI mantığı
│       ├── sound.js            # Web Audio API motoru
│       └── samples/*.png       # 4 örnek MR
├── requirements.txt
├── calistir.sh / calistir.bat
└── README.md
```

## Algoritma (PDF Bölüm 2'nin uygulanması)

1. **Ön işleme** — Medyan filtre (3×3) + unsharp mask ile keskinleştirme
2. **Kafatası ayırma** — Otsu eşikleme + en büyük bağlantılı bileşen + 8 piksel erozyon
3. **Bulanık-C Ortalamaları (FCM)** — 5 küme; PDF Denklem 2 ve 3 birebir uygulanmıştır
4. **Adaptif eşik** — Beyaz madde histogram modu + 0.18 (FLAIR hiperintensite kuralı)
5. **Morfolojik temizleme** — Açma + 10 piksel altı nesne filtresi (PDF Denklem 4)
6. **Özellik çıkarımı** — Konum, alan, çevre, eksantrisite, ortalama yoğunluk
7. **Jaccard benzerlik** — Algoritmanın iç-tutarlılık ölçütü (PDF Denklem 5)

## Sonifikasyon Haritalaması

| Lezyon Özelliği | Ses Parametresi |
|---|---|
| Y konumu (üst/alt) | Frekans (110 Hz – 1760 Hz, pentatonik minor) |
| X konumu (sol/sağ) | Stereo pan (-1 ila +1) |
| Alan (mm²) | Amplitüd + nota uzunluğu |
| Yoğunluk | Düşük geçiren filtre kesim noktası |
| Eksantrisite | Vibrato (LFO) derinliği |
| Anatomik bölge | Dalga formu (sine / triangle / sawtooth / square) |
| Toplam lezyon sayısı | Tempo (BPM) |

## Gerçek Veri Setleri

Uygulama şu açık veri setleri ile aynen çalışır (manuel yükleme):
- **ISBI 2015 MS Lesion Segmentation Challenge** — https://smart-stats-tools.org/lesion-challenge
- **eHealth Lab MS Lesion Dataset** — Cyprus University of Technology
- **BrainWeb Simulated MS Phantoms** — McGill University

> Demo amaçlı 4 sentetik FLAIR MR görüntüsü uygulamayla birlikte gelir. Bunlar gerçek hasta verisi değildir, eğitsel nitelikli demonstrasyon görselleridir.

## Yasal Uyarı

Bu yazılım yalnızca **eğitim, araştırma ve fikir gösterimi** amaçlıdır. Klinik tanı için kullanılamaz. Tıbbi karar bir nöroloji uzmanı tarafından verilmelidir.

## Akademik Referans

Z. Ekşi, M. E. Özcan, A. Aralaşmak, E. Dandıl, M. Çakıroğlu, *"MR Görüntüleri Üzerinde Multiple Skleroz (MS) Lezyonlarının Bilgisayar Destekli Otomatik Tespiti"*, IEEE 2015. (Sakarya Üniversitesi & Bezmialem Vakıf Üniversitesi)

McDonald W. I., et al. *"Diagnosis of multiple sclerosis: 2017 revisions of the McDonald criteria"*, Lancet Neurology, 2018.
