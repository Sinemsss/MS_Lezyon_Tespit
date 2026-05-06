"""
Lezyon -> Frekans/Ses Haritalamasi
====================================
Her lezyon bir sinyal kaynagina donusturulur. Boylece klinisyen sadece
gormekle kalmaz, lezyon yukunu ve dagilimini *isitsel* olarak da algilar.

Haritalama prensipleri (literaturde "data sonification" yaklasimi):
  - Konum (Y ekseni)   -> Frekans (alt = bass, ust = trebles)
  - Konum (X ekseni)   -> Stereo pan (-1 sol, +1 sag)
  - Lezyon alani       -> Amplitut + zarf uzunlugu
  - Lezyon yogunlugu   -> Filtre kesim frekansi (parlaklik)
  - Lezyon ekzantrisitesi -> LFO (vibrato derinligi)
  - Toplam lezyon say. -> Tempo (BPM)

Frekans araligi: 110 Hz (A2) - 1760 Hz (A6) - tamburdan keman aralligina kadar.
Cikti JSON Web Audio API tarafindan dogrudan oynatilir.
"""

import numpy as np


# Pentatonik minor olcek (kulaga "tibbi" + huzunlu gelir)
PENTATONIC_HZ = [
    110.00, 130.81, 146.83, 164.81, 196.00,   # A2 - G3
    220.00, 261.63, 293.66, 329.63, 392.00,   # A3 - G4
    440.00, 523.25, 587.33, 659.25, 783.99,   # A4 - G5
    880.00, 1046.50, 1174.66, 1318.51, 1567.98, # A5 - G6
    1760.00,
]


def _quantize_to_scale(value: float, scale: list[float]) -> float:
    """0-1 arasi degeri pentatonik olcege oturt."""
    idx = int(np.clip(value, 0, 0.999) * len(scale))
    return scale[idx]


def lesions_to_sound(lesions: list[dict], img_shape: tuple) -> dict:
    """Lezyon listesini Web Audio API'nin oynatabilecegi sekilde JSON'a cevir."""
    if not lesions:
        return {
            "voices": [],
            "tempo_bpm": 60,
            "global_filter": 800,
            "duration_sec": 4.0,
            "narrative": "Lezyon tespit edilmedi - sessizlik (saglikli olcek)."
        }

    h, w = img_shape
    voices = []
    for L in lesions:
        cx, cy = L["centroid"]

        # Y ekseni (ust = parlak/yuksek frekans)
        y_norm = 1.0 - (cy / max(h - 1, 1))         # ust = 1
        freq = _quantize_to_scale(y_norm, PENTATONIC_HZ)

        # X ekseni -> stereo pan
        pan = (cx / max(w - 1, 1)) * 2 - 1            # -1 .. +1

        # Alan -> amplitut (logaritmik)
        amp = float(np.clip(0.18 + 0.12 * np.log1p(L["area_mm2"] / 5.0), 0.18, 0.65))

        # Yogunluk -> low-pass kesim
        cutoff = 400 + L["mean_intensity"] * 4000     # 400-4400 Hz

        # Ekzantrisite -> vibrato derinligi
        vibrato = float(L["eccentricity"]) * 8       # 0-8 Hz

        # Lezyon ne kadar büyükse o kadar uzun çal
        length = float(np.clip(0.6 + L["area_mm2"] / 80.0, 0.6, 3.5))

        # Dalga formu - bolge bazli renk
        if "periventrikuler" in L["region"]:
            wave = "sawtooth"
        elif "frontal" in L["region"]:
            wave = "triangle"
        elif "serebellum" in L["region"] or "oksipital" in L["region"]:
            wave = "sine"
        else:
            wave = "square"

        voices.append({
            "id": L["id"],
            "freq": round(freq, 2),
            "pan": round(pan, 3),
            "amp": round(amp, 3),
            "cutoff": round(cutoff, 1),
            "vibrato_hz": round(vibrato, 2),
            "length_sec": round(length, 2),
            "wave": wave,
            "label": f"#{L['id']} {L['region']}",
        })

    # Tempo: lezyon sayisina bagli (cok lezyon = aciliyet hissi)
    tempo = int(np.clip(50 + len(lesions) * 6, 50, 160))

    # Global low-pass filtre (toplam yuke gore)
    total_area = sum(L["area_mm2"] for L in lesions)
    global_filter = float(np.clip(2400 - total_area * 2.0, 600, 3000))

    duration = max(v["length_sec"] for v in voices) + (60.0 / tempo) * len(voices) * 0.5

    if total_area > 200:
        narrative = (f"Yuksek lezyon yuku ({total_area:.0f} mm²) - karanlik, "
                     f"yogun bir doku. Sol/sag dagilim duyulabilir.")
    elif total_area > 50:
        narrative = (f"Orta lezyon yuku ({total_area:.0f} mm²) - lezyonlar "
                     f"konumlarina gore stereo alanda dagiliyor.")
    else:
        narrative = (f"Dusuk lezyon yuku ({total_area:.0f} mm²) - parlak ve "
                     f"seyrek bir doku.")

    return {
        "voices": voices,
        "tempo_bpm": tempo,
        "global_filter": round(global_filter, 1),
        "duration_sec": round(min(duration, 12), 2),
        "narrative": narrative,
    }
