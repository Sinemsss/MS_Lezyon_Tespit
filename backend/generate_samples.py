"""
Sentetik FLAIR MR ornekleri uretir.
Gercek MR fizigine yaklasik benzer doku, kafatasi, beyin omurilik sivisi
ve MS lezyonlarinin (FLAIR'de hiperintens, ovoid, periventrikuler) gorunumunu
simule eder.

NOT: Bunlar gercek hasta verisi DEGILDIR, yalnizca demo amaclidir.
Uygulama icindeki "Kendi MR'ini yukle" alanindan gercek FLAIR
goruntulerini test etmek mumkundur (orn. ISBI 2015 MS Lesion Challenge).
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter

W, H = 384, 384
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "frontend", "static", "samples")
os.makedirs(OUT, exist_ok=True)


def _base_brain(seed: int) -> np.ndarray:
    """Gri madde + beyaz madde + ventrikulleri olan basit bir beyin sablonu."""
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W), dtype=np.float32)

    cx, cy = W / 2, H / 2

    # Kafatasi (beyaz halka)
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt(((xx - cx) / 165) ** 2 + ((yy - cy) / 200) ** 2)
    skull_outer = (r < 1.02).astype(np.float32)
    skull_inner = (r < 0.96).astype(np.float32)
    skull = (skull_outer - skull_inner) * 0.95

    # Beyin (gri madde)
    brain = (r < 0.93).astype(np.float32) * 0.45

    # Beyaz madde (icteki gri ton)
    r2 = np.sqrt(((xx - cx) / 130) ** 2 + ((yy - cy) / 165) ** 2)
    wm = (r2 < 0.85).astype(np.float32) * 0.18
    brain = brain + wm

    # Ventrikuller (siyah, kelebek seklinde, FLAIR'de bastirilmis CSF)
    for off in (-22, 22):
        rv = np.sqrt(((xx - (cx + off)) / 16) ** 2 + ((yy - cy + 5) / 38) ** 2)
        brain[(rv < 1.0)] = 0.05

    # Sulkus dokusu (gurultu)
    noise = rng.normal(0, 0.04, (H, W))
    noise = gaussian_filter(noise, sigma=1.2)

    img = brain + skull + noise * (brain > 0.1)
    img = np.clip(img, 0, 1)
    return img


def _add_lesion(img: np.ndarray, cx: float, cy: float,
                rx: float, ry: float, intensity: float = 0.92,
                rotation: float = 0) -> np.ndarray:
    """FLAIR'de hiperintens MS lezyonu ekle."""
    yy, xx = np.mgrid[0:H, 0:W]
    cos_a, sin_a = np.cos(rotation), np.sin(rotation)
    xr = (xx - cx) * cos_a + (yy - cy) * sin_a
    yr = -(xx - cx) * sin_a + (yy - cy) * cos_a
    r = np.sqrt((xr / rx) ** 2 + (yr / ry) ** 2)

    # Yumusak gauss kenari
    lesion = np.exp(-r ** 2 * 1.4) * intensity
    img = np.maximum(img, lesion * (img > 0.06))   # sadece beyin icinde
    return img


def save(img: np.ndarray, name: str):
    arr = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    pil = Image.fromarray(arr, mode="L")
    pil = pil.filter(ImageFilter.GaussianBlur(0.5))
    pil.save(os.path.join(OUT, name), "PNG")
    print(f"  yazildi: {os.path.join(OUT, name)}")


def main():
    print("Sentetik FLAIR MR ornekleri uretiliyor...")

    # 1. Saglikli (lezyonsuz)
    img = _base_brain(seed=11)
    save(img, "01_saglikli.png")

    # 2. Hafif MS - 3 kucuk periventrikuler lezyon
    img = _base_brain(seed=22)
    img = _add_lesion(img, 175, 180, 9, 6, 1.0, 0.3)
    img = _add_lesion(img, 215, 195, 8, 5, 0.98, -0.4)
    img = _add_lesion(img, 192, 145, 7, 5, 0.97, 0.0)
    save(img, "02_hafif_ms.png")

    # 3. Orta MS - 6-7 lezyon, periventrikuler + frontal
    img = _base_brain(seed=33)
    img = _add_lesion(img, 170, 175, 10, 7, 1.00, 0.2)
    img = _add_lesion(img, 215, 185, 11, 7, 1.00, -0.3)
    img = _add_lesion(img, 160, 220, 8, 6, 0.96, 0.5)
    img = _add_lesion(img, 225, 215, 9, 6, 0.98, -0.6)
    img = _add_lesion(img, 192, 130, 8, 6, 0.97, 0.0)        # frontal
    img = _add_lesion(img, 130, 200, 8, 5, 0.96, 0.1)        # sol
    save(img, "03_orta_ms.png")

    # 4. Ileri MS - cok sayida, multifokal
    img = _base_brain(seed=44)
    rng = np.random.default_rng(44)
    centers = [
        (165, 175, 11, 8, 0.30),
        (220, 185, 12, 9, -0.20),
        (155, 215, 9, 6, 0.50),
        (228, 220, 10, 7, -0.40),
        (190, 135, 8, 6, 0.10),
        (192, 110, 9, 6, 0.00),     # frontal
        (130, 195, 8, 5, 0.20),
        (255, 195, 8, 5, -0.30),
        (175, 270, 9, 6, 0.30),     # oksipital
        (210, 275, 8, 5, -0.40),
        (200, 160, 7, 5, 0.10),
        (180, 200, 6, 4, 0.00),
    ]
    for cx, cy, rx, ry, rot in centers:
        intensity = float(rng.uniform(0.95, 1.00))
        img = _add_lesion(img, cx, cy, rx, ry, intensity, rot)
    save(img, "04_ileri_ms.png")

    print("Tamamlandi.")


if __name__ == "__main__":
    main()
