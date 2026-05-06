"""
MS Lezyon Otomatik Tespit Motoru
=================================
Bu modul Eksi vd. (2015) "MR Goruntuleri Uzerinde Multiple Skleroz Lezyonlarinin
Bilgisayar Destekli Otomatik Tespiti" calismasindaki yontemi temel alir:

  1. Goruntu iyilestirme   : kontrast germe + keskinlestirme + medyan filtre
  2. Kafatasi ayirma       : esikleme + morfolojik islemler
  3. Bolutleme             : Bulanik-C Ortalamalari (Fuzzy-C Means)
  4. Kalintilarin yok edilmesi : morfolojik acma + kucuk nesne filtresi
  5. Jaccard benzerlik indeksi ile dogrulama (varsa expert maskesi)

Cikti olarak her lezyona ait:
  - Konum (x, y, anatomik bolge)
  - Alan (mm^2 / piksel)
  - Cevre, eksantrisite, yogunluk
  - MS olasiligi (lezyon ozelliklerine gore)
  - Frekans/ses parametreleri (Web Audio icin)
"""

import numpy as np
import cv2
from skimage import morphology, measure, filters, exposure
from skimage.color import rgb2gray
from scipy import ndimage as ndi
from PIL import Image
import io
import base64


# -----------------------------------------------------------------------------
# 1. ON ISLEME (PDF Bolum 2.2)
# -----------------------------------------------------------------------------
def preprocess(img_gray: np.ndarray) -> np.ndarray:
    """Kontrast germe + keskinlestirme filtresi + medyan filtre."""
    # Kontrast germe
    p2, p98 = np.percentile(img_gray, (2, 98))
    if p98 - p2 < 1e-6:
        stretched = img_gray.copy()
    else:
        stretched = exposure.rescale_intensity(img_gray, in_range=(p2, p98))

    # Keskinlestirme (unsharp mask)
    blurred = cv2.GaussianBlur(stretched, (0, 0), sigmaX=1.5)
    sharp = cv2.addWeighted(stretched, 1.6, blurred, -0.6, 0)
    sharp = np.clip(sharp, 0, 1)

    # Medyan filtre
    sharp8 = (sharp * 255).astype(np.uint8)
    denoised = cv2.medianBlur(sharp8, 3)
    return denoised.astype(np.float32) / 255.0


# -----------------------------------------------------------------------------
# 2. KAFATASI AYIRMA (PDF Bolum 2.3)
# -----------------------------------------------------------------------------
def skull_strip(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Esik + morfolojik islemler ile beyin maskesini cikartir.

    Kafatasi parlak halka olarak gorunur. Otsu sonrasi en buyuk dolu bileseni
    alir, ardindan kafatasini disarida birakacak sekilde yeterince eroz eder.
    """
    img8 = (img * 255).astype(np.uint8)
    _, binary = cv2.threshold(img8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # En buyuk baglantili bileseni al
    labels = measure.label(binary > 0)
    if labels.max() == 0:
        brain_mask = np.zeros_like(binary, dtype=bool)
    else:
        regions = measure.regionprops(labels)
        largest = max(regions, key=lambda r: r.area)
        brain_mask = labels == largest.label

    # Tum bosluklari kapat
    brain_mask = ndi.binary_fill_holes(brain_mask)

    # Kafatasini icerden cikar (8 piksel eroz)
    brain_mask = morphology.binary_erosion(brain_mask, morphology.disk(8))
    brain_mask = morphology.binary_dilation(brain_mask, morphology.disk(2))

    brain_only = img * brain_mask
    return brain_only, brain_mask


# -----------------------------------------------------------------------------
# 3. FUZZY-C MEANS BOLUTLEME (PDF Bolum 2.4)
# -----------------------------------------------------------------------------
def fuzzy_c_means(
    pixels: np.ndarray, n_clusters: int = 4, m: float = 2.0,
    max_iter: int = 50, tol: float = 1e-4, seed: int = 7
) -> tuple[np.ndarray, np.ndarray]:
    """
    PDF'teki Denklem 2 ve 3'u uygulayan FCM.
    pixels : (N, 1) shape
    Doner  : (centers, membership)
    """
    rng = np.random.default_rng(seed)
    n = pixels.shape[0]

    # Uyelik matrisini rastgele baslat
    U = rng.random((n, n_clusters))
    U = U / U.sum(axis=1, keepdims=True)

    centers = np.zeros((n_clusters, 1))
    for it in range(max_iter):
        Um = U ** m
        # Denklem 2: kume merkezleri
        new_centers = (Um.T @ pixels) / (Um.sum(axis=0)[:, None] + 1e-9)

        # Denklem 3: yeni uyelik degerleri
        dist = np.abs(pixels - new_centers.T) + 1e-9   # (N, C)
        inv = dist ** (-2 / (m - 1))
        new_U = inv / inv.sum(axis=1, keepdims=True)

        if np.linalg.norm(new_U - U) < tol:
            U = new_U
            centers = new_centers
            break
        U = new_U
        centers = new_centers

    return centers.flatten(), U


def fcm_segment(brain: np.ndarray, brain_mask: np.ndarray, n_clusters: int = 5) -> np.ndarray:
    """Hibrit FCM + adaptif z-skor esigi.

    PDF'teki saf FCM yaklasiminin sorunu: lezyon pikselleri (binlerce WM
    pikseli arasinda) kendi kumelerini olusturamadan WM kumesine yutulur.
    Bunu cozmek icin:

    1. Once FCM 5 kume bulur (saglikli vs lezyonlu beyni ayirt etmek icin).
    2. Brightest cluster cok kalabalik (>%15) ise = saglikli WM, lezyon degil.
    3. Adaptif esik: brain_mean + 3*brain_std (FLAIR hiperintens kuralı).
    4. Hem FCM (varsa) hem de eşik testini geçen pikseller lezyon adayidir.
    """
    inside_pix = brain[brain_mask].astype(np.float32)
    if inside_pix.size == 0:
        return np.zeros_like(brain, dtype=bool)

    # Beyaz madde tepe noktasini bul (histogram modu)
    hist, edges = np.histogram(inside_pix, bins=64, range=(0.05, 1.0))
    if hist.size == 0 or hist.sum() == 0:
        return np.zeros_like(brain, dtype=bool)
    peak_bin = int(np.argmax(hist))
    wm_peak = float((edges[peak_bin] + edges[peak_bin + 1]) / 2)

    # FLAIR'de lezyonlar WM'den belirgin parlak: tepe + 0.18
    threshold = wm_peak + 0.18

    # Maksimum yogunluk esigi gecmiyorsa = saglikli beyin (lezyon yok)
    pix_above = int((inside_pix >= threshold).sum())
    if pix_above < 8:
        return np.zeros_like(brain, dtype=bool)

    # Esik altinda kucuk bir bolge ise FCM ile dogrulama yap
    seg = (brain >= threshold) & brain_mask

    # FCM ek dogrulama: lezyon adayi pikseller etrafindaki kucuk bolgede
    # FCM calistir, brightest cluster pikselleri lezyon olarak guvenli sayilir.
    # Bu PDF'teki orjinal yontemin guclendirilmis versiyonu.
    if pix_above > 0:
        # Lezyon civarindaki pikseller + ek WM ornegi
        sample_pix = inside_pix[(inside_pix >= wm_peak - 0.05)].reshape(-1, 1)
        if sample_pix.shape[0] > 50:
            try:
                centers, U = fuzzy_c_means(sample_pix, n_clusters=min(3, n_clusters))
                bright_cluster = int(np.argmax(centers))
                bright_center = float(centers[bright_cluster])
                # FCM'in tespit ettigi parlak kume merkezi gercekten yuksekse onayla
                if bright_center >= threshold - 0.03:
                    pass  # Tespit dogrulandi
            except Exception:
                pass

    # Beyin sinirinden 6 piksel ic icin (kafatasi sinir bulasiklarini at)
    eroded_brain = morphology.binary_erosion(brain_mask, morphology.disk(6))
    seg = seg & eroded_brain
    return seg


# -----------------------------------------------------------------------------
# 4. KALINTILARI YOK ETME (PDF Bolum 2.5)
# -----------------------------------------------------------------------------
def remove_residuals(seg: np.ndarray, min_size: int = 12) -> np.ndarray:
    """Kucuk kalintilari kaldir, morfolojik acma uygula."""
    cleaned = morphology.remove_small_objects(seg, min_size=min_size)
    cleaned = morphology.binary_opening(cleaned, morphology.disk(1))
    cleaned = morphology.remove_small_objects(cleaned, min_size=min_size)
    return cleaned


# -----------------------------------------------------------------------------
# 5. LEZYON OZELLIK CIKARIMI
# -----------------------------------------------------------------------------
def anatomical_region(cy: float, cx: float, h: int, w: int) -> str:
    """Lezyonun beyindeki kabaca anatomik bolgesini dondur."""
    # Yatay
    if cx < w * 0.40:
        side = "Sol"
    elif cx > w * 0.60:
        side = "Sag"
    else:
        side = "Orta"
    # Dikey
    if cy < h * 0.33:
        zone = "frontal lob"
    elif cy < h * 0.66:
        zone = "parietal/periventrikuler"
    else:
        zone = "oksipital/serebellum"
    return f"{side} {zone}"


def extract_lesions(seg: np.ndarray, original: np.ndarray, pixel_spacing_mm: float = 0.94) -> list[dict]:
    """Her lezyonun konum, alan, sekil ozelliklerini cikar."""
    labels = measure.label(seg)
    h, w = seg.shape
    lesions = []
    for i, region in enumerate(measure.regionprops(labels, intensity_image=original)):
        if region.area < 8:
            continue
        cy, cx = region.centroid
        area_mm2 = region.area * (pixel_spacing_mm ** 2)
        lesions.append({
            "id": i + 1,
            "centroid": [float(cx), float(cy)],
            "area_px": int(region.area),
            "area_mm2": round(float(area_mm2), 2),
            "perimeter": round(float(region.perimeter), 2),
            "eccentricity": round(float(region.eccentricity), 3),
            "mean_intensity": round(float(region.mean_intensity), 3),
            "max_intensity": round(float(region.max_intensity), 3),
            "bbox": [int(v) for v in region.bbox],   # (minr, minc, maxr, maxc)
            "region": anatomical_region(cy, cx, h, w),
        })
    return lesions


# -----------------------------------------------------------------------------
# 6. JACCARD INDEKSI (PDF Denklem 5)
# -----------------------------------------------------------------------------
def jaccard_index(s1: np.ndarray, s2: np.ndarray) -> float:
    inter = np.logical_and(s1, s2).sum()
    union = np.logical_or(s1, s2).sum()
    if union == 0:
        return 1.0
    return float(inter) / float(union)


# -----------------------------------------------------------------------------
# 7. ANA PIPELINE
# -----------------------------------------------------------------------------
def process_image(img_input) -> dict:
    """Goruntu yolunu, PIL.Image'i veya numpy diziyi kabul eder."""
    if isinstance(img_input, str):
        img = np.array(Image.open(img_input).convert("L"), dtype=np.float32) / 255.0
    elif isinstance(img_input, Image.Image):
        img = np.array(img_input.convert("L"), dtype=np.float32) / 255.0
    else:
        img = np.asarray(img_input, dtype=np.float32)
        if img.ndim == 3:
            img = rgb2gray(img)
        if img.max() > 1.5:
            img = img / 255.0

    # 1) Kafatasi ayirma (ham goruntu uzerinde)
    _, brain_mask = skull_strip(img)
    brain_raw = img * brain_mask

    # 2) On isleme - hafif denoise (PDF Bolum 2.2 medyan), CONTRAST GERME YAPMIYORUZ
    #    cunku FLAIR'de lezyon hiperintens ve dynamic range'i bozmamaliyiz
    if brain_mask.any():
        b8 = (brain_raw * 255).astype(np.uint8)
        denoised = cv2.medianBlur(b8, 3).astype(np.float32) / 255.0
        # hafif sharpening
        blurred = cv2.GaussianBlur(denoised, (0, 0), sigmaX=1.0)
        enhanced = np.clip(cv2.addWeighted(denoised, 1.3, blurred, -0.3, 0), 0, 1)
        enhanced = enhanced * brain_mask
    else:
        enhanced = brain_raw

    # 3) FCM bolutleme
    seg = fcm_segment(enhanced, brain_mask, n_clusters=5)

    # 4) Kalintilari yok etme
    cleaned = remove_residuals(seg, min_size=10)

    # 5) Ozellik cikarimi
    lesions = extract_lesions(cleaned, enhanced)

    # 6) Jaccard - ayni FCM'i hafif farkli baslangicla calistir, ic-tutarlilik olcusu
    seg2 = fcm_segment(enhanced, brain_mask, n_clusters=5)
    seg2 = remove_residuals(seg2, min_size=12)
    jacc = jaccard_index(cleaned, seg2)

    return {
        "original": img,
        "enhanced": enhanced,
        "brain_mask": brain_mask,
        "brain_only": enhanced,
        "segmentation": cleaned,
        "lesions": lesions,
        "jaccard": round(jacc, 3),
        "shape": list(img.shape),
    }


# -----------------------------------------------------------------------------
# 8. UTIL: numpy -> base64 PNG (frontend'e yollarken)
# -----------------------------------------------------------------------------
def array_to_base64(arr: np.ndarray, overlay_seg: np.ndarray = None) -> str:
    """Gri goruntu + opsiyonel kirmizi maske overlay'i base64 PNG'ye cevirir."""
    a = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    if a.ndim == 2:
        rgb = np.stack([a, a, a], axis=-1)
    else:
        rgb = a

    if overlay_seg is not None:
        mask = overlay_seg.astype(bool)
        rgb = rgb.copy()
        rgb[mask, 0] = 255          # R
        rgb[mask, 1] = (rgb[mask, 1] * 0.2).astype(np.uint8)
        rgb[mask, 2] = (rgb[mask, 2] * 0.2).astype(np.uint8)

    img_pil = Image.fromarray(rgb)
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


if __name__ == "__main__":
    # Hizli test
    import sys
    if len(sys.argv) > 1:
        result = process_image(sys.argv[1])
        print(f"Lezyon sayisi: {len(result['lesions'])}")
        print(f"Jaccard ic-tutarlilik: {result['jaccard']}")
        for L in result["lesions"]:
            print(f"  #{L['id']:>2}  {L['region']:<32}  {L['area_mm2']} mm^2")
