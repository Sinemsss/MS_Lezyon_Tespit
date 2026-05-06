"""
MS Hastaligi Olasilik Siniflandiricisi
=======================================
Lezyon ozelliklerinden MS olasiligini tahmin eder.

McDonald 2017 kriterleri ve klinik literaturden esinlenen ozellik tabanli
bir model + kucuk bir RandomForest hibridi.

Onemli klinik gostergeler:
  - Lezyon sayisi >= 1 ovoid ve periventrikuler bolgede
  - Juxtakortikal/kortikal lezyonlarin varligi
  - Infratentorial (serebellum, beyin sapi) lezyonlar
  - Lezyon yuk (toplam alan)
  - Lezyon eksantrisitesi (MS lezyonlari genelde ovoid/elipsoid)
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


def _feature_vector(lesions: list[dict]) -> np.ndarray:
    """Lezyon listesini sabit boyutlu ozellik vektorune cevir."""
    if not lesions:
        return np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)

    n = len(lesions)
    total_area = sum(L["area_mm2"] for L in lesions)
    mean_area = total_area / n
    max_area = max(L["area_mm2"] for L in lesions)
    mean_ecc = np.mean([L["eccentricity"] for L in lesions])
    mean_int = np.mean([L["mean_intensity"] for L in lesions])

    periventricular = sum(1 for L in lesions if "periventrikuler" in L["region"])
    frontal = sum(1 for L in lesions if "frontal" in L["region"])
    occipital = sum(1 for L in lesions if "oksipital" in L["region"]
                                       or "serebellum" in L["region"])
    multi_region = len({L["region"].split()[0] for L in lesions})  # sol/sag/orta

    return np.array([
        n,                  # lezyon sayisi
        total_area,         # toplam yuk
        mean_area,
        max_area,
        mean_ecc,           # ovoid'lik
        mean_int,           # FLAIR hiperintens
        periventricular,    # PV
        frontal,
        occipital,          # infratentorial benzeri
        multi_region,       # multifokal
    ], dtype=np.float32)


# -----------------------------------------------------------------------------
# Sentetik egitim seti (literature dayali heuristik)
# Gercek bir McDonald-uyumlu setimiz olmadigindan kontrollu sentetik veriyle
# RandomForest egitilir. Cikti, klinik kararla degil sadece bilgilendirici amacliyla
# sunulur.
# -----------------------------------------------------------------------------
def _build_training_set(n_each: int = 400, seed: int = 42):
    rng = np.random.default_rng(seed)
    X, y = [], []

    # MS pozitif ornekleri: cok sayida lezyon, periventrikuler agirlikli, ovoid
    for _ in range(n_each):
        n = rng.integers(3, 25)
        total = rng.uniform(20, 600)
        mean = total / n
        maxa = mean * rng.uniform(1.5, 4.0)
        ecc = rng.uniform(0.55, 0.95)
        inten = rng.uniform(0.55, 0.95)
        pv = rng.integers(1, max(2, n // 2 + 1))
        fr = rng.integers(0, max(1, n // 3 + 1))
        oc = rng.integers(0, max(1, n // 4 + 1))
        mr = rng.integers(2, 4)
        X.append([n, total, mean, maxa, ecc, inten, pv, fr, oc, mr])
        y.append(1)

    # MS negatif ornekleri: az/sifir lezyon, kucuk, dusuk ekzantirisite
    for _ in range(n_each):
        n = rng.integers(0, 4)
        if n == 0:
            X.append([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]); y.append(0); continue
        total = rng.uniform(2, 30)
        mean = total / n
        maxa = mean * rng.uniform(1.0, 1.6)
        ecc = rng.uniform(0.10, 0.55)
        inten = rng.uniform(0.30, 0.65)
        pv = rng.integers(0, 2)
        fr = rng.integers(0, 2)
        oc = rng.integers(0, 2)
        mr = rng.integers(1, 3)
        X.append([n, total, mean, maxa, ecc, inten, pv, fr, oc, mr])
        y.append(0)

    return np.array(X, dtype=np.float32), np.array(y)


class MSClassifier:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=42, n_jobs=1
        )
        self._train()

    def _train(self):
        X, y = _build_training_set()
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, y)

    def predict(self, lesions: list[dict]) -> dict:
        feat = _feature_vector(lesions)
        Xs = self.scaler.transform(feat.reshape(1, -1))
        proba = float(self.model.predict_proba(Xs)[0, 1])

        # Klinik kriter destekli yorum (McDonald 2017'den esinlenildi)
        criteria = {
            "≥1 periventrikuler lezyon": any("periventrikuler" in L["region"] for L in lesions),
            "≥1 juxtakortikal/kortikal lezyon": any(
                L["region"].split()[0] in ("Sol", "Sag") and L["area_mm2"] > 5
                for L in lesions
            ),
            "≥1 infratentorial bolge lezyonu": any(
                "oksipital" in L["region"] or "serebellum" in L["region"]
                for L in lesions
            ),
            "Multifokal dagilim (≥2 bolge)": len({L["region"].split()[1] if len(L["region"].split()) > 1 else "" for L in lesions}) >= 2,
            "Ovoid lezyon morfolojisi (ecc>0.6)": any(L["eccentricity"] > 0.6 for L in lesions),
        }
        criteria_met = sum(1 for v in criteria.values() if v)

        if proba >= 0.75 and criteria_met >= 3:
            verdict = "MS lehine guclu bulgular"
            color = "danger"
        elif proba >= 0.55:
            verdict = "MS lehine bulgular - ileri tetkik onerilir"
            color = "warning"
        elif proba >= 0.30:
            verdict = "Suphesiz - takip onerilir"
            color = "caution"
        else:
            verdict = "MS lehine belirgin bulgu yok"
            color = "ok"

        # Ozellik onemleri (bu hasta icin acilim)
        importance = self.model.feature_importances_
        feat_names = ["lezyon sayisi", "toplam yuk (mm²)", "ortalama alan",
                      "max alan", "ekzantrisite", "yogunluk",
                      "periventrikuler", "frontal", "oksipital/serebellum",
                      "multifokal"]
        top_features = sorted(
            zip(feat_names, importance, feat.tolist()),
            key=lambda t: -t[1]
        )[:5]

        return {
            "ms_probability": round(proba, 3),
            "verdict": verdict,
            "verdict_color": color,
            "criteria": {k: bool(v) for k, v in criteria.items()},
            "criteria_met": criteria_met,
            "criteria_total": len(criteria),
            "top_features": [
                {"name": n, "importance": round(float(i), 3), "value": round(float(v), 2)}
                for n, i, v in top_features
            ],
        }


# Singleton
_classifier = None
def get_classifier() -> MSClassifier:
    global _classifier
    if _classifier is None:
        _classifier = MSClassifier()
    return _classifier
