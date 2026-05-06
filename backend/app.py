"""
NeuroSonic - MS Lezyon Tespit ve Sonifikasyon Sistemi
=======================================================
Flask web uygulamasi. Frontend HTML/CSS/JS ile servis edilir;
goruntu islemler Python tarafinda yapilir.

Endpoints:
  GET  /                  -> Ana sayfa
  GET  /samples           -> Demo MR goruntu listesi
  POST /api/analyze       -> Goruntu yukle, analiz sonucu JSON dondur
  POST /api/analyze-sample -> Demo goruntu sec (filename), analiz et
"""

import os
import io
import sys
import base64

from flask import Flask, request, jsonify, render_template, send_from_directory
from PIL import Image
import numpy as np

# Modullerimiz
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from lesion_detector import process_image, array_to_base64
from ms_classifier import get_classifier
from sonification import lesions_to_sound


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE_DIR = os.path.join(BASE_DIR, "frontend", "templates")
STATIC_DIR = os.path.join(BASE_DIR, "frontend", "static")
SAMPLES_DIR = os.path.join(STATIC_DIR, "samples")

app = Flask(__name__,
            template_folder=TEMPLATE_DIR,
            static_folder=STATIC_DIR,
            static_url_path="/static")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/samples")
def list_samples():
    if not os.path.isdir(SAMPLES_DIR):
        return jsonify([])
    files = sorted([
        f for f in os.listdir(SAMPLES_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])
    return jsonify([
        {"filename": f, "url": f"/static/samples/{f}"} for f in files
    ])


def _analyze(pil_img: Image.Image) -> dict:
    """Ortak analiz pipeline'i."""
    result = process_image(pil_img)
    classifier = get_classifier()
    diagnosis = classifier.predict(result["lesions"])
    sound = lesions_to_sound(result["lesions"], result["shape"])

    payload = {
        "ok": True,
        "shape": result["shape"],
        "jaccard": result["jaccard"],
        "lesion_count": len(result["lesions"]),
        "lesions": result["lesions"],
        "diagnosis": diagnosis,
        "sound": sound,
        "images": {
            "original": array_to_base64(result["original"]),
            "enhanced": array_to_base64(result["enhanced"]),
            "brain_mask": array_to_base64(
                result["brain_mask"].astype(np.float32)
            ),
            "segmentation": array_to_base64(
                result["original"], overlay_seg=result["segmentation"]
            ),
        },
    }
    return payload


@app.route("/api/analyze", methods=["POST"])
def analyze():
    try:
        if "image" not in request.files:
            return jsonify({"ok": False, "error": "image bulunamadi"}), 400
        f = request.files["image"]
        pil = Image.open(io.BytesIO(f.read()))
        return jsonify(_analyze(pil))
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/analyze-sample", methods=["POST"])
def analyze_sample():
    try:
        data = request.get_json(force=True)
        fname = data.get("filename", "")
        path = os.path.join(SAMPLES_DIR, os.path.basename(fname))
        if not os.path.isfile(path):
            return jsonify({"ok": False, "error": "Ornek bulunamadi"}), 404
        pil = Image.open(path)
        return jsonify(_analyze(pil))
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    print("=" * 60)
    print("NeuroSonic - MS Lezyon Tespit & Sonifikasyon Sistemi")
    print("=" * 60)
    print(f"Tarayicidan acin: http://127.0.0.1:{port}")
    print("=" * 60)
    app.run(host=host, port=port, debug=False)
