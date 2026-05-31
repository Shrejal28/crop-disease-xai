"""
app.py
------
Flask REST API for the Crop Disease Detection with Explainability (XAI) project.

Endpoints
---------
POST /predict  – upload an image, get disease name + confidence
POST /explain  – upload an image, get Grad-CAM heatmap as base64 PNG
GET  /classes  – list all 38 PlantVillage class names
GET  /health   – liveness check

The EfficientNet-B2 model is loaded once at startup (not per request).
"""

import os
import sys
import uuid
import traceback

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ── Make sure sibling packages are importable ──────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

# ── Import model modules (model is loaded at import time) ─────────────────
from model.predict import predict_disease, CLASS_NAMES
from model.gradcam  import generate_gradcam

# ── App setup ─────────────────────────────────────────────────────────────
_HERE         = os.path.dirname(__file__)
FRONTEND_DIR  = os.path.abspath(os.path.join(_HERE, "..", "frontend"))

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
CORS(app)   # allow all origins (tighten in production)

# ── Upload folder ─────────────────────────────────────────────────────────
UPLOAD_FOLDER = os.path.join(_HERE, "..", "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}


# ══════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════

def _allowed_file(filename: str) -> bool:
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def _save_upload(file_storage) -> str:
    """
    Save an uploaded FileStorage object to UPLOAD_FOLDER with a unique name.
    Returns the absolute path to the saved file.
    """
    ext      = file_storage.filename.rsplit(".", 1)[-1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    path     = os.path.join(UPLOAD_FOLDER, filename)
    file_storage.save(path)
    return path


def _error(message: str, status: int = 400):
    return jsonify({"error": message}), status


# ══════════════════════════════════════════════════════════════════════════
# Routes
# ══════════════════════════════════════════════════════════════════════════

@app.route("/", methods=["GET"])
def index():
    """Serve the frontend."""
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/health", methods=["GET"])
def health():
    """Liveness check."""
    return jsonify({"status": "ok"})


@app.route("/classes", methods=["GET"])
def classes():
    """Return the list of all 38 PlantVillage class names."""
    return jsonify({"classes": CLASS_NAMES, "count": len(CLASS_NAMES)})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept a multipart/form-data image upload and return the top-1 prediction.

    Returns
    -------
    JSON:
        disease_name  – str
        confidence    – float (0-100)
        class_id      – int
    """
    try:
        # ── Validate request ───────────────────────────────────────────────
        if "image" not in request.files:
            return _error("No image field in request. Send as multipart/form-data with key 'image'.")

        file = request.files["image"]

        if file.filename == "":
            return _error("Empty filename.")

        if not _allowed_file(file.filename):
            return _error(
                f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            )

        # ── Save & predict ─────────────────────────────────────────────────
        image_path = _save_upload(file)

        result = predict_disease(image_path)

        return jsonify({
            "disease_name": result["class_name"],
            "confidence":   result["confidence"],
            "class_id":     result["class_id"],
        })

    except Exception as exc:
        traceback.print_exc()
        return _error(f"Prediction failed: {str(exc)}", status=500)


@app.route("/explain", methods=["POST"])
def explain():
    """
    Accept a multipart/form-data image upload and return a Grad-CAM heatmap.

    Optional form field:
        class_id – int, class to explain (defaults to predicted class)

    Returns
    -------
    JSON:
        heatmap  – base64-encoded PNG string (data:image/png;base64,…)
        class_id – int
    """
    try:
        # ── Validate request ───────────────────────────────────────────────
        if "image" not in request.files:
            return _error("No image field in request.")

        file = request.files["image"]

        if file.filename == "" or not _allowed_file(file.filename):
            return _error("Invalid or missing image file.")

        # ── Optional target class ──────────────────────────────────────────
        target_class = None
        if "class_id" in request.form:
            try:
                target_class = int(request.form["class_id"])
                if not (0 <= target_class < len(CLASS_NAMES)):
                    return _error(f"class_id must be between 0 and {len(CLASS_NAMES) - 1}.")
            except ValueError:
                return _error("class_id must be an integer.")

        # ── Save & generate heatmap ────────────────────────────────────────
        image_path = _save_upload(file)

        heatmap_b64 = generate_gradcam(image_path, target_class=target_class)

        return jsonify({
            "heatmap":  heatmap_b64,
            "class_id": target_class,
        })

    except Exception as exc:
        traceback.print_exc()
        return _error(f"Explanation failed: {str(exc)}", status=500)


# ══════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
