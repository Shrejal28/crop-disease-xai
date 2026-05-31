"""
predict.py
----------
Loads the trained EfficientNet-B2 model once at module level and exposes
``predict_disease(image_path)`` for single-image inference.
"""

import os
import torch
import torch.nn.functional as F
from torchvision import models

# ── Import preprocessing helper ────────────────────────────────────────────
# When run via app.py, backend/ is already on sys.path.
# When run standalone (e.g. during testing), add backend/ manually.
import sys as _sys
_backend_dir = os.path.join(os.path.dirname(__file__), "..")
if _backend_dir not in _sys.path:
    _sys.path.insert(0, _backend_dir)

from utils.preprocess import preprocess_image

# ── 38 PlantVillage class names (alphabetical, matching folder order) ───────
CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

NUM_CLASSES = len(CLASS_NAMES)   # 38

# ── Device ─────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Model path (relative to this file) ────────────────────────────────────
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "efficientnet_b2_plantvillage.pth")


def _build_model() -> torch.nn.Module:
    """Construct EfficientNet-B2 with a 38-class head."""
    model = models.efficientnet_b2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, NUM_CLASSES)
    return model


def _load_model() -> torch.nn.Module:
    """
    Load the trained weights from disk.
    Falls back to a randomly-initialised model if the weights file is not
    found (useful during development / CI).
    """
    model = _build_model()

    if os.path.exists(_MODEL_PATH):
        state_dict = torch.load(_MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict)
        print(f"[predict] Model loaded from {_MODEL_PATH}")
    else:
        print(
            f"[predict] WARNING: weights not found at {_MODEL_PATH}. "
            "Using randomly-initialised model — run train.py first."
        )

    model.to(DEVICE)
    model.eval()
    return model


# ── Load once at import time ───────────────────────────────────────────────
MODEL = _load_model()


def predict_disease(image_path: str) -> dict:
    """
    Run inference on a single image and return the top-1 prediction.

    Parameters
    ----------
    image_path : str
        Path to the image file.

    Returns
    -------
    dict with keys:
        class_name  – human-readable disease label
        confidence  – float, 0-100 (percentage)
        class_id    – int, index into CLASS_NAMES
    """
    tensor = preprocess_image(image_path).to(DEVICE)

    with torch.no_grad():
        logits = MODEL(tensor)                          # (1, 38)
        probs  = F.softmax(logits, dim=1)               # (1, 38)

    confidence, class_id = probs.max(dim=1)
    class_id   = class_id.item()
    confidence = round(confidence.item() * 100, 2)

    return {
        "class_name": CLASS_NAMES[class_id],
        "confidence": confidence,
        "class_id":   class_id,
    }
