"""
gradcam.py
----------
Grad-CAM explainability for EfficientNet-B2.

Uses the ``pytorch-grad-cam`` library to generate a class-activation heatmap
for the predicted class, overlays it on the original image, and returns the
result as a base64-encoded PNG string.
"""

import io
import base64

import cv2
import numpy as np
from PIL import Image

import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# ── Import shared model & preprocessing ───────────────────────────────────
from model.predict import MODEL, DEVICE
from utils.preprocess import preprocess_image, IMAGENET_MEAN, IMAGENET_STD

# ── Heatmap blend opacity ──────────────────────────────────────────────────
HEATMAP_OPACITY = 0.4


def _get_target_layer():
    """Return the last convolutional block of EfficientNet-B2."""
    # model.features is a Sequential; [-1] is the last MBConv block
    return [MODEL.features[-1]]


def _tensor_to_rgb_array(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert a normalised (1, 3, H, W) tensor back to a float32 RGB array
    in [0, 1] suitable for ``show_cam_on_image``.
    """
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std  = np.array(IMAGENET_STD,  dtype=np.float32)

    img = tensor.squeeze(0).cpu().numpy()   # (3, H, W)
    img = img.transpose(1, 2, 0)            # (H, W, 3)
    img = img * std + mean                  # de-normalise
    img = np.clip(img, 0.0, 1.0)
    return img.astype(np.float32)


def generate_gradcam(image_path: str, target_class: int | None = None) -> str:
    """
    Generate a Grad-CAM heatmap overlay for *image_path*.

    Parameters
    ----------
    image_path   : str
        Path to the input image.
    target_class : int | None
        Class index to explain.  If ``None`` the highest-scoring class is used
        (i.e. the predicted class).

    Returns
    -------
    str
        Base64-encoded PNG of the heatmap blended onto the original image,
        prefixed with ``data:image/png;base64,``.
    """
    # 1. Preprocess image → tensor
    input_tensor = preprocess_image(image_path).to(DEVICE)

    # 2. Build float32 RGB array for overlay (de-normalised)
    rgb_img = _tensor_to_rgb_array(input_tensor)

    # 3. Determine target class
    targets = None   # None → GradCAM uses the highest-scoring class
    if target_class is not None:
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        targets = [ClassifierOutputTarget(target_class)]

    # 4. Run Grad-CAM
    target_layers = _get_target_layer()
    with GradCAM(model=MODEL, target_layers=target_layers) as cam:
        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=targets,
        )                                   # shape: (1, H, W)
        grayscale_cam = grayscale_cam[0]    # (H, W)

    # 5. Overlay heatmap on original image
    visualization = show_cam_on_image(
        rgb_img,
        grayscale_cam,
        use_rgb=True,
        colormap=cv2.COLORMAP_JET,
        image_weight=1.0 - HEATMAP_OPACITY,
    )                                       # uint8 (H, W, 3)

    # 6. Encode as base64 PNG
    pil_image = Image.fromarray(visualization)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return f"data:image/png;base64,{b64_str}"
