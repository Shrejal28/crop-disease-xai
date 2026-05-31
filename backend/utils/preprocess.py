"""
preprocess.py
-------------
Image preprocessing utilities for the Crop Disease Detection pipeline.
Handles both file-path-based and base64-based image inputs.
"""

import io
import base64
from PIL import Image
import torchvision.transforms as transforms


# ── ImageNet normalisation statistics ──────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ── Standard inference transform ───────────────────────────────────────────
INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def preprocess_image(image_path: str):
    """
    Load an image from *image_path*, apply the standard inference transform,
    and return a 4-D tensor of shape (1, 3, 224, 224).

    Parameters
    ----------
    image_path : str
        Absolute or relative path to the image file.

    Returns
    -------
    torch.Tensor  – shape (1, 3, 224, 224), dtype float32
    """
    image = Image.open(image_path).convert("RGB")
    tensor = INFERENCE_TRANSFORM(image)
    return tensor.unsqueeze(0)          # add batch dimension


def decode_base64_image(base64_str: str) -> Image.Image:
    """
    Decode a base64-encoded image string and return a PIL Image (RGB).

    Parameters
    ----------
    base64_str : str
        Base64 string, optionally prefixed with a data-URI header such as
        ``data:image/png;base64,``.

    Returns
    -------
    PIL.Image.Image
    """
    # Strip optional data-URI prefix
    if "," in base64_str:
        base64_str = base64_str.split(",", 1)[1]

    image_bytes = base64.b64decode(base64_str)
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return image
