"""
perturbations.py — reusable image corruptions for robustness testing.

Every perturbation takes a clean RGB image and returns a degraded copy.
The single public entry point is:

    perturb(image, ptype, severity, rng=None)

Design decisions (worth explaining in a viva):

* Perturbations are applied at the image's NATIVE resolution (32x32 for
  CIFAR-10, 224x224 for Caltech-101), *before* the image is resized for the model. That mimics a real
  camera producing a blurry / dark / noisy photo, which is what we want to
  simulate. Corrupting after upscaling would make the corruption artificially
  weaker (e.g. a 1-pixel blur on a 224px image is almost invisible).
* Severity is an integer 0..5. Level 0 is always the clean image, so every
  curve starts at the baseline. Levels 1..5 map to the hand-picked parameters
  in SEVERITY_PARAMS, chosen so level 1 is "barely noticeable" and level 5 is
  "a human can still often recognise the object, but it's hard".
* Random perturbations (noise) take an explicit numpy Generator. The
  evaluation code seeds it per image, so results are identical across runs,
  machines and DataLoader worker counts.
"""

from __future__ import annotations

from typing import Optional, Union

import cv2
import numpy as np
from PIL import Image

ImageLike = Union[np.ndarray, Image.Image]

# Order matters only for display (grid rows, plot legends).
PERTURBATION_TYPES: tuple[str, ...] = (
    "gaussian_blur",
    "brightness_dark",
    "brightness_bright",
    "rotation",
    "gaussian_noise",
    "salt_pepper",
)

SEVERITY_LEVELS: tuple[int, ...] = (1, 2, 3, 4, 5)

# Compound corruptions: two single perturbations applied one after the other at
# the SAME severity level. Real-world damage rarely comes alone (a dark photo is
# also noisy), and models are often much weaker against combinations.
COMBO_TYPES: dict[str, tuple[str, str]] = {
    "blur_noise": ("gaussian_blur", "gaussian_noise"),
    "dark_noise": ("brightness_dark", "gaussian_noise"),
    "rotation_blur": ("rotation", "gaussian_blur"),
}
ALL_TYPES: tuple[str, ...] = PERTURBATION_TYPES + tuple(COMBO_TYPES)

# Parameter used at each severity level 1..5 (index 0 -> level 1).
SEVERITY_PARAMS: dict[str, list[float]] = {
    # Standard deviation of the Gaussian kernel, in pixels (on a 32x32 image).
    "gaussian_blur": [0.5, 1.0, 1.5, 2.0, 3.0],
    # Multiplicative brightness factor (<1 darker, >1 brighter), clipped to [0, 255].
    "brightness_dark": [0.8, 0.6, 0.4, 0.25, 0.1],
    "brightness_bright": [1.3, 1.6, 2.0, 2.5, 3.0],
    # Rotation angle in degrees (counter-clockwise); level 5 = 90 degrees.
    "rotation": [18, 36, 54, 72, 90],
    # Noise standard deviation as a fraction of the full pixel range [0, 1].
    "gaussian_noise": [0.03, 0.06, 0.09, 0.12, 0.15],
    # Fraction of pixels replaced by pure black or pure white.
    "salt_pepper": [0.01, 0.03, 0.05, 0.10, 0.15],
}

# For LARGE images (more than 64 px on the short side, e.g. 224x224 photos) the blur
# strength is defined relative to the image size, so "level 3" looks about as strong
# on a 224 px photo as it would on a small one. Sigma = fraction * image side.
HIGHRES_MIN_SIZE = 64
HIGHRES_BLUR_FRACTION: list[float] = [0.0045, 0.009, 0.0155, 0.022, 0.036]   # 224 px -> 1, 2, 3.5, 4.9, 8


def blur_sigma(severity: int, size: int = 32) -> float:
    """Blur sigma (pixels) for ``severity`` 1..5 on an image whose short side is ``size``."""
    if size > HIGHRES_MIN_SIZE:
        return round(HIGHRES_BLUR_FRACTION[severity - 1] * size, 2)
    return SEVERITY_PARAMS["gaussian_blur"][severity - 1]


PRETTY_NAMES: dict[str, str] = {
    "gaussian_blur": "Gaussian blur",
    "brightness_dark": "Darker",
    "brightness_bright": "Brighter",
    "rotation": "Rotation",
    "gaussian_noise": "Gaussian noise",
    "salt_pepper": "Salt & pepper",
    "blur_noise": "Blur + noise",
    "dark_noise": "Dark + noise",
    "rotation_blur": "Rotation + blur",
}

_PARAM_FORMAT: dict[str, str] = {
    "gaussian_blur": "σ={:g}",
    "brightness_dark": "×{:g}",
    "brightness_bright": "×{:g}",
    "rotation": "{:g}°",
    "gaussian_noise": "σ={:g}",
    "salt_pepper": "{:.0%}",
}


# --------------------------------------------------------------------------- #
# Individual perturbations. All take/return uint8 RGB arrays of shape (H, W, 3).
# --------------------------------------------------------------------------- #
def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Blur with a Gaussian kernel.

    The kernel size is derived from sigma (covering +/-3 sigma), so a single
    number controls the strength. Blur removes high-frequency detail such as
    edges and textures — exactly the features CNNs rely on heavily.
    """
    ksize = 2 * int(np.ceil(3 * sigma)) + 1  # always odd, as OpenCV requires
    return cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma, sigmaY=sigma,
                            borderType=cv2.BORDER_REFLECT_101)


def adjust_brightness(img: np.ndarray, factor: float) -> np.ndarray:
    """Scale every pixel by ``factor`` and clip to [0, 255].

    Darkening compresses all values towards 0 (contrast is lost too);
    brightening pushes values into 255 where they saturate and detail is
    destroyed permanently ("blown-out highlights").
    """
    out = img.astype(np.float32) * factor
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate around the image centre, keeping the original size.

    Corners that come from outside the original image are filled with black.
    Note that this means rotation also introduces black borders, which are
    themselves a small distribution shift.
    """
    h, w = img.shape[:2]
    centre = ((w - 1) / 2.0, (h - 1) / 2.0)  # exact centre -> 90° is a clean rotation
    matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
    return cv2.warpAffine(img, matrix, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def gaussian_noise(img: np.ndarray, std: float, rng: np.random.Generator) -> np.ndarray:
    """Add zero-mean Gaussian noise (std given on a [0, 1] pixel scale).

    This models sensor noise in low light. The noise is independent per pixel
    and per channel, so it adds lots of fake high-frequency 'texture'.
    """
    x = img.astype(np.float32) / 255.0
    x = x + rng.normal(0.0, std, size=x.shape).astype(np.float32)
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def salt_and_pepper(img: np.ndarray, amount: float, rng: np.random.Generator) -> np.ndarray:
    """Set a random ``amount`` fraction of pixels to black (pepper) or white (salt).

    This models dead/hot pixels or transmission errors. Half of the affected
    pixels become white, half become black, and all three channels change
    together (a whole pixel dies, not one colour channel).
    """
    out = img.copy()
    u = rng.random(img.shape[:2])
    out[u < amount / 2] = 0                          # pepper
    out[(u >= amount / 2) & (u < amount)] = 255      # salt
    return out


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def perturb(image: ImageLike, ptype: str, severity: int,
            rng: Optional[np.random.Generator] = None) -> ImageLike:
    """Apply one perturbation at one severity level.

    Args:
        image: RGB image as a PIL Image or a uint8 numpy array (H, W, 3).
        ptype: one of PERTURBATION_TYPES.
        severity: integer 0..5. 0 returns an unchanged copy.
        rng: numpy Generator for random perturbations. If None, a generator
            seeded with 0 is used so the call is still deterministic.

    Returns:
        The perturbed image, in the same type as the input (PIL in -> PIL out,
        numpy in -> numpy out).
    """
    if ptype not in SEVERITY_PARAMS and ptype not in COMBO_TYPES:
        raise ValueError(f"Unknown perturbation '{ptype}'. Choose from {ALL_TYPES}.")
    if not (isinstance(severity, (int, np.integer)) and 0 <= severity <= 5):
        raise ValueError(f"severity must be an int in 0..5, got {severity!r}")

    was_pil = isinstance(image, Image.Image)
    img = np.array(image.convert("RGB") if was_pil else image, dtype=np.uint8, copy=True)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected an RGB image of shape (H, W, 3), got {img.shape}")

    rng = rng if rng is not None else np.random.default_rng(0)
    if severity > 0 and ptype in COMBO_TYPES:
        for sub in COMBO_TYPES[ptype]:
            img = perturb(img, sub, severity, rng)
    elif severity > 0:
        p = SEVERITY_PARAMS[ptype][severity - 1]
        if ptype == "gaussian_blur":
            p = blur_sigma(severity, min(img.shape[:2]))
            img = gaussian_blur(img, p)
        elif ptype in ("brightness_dark", "brightness_bright"):
            img = adjust_brightness(img, p)
        elif ptype == "rotation":
            img = rotate(img, p)
        elif ptype == "gaussian_noise":
            img = gaussian_noise(img, p, rng)
        elif ptype == "salt_pepper":
            img = salt_and_pepper(img, p, rng)

    return Image.fromarray(img) if was_pil else img


def median_defense(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """A simple *defence*: median-filter the image before classification.

    A median filter replaces each pixel by the median of its neighbourhood, so
    isolated black/white pixels (salt & pepper) vanish almost completely. The
    price is a little blur on every image, which can slightly lower clean
    accuracy — a classic robustness/accuracy trade-off.
    """
    return cv2.medianBlur(np.ascontiguousarray(image, dtype=np.uint8), ksize)


def param_label(ptype: str, severity: int, size: int = 32) -> str:
    """Just the parameter part, e.g. ``'54°'`` (empty string for severity 0).

    ``size`` is the image's short side in pixels; it only matters for blur.
    """
    if severity == 0:
        return ""
    if ptype in COMBO_TYPES:
        return " + ".join(param_label(sub, severity, size) for sub in COMBO_TYPES[ptype])
    if ptype == "gaussian_blur":
        return _PARAM_FORMAT[ptype].format(blur_sigma(severity, size))
    return _PARAM_FORMAT[ptype].format(SEVERITY_PARAMS[ptype][severity - 1])


def describe(ptype: str, severity: int, size: int = 32) -> str:
    """Human-readable label, e.g. ``describe('rotation', 3) -> 'Rotation 54°'``."""
    if severity == 0:
        return "Clean"
    return f"{PRETTY_NAMES[ptype]} {param_label(ptype, severity, size)}"
