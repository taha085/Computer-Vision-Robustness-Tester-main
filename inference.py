"""
inference.py — light-weight model loading and prediction for the web app.

Kept separate from the Streamlit page so it can be tested without a browser.
It mirrors the preprocessing used during training/testing in the main project:
32x32 RGB image -> upsample to 224 -> ImageNet normalisation -> ResNet18.
"""

from __future__ import annotations

import json
import os
from typing import Optional, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

CIFAR10_CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck")

CIFAR100_CLASSES = (
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle", "bicycle",
    "bottle", "bowl", "boy", "bridge", "bus", "butterfly", "camel", "can", "castle",
    "caterpillar", "cattle", "chair", "chimpanzee", "clock", "cloud", "cockroach", "couch",
    "crab", "crocodile", "cup", "dinosaur", "dolphin", "elephant", "flatfish", "forest", "fox",
    "girl", "hamster", "house", "kangaroo", "keyboard", "lamp", "lawn_mower", "leopard", "lion",
    "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain", "mouse", "mushroom",
    "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear", "pickup_truck", "pine_tree",
    "plain", "plate", "poppy", "porcupine", "possum", "rabbit", "raccoon", "ray", "road",
    "rocket", "rose", "sea", "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake",
    "spider", "squirrel", "streetcar", "sunflower", "sweet_pepper", "table", "tank",
    "telephone", "television", "tiger", "tractor", "train", "trout", "tulip", "turtle",
    "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm")
assert len(CIFAR100_CLASSES) == 100

# Everything that differs between the two versions of the project.
DATASETS = {
    "cifar10": {"label": "CIFAR-10 (10 classes)", "classes": CIFAR10_CLASSES,
                "files": {"Standard": "resnet18_cifar10.pt",
                          "Robust (trained on corruptions)": "resnet18_cifar10_robust.pt"},
                "results": "results"},
    "cifar100": {"label": "CIFAR-100 (100 classes)", "classes": CIFAR100_CLASSES,
                 "files": {"Standard": "resnet18_cifar100.pt",
                           "Robust (trained on corruptions)": "resnet18_cifar100_robust.pt"},
                 "results": "results_cifar100"},
    # Real photos, 224x224. The class names are read from results_caltech101/classes.json
    # (written by main.py during the Colab run), see load_class_names().
    "caltech101": {"label": "Caltech-101 (101 classes, real photos)", "classes": None,
                   "files": {"Standard": "resnet18_caltech101.pt",
                             "Robust (trained on corruptions)": "resnet18_caltech101_robust.pt"},
                   "results": "results_caltech101", "size": 224, "num_classes": 101},
}


def image_size(dataset: str) -> int:
    """Side length (pixels) of the images a dataset's model was trained and tested on."""
    return DATASETS[dataset].get("size", 32)


def load_class_names(dataset: str, base_dir: str) -> tuple[str, ...]:
    """Class names of a dataset. Caltech-101 reads them from classes.json (Colab output)."""
    cfg = DATASETS[dataset]
    if cfg["classes"] is not None:
        return tuple(cfg["classes"])
    for folder in (cfg["results"], "models"):
        path = os.path.join(base_dir, folder, "classes.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                return tuple(json.load(f))
    return tuple(f"class {i}" for i in range(cfg["num_classes"]))

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224  # the main project's default input size

_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize(IMAGE_SIZE, antialias=True),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def to_model_image(source: Image.Image, size: int = 32) -> np.ndarray:
    """Any photo -> ``size`` x ``size`` uint8 RGB array (32 for CIFAR, 224 for Caltech-101).

    The photo is centre-cropped to a square first so objects are not squashed.
    """
    arr = np.array(source.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    return cv2.resize(arr[top:top + s, left:left + s], (size, size), interpolation=cv2.INTER_AREA)


def enlarge(image: np.ndarray, size: int = 256) -> np.ndarray:
    """Blow a small image up with nearest-neighbour so you can SEE the real pixels.

    Images that are already large (Caltech-101, 224 px) are shown as they are."""
    if image.shape[0] >= 200:
        return image
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_NEAREST)


def available_datasets(models_dir: str) -> list[str]:
    """Datasets (keys of DATASETS) that have at least one model file in ``models_dir``."""
    return [k for k in DATASETS if available_models(models_dir, k)]


def available_models(models_dir: str, dataset: str = "cifar10") -> dict[str, str]:
    """The models of ``dataset`` whose checkpoint file exists in ``models_dir``."""
    found = {}
    for name, fname in DATASETS[dataset]["files"].items():
        path = os.path.join(models_dir, fname)
        if os.path.isfile(path):
            found[name] = path
    return found


def load_model(path: str, num_classes: Optional[int] = None) -> nn.Module:
    """Build a ResNet18 and load the fine-tuned weights (CPU).

    The size of the output layer is read from the file itself, so a model with any
    number of classes loads correctly (``num_classes`` is only a fallback).
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    n_out = int(state["fc.weight"].shape[0]) if "fc.weight" in state else (num_classes or 10)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, n_out)
    model.load_state_dict(state)
    return model.eval()


@torch.inference_mode()
def predict_probs(model: nn.Module, image: np.ndarray) -> np.ndarray:
    """Softmax probabilities (10,) for one 32x32 uint8 RGB image."""
    x = _TRANSFORM(image).unsqueeze(0)
    return torch.softmax(model(x).float(), dim=1)[0].numpy()


def _name(classes: Sequence[str], i: int) -> str:
    """Class name for index i (falls back to 'class i' if the name list is too short)."""
    return classes[i].replace("_", " ") if i < len(classes) else f"class {i}"


def top_k(probs: np.ndarray, k: int = 3,
          classes: Sequence[str] = CIFAR10_CLASSES) -> list[tuple[str, float]]:
    """The k most likely classes as (name, probability)."""
    order = np.argsort(probs)[::-1][:k]
    return [(_name(classes, i), float(probs[i])) for i in order]


def sweep(model: nn.Module, image: np.ndarray, ptype: str, perturb_fn,
          class_index: Optional[int] = None, seed: int = 42,
          classes: Sequence[str] = CIFAR10_CLASSES) -> tuple[list[float], list[str]]:
    """Run severities 0..5 and return (probability of one class, predicted label) per level.

    ``class_index`` defaults to the class the model predicts on the clean image,
    so the curve shows how fast the model's belief in its original answer collapses.
    """
    probs_per_level = [predict_probs(model, perturb_fn(image, ptype, s, np.random.default_rng(seed)))
                       for s in range(6)]
    if class_index is None:
        class_index = int(np.argmax(probs_per_level[0]))
    return ([float(p[class_index]) for p in probs_per_level],
            [_name(classes, int(np.argmax(p))) for p in probs_per_level])
