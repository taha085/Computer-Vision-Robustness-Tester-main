"""
caltech101.py — the Caltech-101 dataset (101 object classes, real photos) for the tester.

Caltech-101 has about 9,000 photos of roughly 300x200 pixels in 101 categories
(accordion, airplane, anchor, ant, ... yin_yang). It has no official train/test
split, so we make a fixed, seeded 80% / 20% split INSIDE every class.

Every image is returned as a 224x224 RGB PIL image (shorter side resized to 224,
then centre-cropped). Damage is therefore applied at 224x224, the same size the
model sees, so no detail is invented by up-scaling.

Where to put the data
  Put ``caltech-101.zip`` (from https://data.caltech.edu/records/mzrjq-6wc02, about 137 MB)
  OR ``101_ObjectCategories.tar.gz`` into the data folder. It is unpacked automatically.
  If an unpacked ``101_ObjectCategories`` folder is already there, it is used as it is.
  If nothing is found, torchvision tries to download it.
"""

from __future__ import annotations

import os
import tarfile
import zipfile
from typing import Optional

import numpy as np
from PIL import Image

FOLDER = "101_ObjectCategories"
IGNORED = {"BACKGROUND_Google"}           # clutter images, not a real class
IMAGE_EXT = (".jpg", ".jpeg", ".png")


def _find_folder(root: str) -> Optional[str]:
    """Path of an unpacked 101_ObjectCategories folder inside ``root`` (or None)."""
    for base, dirs, _ in os.walk(root):
        if FOLDER in dirs:
            return os.path.join(base, FOLDER)
        if base.count(os.sep) - root.count(os.sep) >= 3:      # do not search too deep
            dirs[:] = []
    return None


def prepare(root: str) -> str:
    """Make sure the images are unpacked in ``root`` and return the folder path."""
    os.makedirs(root, exist_ok=True)
    found = _find_folder(root)
    if found:
        return found

    zip_path = os.path.join(root, "caltech-101.zip")
    tar_path = os.path.join(root, FOLDER + ".tar.gz")
    if os.path.isfile(zip_path):
        print(f"Unpacking {zip_path} (first time only) ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(root)
    if not _find_folder(root):
        for base, _, files in os.walk(root):                  # tar.gz may be inside the zip
            if FOLDER + ".tar.gz" in files:
                tar_path = os.path.join(base, FOLDER + ".tar.gz")
                break
        if os.path.isfile(tar_path):
            print(f"Unpacking {tar_path} (first time only) ...")
            with tarfile.open(tar_path) as t:
                t.extractall(root)
    found = _find_folder(root)
    if found:
        return found

    try:                                                      # last resort: torchvision download
        from torchvision import datasets
        datasets.Caltech101(root=root, download=True)
    except Exception as exc:                                  # noqa: BLE001
        raise FileNotFoundError(
            f"Caltech-101 was not found in '{root}' and could not be downloaded ({exc}).\n"
            "Download 'caltech-101.zip' from https://data.caltech.edu/records/mzrjq-6wc02 "
            "and put it, without unzipping, into that folder.") from exc
    found = _find_folder(root)
    if not found:
        raise FileNotFoundError(f"Could not find '{FOLDER}' under '{root}' after downloading.")
    return found


def square_resize(img: Image.Image, size: int) -> Image.Image:
    """Shorter side -> ``size``, then centre-crop to size x size (RGB)."""
    img = img.convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    img = img.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


class Caltech101Split:
    """Train or test part of Caltech-101 (a fixed 80/20 split inside each class).

    Behaves like a torchvision dataset: ``len(ds)``, ``ds[i] -> (PIL image, label)``,
    ``ds.classes`` (the 101 class names) and ``ds.targets``.
    """

    def __init__(self, root: str = "./data", train: bool = False, download: bool = True,
                 test_fraction: float = 0.2, seed: int = 42, size: int = 224):
        self.size = size
        folder = prepare(root)
        self.classes = sorted(d for d in os.listdir(folder)
                              if d not in IGNORED and os.path.isdir(os.path.join(folder, d)))
        rng = np.random.default_rng(seed)
        self.paths, self.targets = [], []
        for label, cls in enumerate(self.classes):
            files = sorted(f for f in os.listdir(os.path.join(folder, cls))
                           if f.lower().endswith(IMAGE_EXT))
            order = rng.permutation(len(files))
            n_test = max(1, int(round(test_fraction * len(files))))
            chosen = order[n_test:] if train else order[:n_test]
            for j in sorted(chosen):
                self.paths.append(os.path.join(folder, cls, files[j]))
                self.targets.append(label)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as im:
            return square_resize(im, self.size), self.targets[i]
