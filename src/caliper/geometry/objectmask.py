"""Derived object masks, never annotations. See plan §5.3."""

import cv2
import numpy as np

from caliper.config import Config
from caliper.constants import CONNECTIVITY
from caliper.data.images import read_png, write_png
from caliper.data.mvtec_ad import Sample


def object_mask(image: np.ndarray, dataset: str, category: str, backend: str) -> np.ndarray | None:
    if backend == "none":
        return None
    if backend != "classical":
        raise ValueError(f"Unsupported object-mask backend: {backend}")
    if image.ndim == 2:
        image = image[..., None]
    if image.ndim != 3 or not image.size:
        raise ValueError("Invalid image shape")
    borders = np.concatenate([image[0], image[-1], image[1:-1, 0], image[1:-1, -1]])
    background = np.median(borders, axis=0).astype(np.float32)
    distance = np.linalg.norm(image.astype(np.float32) - background, axis=2)
    scaled = cv2.normalize(distance, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    _, foreground = cv2.threshold(scaled, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=CONNECTIVITY)
    if n <= 1 or stats[1:, cv2.CC_STAT_AREA].max() < 2:
        raise ValueError(f"No measurable foreground in {dataset}/{category} with {backend}")
    largest = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    # Mark reachable exterior through a padded border, even if a corner belongs to the object.
    padded = np.pad((labels == largest).astype(np.uint8), 1)
    cv2.floodFill(padded, None, (0, 0), 2, flags=4)
    return padded[1:-1, 1:-1] != 2


def cached_object_mask(image: np.ndarray, sample: Sample, config: Config) -> np.ndarray | None:
    backend = config.backend(sample.category)
    if backend == "none":
        return None
    if backend != "classical":
        raise ValueError(f"Unsupported object-mask backend: {backend}")
    path = config.root / "_derived" / "objectmask" / backend / sample.image_id
    if path.exists():
        mask = read_png(path) > 0
        if mask.shape != image.shape[:2] or mask.sum() < 2:
            raise ValueError(f"Invalid cached object mask: {path}")
        return mask
    mask = object_mask(image, config.dataset, sample.category, backend)
    if mask is not None:
        write_png(path, mask.astype(np.uint8) * 255, exclusive=True)
    return mask
