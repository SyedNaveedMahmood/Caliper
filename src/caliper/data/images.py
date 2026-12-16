"""Native-resolution image I/O, including Unicode paths on Windows."""

from pathlib import Path

import cv2
import numpy as np

from caliper.data.mvtec_ad import Sample


def read_png(path: Path, *, color: bool = False) -> np.ndarray:
    raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_UNCHANGED
    image = cv2.imdecode(raw, flag) if raw.size else None
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    if not color and image.ndim == 3:
        image = np.max(image[:, :, :3], axis=2)
    return image


def write_png(path: Path, image: np.ndarray, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Cannot encode image: {path}")
    with path.open("xb" if exclusive else "wb") as stream:
        stream.write(encoded.tobytes())


def defect_mask(sample: Sample, shape: tuple[int, int]) -> np.ndarray:
    if sample.mask is None:
        return np.zeros(shape, dtype=bool)
    mask = read_png(sample.mask) > 0
    if mask.shape != shape:
        raise ValueError(f"Defect mask shape {mask.shape} differs from {shape}: {sample.mask}")
    if not mask.any():
        raise ValueError(f"Empty anomalous mask: {sample.mask}")
    return mask
