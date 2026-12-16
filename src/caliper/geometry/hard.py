"""CPU geometry at native resolution. All coordinates are pixel centres."""

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.morphology import skeletonize

from caliper.constants import CONNECTIVITY, MIN_COMPONENT_PX, NOISE_RADIUS_PX


@dataclass(frozen=True)
class Measurement:
    length_ratio: float | None
    area_ratio: float
    count: int
    edge_distance_ratio: float | None
    skeleton_length_ratio: float | None
    ref_length: float
    ref_area: float
    largest_component_area_px: int
    largest_component_feret_px: float


def _binary(mask: np.ndarray) -> np.ndarray:
    if mask.ndim != 2 or not mask.size:
        raise ValueError("Expected non-empty 2D mask shape")
    return np.ascontiguousarray(mask > 0, dtype=np.uint8)


def max_feret(mask: np.ndarray) -> float:
    """Convex-hull diameter. Empty and singleton sets have extent zero."""
    # Contour vertices suffice for the hull, even for thin or disconnected sets.
    contours, _ = cv2.findContours(_binary(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    points = cv2.convexHull(np.concatenate(contours)).reshape(-1, 2).astype(np.float64)
    # Evaluate pairwise distances one row at a time to bound memory.
    return float(
        np.sqrt(max(np.sum((points[i:] - p) ** 2, axis=1).max() for i, p in enumerate(points)))
    )


def _labels(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=CONNECTIVITY)
    return labels, stats[1:]


def components(mask: np.ndarray, min_px: int) -> list[np.ndarray]:
    """Return one full-size boolean mask per qualifying component."""
    if min_px < 1:
        raise ValueError("min_px must be positive")
    labels, stats = _labels(_binary(mask))
    return [labels == i for i, row in enumerate(stats, 1) if row[cv2.CC_STAT_AREA] >= min_px]


def _morph(mask: np.ndarray, r: float, op: int) -> np.ndarray:
    if r < 0:
        raise ValueError("Disk radius cannot be negative")
    # Use the exact fractional radius for object sensitivity on a pixel lattice.
    extent = int(r)
    y, x = np.ogrid[-extent : extent + 1, -extent : extent + 1]
    kernel = (x * x + y * y <= r * r).astype(np.uint8)
    return cv2.morphologyEx(
        _binary(mask), op, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
    ).astype(bool)


def erode(mask: np.ndarray, r: float = NOISE_RADIUS_PX) -> np.ndarray:
    return _morph(mask, r, cv2.MORPH_ERODE)


def dilate(mask: np.ndarray, r: float = NOISE_RADIUS_PX) -> np.ndarray:
    return _morph(mask, r, cv2.MORPH_DILATE)


def _skeleton_length(mask: np.ndarray) -> float:
    skeleton = skeletonize(mask)
    straight = np.count_nonzero(skeleton[:-1] & skeleton[1:]) + np.count_nonzero(
        skeleton[:, :-1] & skeleton[:, 1:]
    )
    diagonal = np.count_nonzero(skeleton[:-1, :-1] & skeleton[1:, 1:]) + np.count_nonzero(
        skeleton[:-1, 1:] & skeleton[1:, :-1]
    )
    return float(straight + np.sqrt(2) * diagonal)


def measure(
    defect: np.ndarray, obj: np.ndarray | None, *, min_component_px: int = MIN_COMPONENT_PX
) -> Measurement:
    """Count and measure retained components. Area always includes all defect pixels."""
    defect = _binary(defect)
    if min_component_px < 1:
        raise ValueError("min_component_px must be positive")
    if obj is None:
        ref_length, ref_area = float(defect.shape[1]), float(defect.size)
    else:
        if obj.shape != defect.shape:
            raise ValueError("Defect and object masks differ in shape")
        obj = _binary(obj)
        ref_length, ref_area = max_feret(obj), float(np.count_nonzero(obj))
        if not ref_length:
            raise ValueError("Degenerate object mask has zero Feret diameter")

    labels, stats = _labels(defect)
    areas = stats[:, cv2.CC_STAT_AREA]
    largest = int(areas.argmax()) if len(areas) else None
    keep = areas >= min_component_px
    longest = edge = skeleton = None
    largest_feret = 0.0
    # Work in tight crops, avoiding a full image allocation per component.
    for i in np.flatnonzero(keep | (np.arange(len(areas)) == largest)):
        x, y, w, h, _ = stats[i]
        component = labels[y : y + h, x : x + w] == i + 1
        diameter = max_feret(component)
        if i == largest:
            largest_feret = diameter
            if keep[i]:
                skeleton = _skeleton_length(component) / ref_length
        if keep[i]:
            longest = max(longest or 0.0, diameter / ref_length)
    if obj is not None and keep.any():
        # Inner boundary pixel centres, including holes and the image border.
        boundary = obj.astype(bool) & ~erode(obj, 1)
        distances = cv2.distanceTransform(
            (~boundary).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        retained = np.r_[False, keep][labels]
        edge = float(distances[retained].min()) / ref_length
    return Measurement(
        longest,
        float(np.count_nonzero(defect)) / ref_area,
        int(keep.sum()),
        edge,
        skeleton,
        ref_length,
        ref_area,
        int(areas.max(initial=0)),
        largest_feret,
    )
