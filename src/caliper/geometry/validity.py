"""Non-mutating, backend-specific checks for native object masks (plan §5.3)."""

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from caliper.config import Config
from caliper.constants import AREA_DEV_LIMIT, CONNECTIVITY, OUTSIDE_LIMIT, WHOLE_OBJECT_AREA
from caliper.data.images import read_png
from caliper.data.mvtec_ad import Sample
from caliper.geometry.dino import DinoMask
from caliper.geometry.hard import max_feret
from caliper.geometry.objectmask import cached_object_mask


@dataclass(frozen=True)
class MaskChecks:
    defect_outside_frac: float | None
    obj_area_dev: float | None
    object_connected: bool | None
    objectmask_valid: bool | None


def check_mask(
    defect: np.ndarray | None, obj: np.ndarray | None, median_area: float | None
) -> MaskChecks:
    if obj is None:
        return MaskChecks(None, None, None, None)
    if median_area is None or not np.isfinite(median_area) or median_area <= 0:
        raise ValueError("Missing or invalid training area median")
    obj = obj.astype(bool, copy=False)
    if defect is not None and defect.shape != obj.shape:
        raise ValueError("Mask shapes differ")
    outside = None
    if defect is not None and (pixels := np.count_nonzero(defect)):
        outside = np.count_nonzero((defect != 0) & ~obj) / pixels
    area = np.count_nonzero(obj)
    return _checks(outside, area, median_area, _connected(obj))


def _connected(obj: np.ndarray) -> bool:
    n, _ = cv2.connectedComponents(obj.astype(np.uint8), connectivity=CONNECTIVITY)
    return n == 2  # the first label is background


def _checks(outside: float | None, area: int, median_area: float, connected: bool) -> MaskChecks:
    deviation = (area - median_area) / median_area
    valid = (
        connected
        and abs(deviation) <= AREA_DEV_LIMIT
        and (outside is None or outside <= OUTSIDE_LIMIT)
    )
    return MaskChecks(outside, deviation, connected, bool(valid))


def eligibility(
    geometry_valid: bool | None,
    area_ratio: float,
    tiny_only: bool,
    objectmask_valid: bool | None,
    *,
    is_good: bool,
) -> dict:
    """Expose exclusions without emitting questions or interpreting unset as a human vote."""
    whole = area_ratio >= WHOLE_OBJECT_AREA
    blocked = geometry_valid is False or whole
    count_ok = not (blocked or tiny_only)
    ratio_ok = not blocked and objectmask_valid is not False
    return {
        "geometry_valid": geometry_valid,
        "whole_object": whole,
        "presence_only": blocked or (tiny_only and not ratio_ok),
        "count_eligible": count_ok and not is_good,
        "area_eligible": ratio_ok and not is_good,
        "length_eligible": ratio_ok and not (tiny_only or is_good),
        "edge_eligible": ratio_ok and objectmask_valid is True and not (tiny_only or is_good),
    }


def training_references(config: Config, category: str, dino: DinoMask) -> tuple[float, list[dict]]:
    """Estimate the reference using all train/good masks of this backend, including outliers."""
    folder = config.root / config.dataset / category / "train/good"
    records = []
    for path in sorted(folder.glob("*.png")):
        sample = Sample(path.relative_to(config.root).as_posix(), category, "good", None)
        image = read_png(path, color=True)
        mask = cached_object_mask(image, sample, config, dino=dino)
        if mask is None:
            raise ValueError(f"Expected object mask for {sample.image_id}")
        area = int(np.count_nonzero(mask))
        # Store only scalar statistics, so train sets do not remain resident.
        records.append(
            {
                "image_id": sample.image_id,
                "category": category,
                "objectmask_backend": config.backend(category),
                "ref_length": max_feret(mask),
                "ref_area": area,
                "object_connected": _connected(mask),
            }
        )
    if not records:
        raise ValueError(f"No training images in {folder}")
    median = float(np.median([r["ref_area"] for r in records]))
    if median <= 0:
        raise ValueError(f"Degenerate training median for {category}")
    for row in records:
        row.update(asdict(_checks(None, row["ref_area"], median, row["object_connected"])))
    return median, records
