"""Native-resolution, one-row-per-image ground truth (plan §5.4)."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from caliper.config import Config
from caliper.constants import OBJECT_RADIUS_FRACTION, SIZE_BOUNDS
from caliper.data.images import defect_mask, read_png
from caliper.data.mvtec_ad import Sample
from caliper.geometry.hard import Measurement, dilate, erode, max_feret, measure
from caliper.geometry.objectmask import cached_object_mask

QUANTITIES = ("length_ratio", "area_ratio", "count", "edge_distance_ratio", "skeleton_length_ratio")
DIRECTIONS = (("eroded", erode), ("dilated", dilate))


def table_path(config: Config) -> Path:
    return config.root / "_derived" / "gt" / f"{config.dataset}.parquet"


def schema() -> pa.Schema:
    fields = [
        pa.field(name, pa.string(), nullable=False)
        for name in (
            "image_id",
            "dataset",
            "category",
            "defect_type",
            "normalizer",
            "objectmask_backend",
        )
    ]
    fields.extend(
        [
            pa.field("is_good", pa.bool_(), nullable=False),
            pa.field("tiny_only", pa.bool_(), nullable=False),
            pa.field("height", pa.int32(), nullable=False),
            pa.field("width", pa.int32(), nullable=False),
            pa.field("largest_component_area_px", pa.int64(), nullable=False),
            pa.field("size_band", pa.string()),
        ]
    )
    for q in QUANTITIES:
        for suffix in ("", "_eroded", "_dilated"):
            fields.append(
                pa.field(
                    q + suffix,
                    pa.int32() if q == "count" else pa.float64(),
                    nullable=q not in {"count", "area_ratio"},
                    metadata={"status": "provisional"} if q == "skeleton_length_ratio" else None,
                )
            )
    for direction, _ in DIRECTIONS:
        for q in ("length_ratio", "area_ratio"):
            fields.append(
                pa.field(
                    f"{q}_object_{direction}_delta",
                    pa.float64(),
                    metadata={"definition": "perturbed minus original"},
                )
            )
    return pa.schema(fields)


def size_band(m: Measurement) -> str | None:
    if not m.largest_component_area_px:
        return None
    value = m.largest_component_feret_px / m.ref_length
    if value < SIZE_BOUNDS[0]:
        return "small"
    return "medium" if value < SIZE_BOUNDS[1] else "large"


def _sensitivity(m: Measurement, obj: np.ndarray | None) -> dict[str, float | None]:
    # Defect numerators stay fixed. Only the object denominators change.
    result = {}
    for direction, morph in DIRECTIONS:
        length = area = None
        if obj is not None:
            changed = morph(obj, OBJECT_RADIUS_FRACTION * m.ref_length)
            pixels = np.count_nonzero(changed)
            if pixels:
                area = m.area_ratio * m.ref_area / pixels - m.area_ratio
                if m.length_ratio is not None and (diameter := max_feret(changed)):
                    length = m.length_ratio * m.ref_length / diameter - m.length_ratio
        result[f"length_ratio_object_{direction}_delta"] = length
        result[f"area_ratio_object_{direction}_delta"] = area
    return result


def make_row(config: Config, sample: Sample) -> dict:
    image = read_png(config.root / sample.image_id, color=True)
    height, width = image.shape[:2]
    defect = defect_mask(sample, (height, width))
    obj = cached_object_mask(image, sample, config)
    m = measure(defect, obj)
    row = {
        "image_id": sample.image_id,
        "dataset": config.dataset,
        "category": sample.category,
        "defect_type": sample.defect_type,
        "is_good": sample.is_good,
        "tiny_only": not sample.is_good and m.count == 0 and 0 < m.largest_component_area_px,
        "height": height,
        "width": width,
        "normalizer": "image_width" if obj is None else "object_feret",
        "objectmask_backend": config.backend(sample.category),
        "largest_component_area_px": m.largest_component_area_px,
        "size_band": size_band(m),
        **{q: getattr(m, q) for q in QUANTITIES},
        **_sensitivity(m, obj),
    }
    if not sample.is_good and m.count < 1 and not row["tiny_only"]:
        raise ValueError(f"No counted or tiny defect in {sample.image_id}")
    for direction, morph in DIRECTIONS:
        variant = measure(morph(defect), obj)
        row.update({f"{q}_{direction}": getattr(variant, q) for q in QUANTITIES})
    return row


def _summary(rows: list[dict]) -> None:
    print(f"Images: {len(rows)}, tiny_only: {sum(r['tiny_only'] for r in rows)}")
    for category in sorted({r["category"] for r in rows}):
        group = [r for r in rows if r["category"] == category]
        print(f"{category} (n={len(group)}, tiny_only={sum(r['tiny_only'] for r in group)})")
        for q in QUANTITIES:
            values = [r[q] for r in group if r[q] is not None]
            stats = "undefined"
            if values:
                stats = "min/median/max=" + "/".join(
                    f"{x:.6g}" for x in np.percentile(values, [0, 50, 100])
                )
            print(f"  {q}: n={len(values)}, {stats}")


def build_gt(config: Config, samples: tuple[Sample, ...]) -> Path:
    rows = [make_row(config, sample) for sample in samples]
    table = pa.Table.from_pylist(rows, schema=schema())
    path = table_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        pq.write_table(table, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    _summary(rows)
    return path
