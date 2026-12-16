"""Seeded review sheets. All resizing is for display only."""

import random
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from caliper.config import Config
from caliper.constants import GT_REVIEW_IMAGES, OBJECT_REVIEW_IMAGES
from caliper.data.images import defect_mask, read_png, write_png
from caliper.data.mvtec_ad import Sample
from caliper.geometry.objectmask import cached_object_mask
from caliper.ground_truth import table_path

WIDTH = 384
HEIGHT = 364
VIEW = 268
GAP = 10
OBJECT = (207, 220, 57)
DEFECT = (44, 153, 255)
TEXT = (247, 244, 238)
MUTED = (196, 183, 162)


def _label(
    canvas: np.ndarray, text: str, xy: tuple[int, int], color: tuple, scale: float = 0.47
) -> None:
    width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
    scale *= min(1.0, (canvas.shape[1] - xy[0] - 10) / max(width, 1))
    cv2.putText(canvas, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _outline(view: np.ndarray, mask: np.ndarray, color: tuple) -> None:
    # Trace at native resolution so a tiny component cannot vanish during resizing.
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    factors = np.array(view.shape[:2][::-1]) / np.array(mask.shape[::-1])
    scaled = [np.rint(contour * factors).astype(np.int32) for contour in contours]
    cv2.drawContours(view, scaled, -1, color, 2, cv2.LINE_AA)


def _ratio(value: float | None) -> str:
    return "-" if value is None else f"{value:.3%}"


def _tile(config: Config, sample: Sample, row: dict | None) -> np.ndarray:
    image = read_png(config.root / sample.image_id, color=True)
    obj = cached_object_mask(image, sample, config)
    h, w = image.shape[:2]
    scale = min((WIDTH - 20) / w, VIEW / h)
    view = cv2.resize(
        image,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    if obj is not None:
        _outline(view, obj, OBJECT)
    if row is not None:
        _outline(view, defect_mask(sample, (h, w)), DEFECT)
    tile = np.full((HEIGHT, WIDTH, 3), (49, 38, 30), np.uint8)
    x, y = (WIDTH - view.shape[1]) // 2, 10 + (VIEW - view.shape[0]) // 2
    tile[y : y + view.shape[0], x : x + view.shape[1]] = view
    _label(
        tile,
        f"{sample.category} / {sample.defect_type} / {Path(sample.image_id).name}",
        (12, 301),
        TEXT,
        0.52,
    )
    if row is None:
        _label(tile, f"Backend   {config.backend(sample.category)}", (12, 325), OBJECT)
        _label(tile, f"Native image   {w} x {h} px", (12, 347), MUTED)
    else:
        tag = "   tiny only" if row["tiny_only"] else ""
        _label(
            tile,
            f"Length  {_ratio(row['length_ratio'])}     Area  {_ratio(row['area_ratio'])}",
            (12, 325),
            TEXT,
        )
        _label(
            tile,
            f"Count  {row['count']}     Edge  {_ratio(row['edge_distance_ratio'])}{tag}",
            (12, 347),
            DEFECT,
        )
    return tile


def _render(
    config: Config,
    selected: list[Sample],
    title: str,
    filename: str,
    rows: dict[str, dict] | None = None,
) -> Path:
    columns = min(5, len(selected))
    lines = (len(selected) + columns - 1) // columns
    sheet = np.full(
        (70 + (HEIGHT + GAP) * lines, GAP + (WIDTH + GAP) * columns, 3), (30, 22, 16), np.uint8
    )
    _label(
        sheet, f"{title}   /   {config.profile}   /   {len(selected)} images", (14, 27), TEXT, 0.69
    )
    _label(sheet, "Cyan   derived object", (14, 53), OBJECT)
    if rows is not None:
        _label(sheet, "Orange   defect      -   undefined", (215, 53), DEFECT)
    for i, sample in enumerate(selected):
        x, y = GAP + (i % columns) * (WIDTH + GAP), 70 + (i // columns) * (HEIGHT + GAP)
        sheet[y : y + HEIGHT, x : x + WIDTH] = _tile(
            config, sample, rows[sample.image_id] if rows else None
        )
    path = config.root / "_derived" / "sheets" / config.profile / filename
    write_png(path, sheet)
    return path


def objectmask_sheet(config: Config, samples: tuple[Sample, ...], category: str) -> Path:
    pool = [s for s in samples if s.category == category]
    if not pool:
        raise ValueError(f"Category unavailable in selected data: {category}")
    selected = random.Random(config.seed).sample(pool, min(OBJECT_REVIEW_IMAGES, len(pool)))
    if len(selected) < OBJECT_REVIEW_IMAGES:
        print(f"Preview only: {len(selected)} of {OBJECT_REVIEW_IMAGES} review images available")
    return _render(
        config,
        selected,
        f"Object masks   /   {category}",
        f"{config.dataset}_{category}_objectmask.png",
    )


def gt_sheet(config: Config, samples: tuple[Sample, ...]) -> Path:
    path = table_path(config)
    if not path.is_file():
        raise FileNotFoundError(f"Run build-gt first. Missing {path}")
    records = pq.read_table(path).to_pylist()
    rows = {r["image_id"]: r for r in records}
    if (
        len(rows) != len(records)
        or rows.keys() != {s.image_id for s in samples}
        or any(
            rows[s.image_id]["objectmask_backend"] != config.backend(s.category) for s in samples
        )
    ):
        raise ValueError("Ground truth differs from selected data or backends. Run build-gt again.")
    selected = random.Random(config.seed).sample(samples, min(GT_REVIEW_IMAGES, len(samples)))
    return _render(config, selected, "Ground truth", f"{config.dataset}_gt.png", rows)
