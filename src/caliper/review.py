"""Phase 1 visual diagnostics. Outputs stay in the ignored derived data tree."""

import json
import random
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from caliper.config import Config
from caliper.constants import TYPE_REVIEW_IMAGES
from caliper.data.images import defect_mask, read_png, write_png
from caliper.data.mvtec_ad import Sample
from caliper.geometry.dino import DinoMask
from caliper.geometry.objectmask import cached_object_mask
from caliper.geometry.validity import training_references
from caliper.ground_truth import make_row, schema
from caliper.sheets import DEFECT, MUTED, OBJECT, TEXT, _label, _outline

BACKENDS = ("classical", "dinov2_pca")
BG = (30, 22, 16)
PANEL = (49, 38, 30)


def _folder(config: Config) -> Path:
    return config.root / "_derived/sheets" / config.profile


def review_samples(config: Config) -> list[list[Sample]]:
    """Enumerate type directories without running full-dataset measurements."""
    root = config.root / config.dataset
    groups = []
    for folder in sorted(root.glob("*/test/*")):
        if not folder.is_dir() or folder.name == "good":
            continue
        category = folder.parent.parent.name
        paths = sorted(folder.glob("*.png"))
        if len(paths) < TYPE_REVIEW_IMAGES:
            raise ValueError(f"Too few images for review: {folder}")
        rng = random.Random(f"{config.seed}/{category}/{folder.name}")
        group = []
        for path in rng.sample(paths, TYPE_REVIEW_IMAGES):
            mask = folder.parent.parent / "ground_truth" / folder.name / f"{path.stem}_mask.png"
            if not mask.is_file():
                raise FileNotFoundError(mask)
            group.append(
                Sample(path.relative_to(config.root).as_posix(), category, folder.name, mask)
            )
        groups.append(group)
    if not groups:
        raise ValueError(f"No defect types under {root}")
    return groups


def _preview(
    image: np.ndarray, defect: np.ndarray, side: int, obj: np.ndarray | None = None
) -> np.ndarray:
    # Original MVTec AD images are square. Map contours from native coordinates.
    view = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
    if obj is not None:
        _outline(view, obj, OBJECT)
    _outline(view, defect, DEFECT)
    return view


def defect_type_sheet(config: Config) -> Path:
    groups = review_samples(config)
    columns = 4
    side = 244
    width, height = 3 * (side + 6) + 18, side + 80
    sheet = np.full(
        (104 + height * ((len(groups) + columns - 1) // columns), columns * width + 12, 3),
        BG,
        np.uint8,
    )
    _label(
        sheet,
        f"MVTec AD    /    {len(groups)} defect types    /    {len(groups) * TYPE_REVIEW_IMAGES} annotations",
        (22, 40),
        TEXT,
        1.05,
    )
    _label(
        sheet,
        f"Orange   defect boundary      |      3 examples per type      |      Seed {config.seed}      |      File stems below images",
        (22, 78),
        DEFECT,
        0.7,
    )
    for i, group in enumerate(groups):
        x, y = 12 + width * (i % columns), 104 + height * (i // columns)
        block = sheet[y : y + height - 12, x : x + width - 12]
        block[:] = PANEL
        sample = group[0]
        _label(
            block,
            f"{i + 1:02}    {sample.category}   /   {sample.defect_type}",
            (10, 28),
            TEXT,
            0.72,
        )
        for j, sample in enumerate(group):
            left = 6 + j * (side + 6)
            image = read_png(config.root / sample.image_id, color=True)
            mask = defect_mask(sample, image.shape[:2])
            block[38 : 38 + side, left : left + side] = _preview(image, mask, side)
            _label(block, Path(sample.image_id).stem, (left + 6, side + 60), MUTED, 0.55)
    path = _folder(config) / f"{config.dataset}_defect_types.png"
    write_png(path, sheet)
    path.with_suffix(".json").write_text(
        json.dumps([[s.image_id for s in g] for g in groups], indent=2) + "\n", encoding="utf-8"
    )
    return path


def _failures(records: list[dict]) -> dict:
    failures = sum(r["objectmask_valid"] is False for r in records)
    return {"invalid": failures, "images": len(records), "share": failures / len(records)}


def statistics(train: list[dict], test: list[dict]) -> dict:
    """Dev diagnostics only, before any eligibility filtering."""
    defects = [r for r in test if not r["is_good"]]
    fractions = [r["defect_outside_frac"] for r in defects if r["defect_outside_frac"] is not None]
    result = {
        "train": _failures(train),
        "test": _failures(test),
        "combined": _failures(train + test),
        "defects": _failures(defects),
        "zero_edge": sum(r["edge_distance_ratio"] == 0 for r in defects),
        "undefined_edge": sum(r["edge_distance_ratio"] is None for r in defects),
        "whole_object": sum(r["whole_object"] for r in defects),
        "outside_min_q1_median_q3_max": np.percentile(fractions, [0, 25, 50, 75, 100]).tolist()
        if fractions
        else None,
    }
    for name in ("ref_length", "ref_area"):
        values = np.asarray([r[name] for r in train], dtype=float)
        result[name] = {
            "median": float(np.median(values)),
            "population_cv": float(values.std() / values.mean()),
        }
    return result


def _paired_sheet(
    config: Config, category: str, samples: list[Sample], records: dict, dino: DinoMask
) -> Path:
    """One pair per test image and a seeded row of train/good examples."""
    columns = 3
    side = 300
    width, height = 640, 405
    sheet = np.full(
        (100 + height * ((len(samples) + columns - 1) // columns), columns * width + 12, 3),
        BG,
        np.uint8,
    )
    _label(
        sheet,
        f"{category}   /   {config.profile}   /   Classical  vs  DINOv2 PCA",
        (20, 37),
        TEXT,
        0.95,
    )
    _label(
        sheet,
        "Cyan   object boundary      Orange   defect boundary      |      Out   defect outside object      Area   deviation from training median      |      Checks only",
        (20, 76),
        MUTED,
        0.62,
    )
    for i, sample in enumerate(samples):
        x, y = 12 + width * (i % columns), 100 + height * (i // columns)
        block = sheet[y : y + height - 12, x : x + width - 12]
        block[:] = PANEL
        image = read_png(config.root / sample.image_id, color=True)
        defect = defect_mask(sample, image.shape[:2])
        _label(block, sample.image_id.split(f"/{category}/", 1)[1], (12, 25), TEXT, 0.62)
        for j, backend in enumerate(BACKENDS):
            left = 10 + j * (side + 8)
            cfg = replace(config, category_backends={category: backend})
            obj = cached_object_mask(image, sample, cfg, dino=dino)
            block[36 : 36 + side, left : left + side] = _preview(image, defect, side, obj)
            row = records[backend][sample.image_id]
            valid = row["objectmask_valid"]
            verdict = "valid" if valid else "invalid"
            if not row["object_connected"]:
                verdict += " / disconnected"
            _label(block, f"{backend}   {verdict}", (left, 359), OBJECT if valid else DEFECT, 0.47)
            outside = row["defect_outside_frac"]
            label = "-" if outside is None else f"{outside:.2%}"
            _label(
                block, f"Out  {label}    Area  {row['obj_area_dev']:+.2%}", (left, 381), TEXT, 0.47
            )
    path = _folder(config) / f"{config.dataset}_{category}_comparison.png"
    write_png(path, sheet)
    return path


def compare(config: Config, samples: tuple[Sample, ...]) -> Path:
    """Run both fixed backends, without replacing the default ground-truth table."""
    output = _folder(config)
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    dino = DinoMask(config.seed)
    for category in ("metal_nut", "hazelnut"):
        selected = [s for s in samples if s.category == category]
        if not selected:
            raise ValueError(f"Category missing from selection: {category}")
        summary[category] = {}
        by_backend = {}
        for backend in BACKENDS:
            cfg = replace(config, category_backends={category: backend})
            median, train = training_references(cfg, category, dino)
            rows = [make_row(cfg, s, median_area=median, dino=dino) for s in selected]
            prefix = f"{config.dataset}_{category}_{backend}"
            pq.write_table(
                pa.Table.from_pylist(rows, schema=schema()), output / f"{prefix}_test.parquet"
            )
            # Train/good has no defects. Keep the all-null outside column typed.
            reference_schema = pa.schema([schema().field(key) for key in train[0]])
            pq.write_table(
                pa.Table.from_pylist(train, schema=reference_schema),
                output / f"{prefix}_train.parquet",
            )
            by_backend[backend] = {r["image_id"]: r for r in train + rows}
            summary[category][backend] = statistics(train, rows)
        train_ids = sorted(key for key in by_backend[BACKENDS[0]] if "/train/good/" in key)
        extras = random.Random(config.seed).sample(train_ids, min(3, len(train_ids)))
        preview = selected + [Sample(key, category, "good", None) for key in extras]
        print(_paired_sheet(config, category, preview, by_backend, dino))
    path = output / f"{config.dataset}_comparison.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path
