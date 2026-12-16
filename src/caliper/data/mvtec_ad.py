"""Strict validation of the proposed §4.3 tree and a write-once dev manifest."""

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from caliper.config import Config, Subset


@dataclass(frozen=True)
class Sample:
    image_id: str
    category: str
    defect_type: str
    mask: Path | None

    @property
    def is_good(self) -> bool:
        return self.mask is None


def _directories(path: Path) -> list[Path]:
    if not path.is_dir():
        raise FileNotFoundError(f"Missing directory: {path}")
    entries = sorted(p for p in path.iterdir() if p.is_dir())
    if not entries:
        raise ValueError(f"No category or defect directories under {path}")
    return entries


def _images(path: Path) -> list[Path]:
    if not path.is_dir():
        raise FileNotFoundError(f"Missing directory: {path}")
    images = sorted(p for p in path.iterdir() if p.is_file() and p.suffix == ".png")
    if not images:
        raise ValueError(f"No images at {path / '*.png'}")
    return images


def select_subset(records: list[Sample], spec: Subset, seed: int) -> list[Sample]:
    manifest = Path(spec.manifest)
    lookup = {r.image_id: r for r in records}
    quotas = {
        (cat, good): spec.good if good else spec.defects
        for cat in spec.categories
        for good in (False, True)
    }
    if manifest.exists():
        ids = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise ValueError(f"Invalid subset in {manifest}")
        for key in ids:
            if key not in lookup:
                raise FileNotFoundError(f"Missing fixed subset image {key} in {manifest}")
        if (
            len(ids) != len(set(ids))
            or Counter((lookup[k].category, lookup[k].is_good) for k in ids) != quotas
        ):
            raise ValueError(f"Invalid fixed subset membership in {manifest}")
    else:
        rng = random.Random(seed)
        ids = []
        for (category, good), n in quotas.items():
            pool = sorted(
                r.image_id for r in records if r.category == category and r.is_good == good
            )
            if len(pool) < n:
                kind = "good" if good else "anomalous"
                raise ValueError(f"{category}: need {n} {kind} test images, found {len(pool)}")
            ids.extend(rng.sample(pool, n))
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(ids, indent=2) + "\n")
    return [lookup[key] for key in ids]


@dataclass(frozen=True)
class MVTecAD:
    samples: tuple[Sample, ...]
    train_good_count: int

    @classmethod
    def load(cls, config: Config) -> "MVTecAD":
        root = config.root / "mvtec_ad"
        if not root.is_dir():
            raise FileNotFoundError(f"Missing MVTec AD directory: {root}")
        spec = config.subset
        categories = [root / c for c in spec.categories] if spec else _directories(root)
        records = []
        train_count = 0
        for category in categories:
            train_count += len(_images(category / "train" / "good"))
            test = category / "test"
            _images(test / "good")
            ground_truth = category / "ground_truth"
            _directories(ground_truth)
            expected = set()
            for folder in _directories(test):
                for path in _images(folder):
                    mask = None
                    if folder.name != "good":
                        mask = ground_truth / folder.name / f"{path.stem}_mask.png"
                        if not mask.is_file():
                            raise FileNotFoundError(f"Missing mask: {mask}")
                        expected.add(mask)
                    records.append(
                        Sample(
                            path.relative_to(config.root).as_posix(),
                            category.name,
                            folder.name,
                            mask,
                        )
                    )
            if not expected:
                raise ValueError(f"No anomalous images under {test}")
            extra = set(ground_truth.rglob("*.png")) - expected
            if extra:
                raise ValueError(f"Unmatched ground truth: {min(extra)}")
        if spec:
            records = select_subset(records, spec, config.seed)
        return cls(tuple(records), train_count)
