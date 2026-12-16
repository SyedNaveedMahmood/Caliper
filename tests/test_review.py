import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from caliper.cli import main
from caliper.data.images import read_png
from caliper.geometry.dino import DinoMask
from caliper.review import review_samples


def test_type_sheet_does_not_use_object_backend_or_manifest(dataset, monkeypatch):
    monkeypatch.setattr(DinoMask, "__call__", lambda *args: pytest.fail("unexpected model"))
    assert main(["defect-type-sheet", "--data", "mvtec_ad"]) == 0
    path = dataset.root / "_derived/sheets/dev/mvtec_ad_defect_types.png"
    ids = json.loads(path.with_suffix(".json").read_text())
    assert ids == [[s.image_id for s in group] for group in review_samples(dataset)]
    assert len(ids) == 3 and all(len(set(g)) == 3 for g in ids)
    assert read_png(path, color=True).size
    assert not (dataset.root / "_derived/objectmask").exists()
    assert not (Path(dataset.subset.manifest)).exists()


def test_compare_offline(dataset, monkeypatch):
    calls = []

    def predict(self, image):
        calls.append(self.seed)
        mask = np.zeros(image.shape[:2], bool)
        mask[8:88, 10:102] = True
        mask[0, 0] = True
        return mask

    monkeypatch.setattr(DinoMask, "__call__", predict)
    assert main(["compare-objectmasks", "--data", "mvtec_ad"]) == 0
    folder = dataset.root / "_derived/sheets/dev"
    summary = json.loads((folder / "mvtec_ad_comparison.json").read_text())
    assert len(calls) == 32  # two categories, each with 15 test and one training sample
    assert not (dataset.root / "_derived/gt/mvtec_ad.parquet").exists()
    for category in ("metal_nut", "hazelnut"):
        assert summary[category]["classical"]["combined"]["invalid"] == 0
        dino = summary[category]["dinov2_pca"]
        assert dino["test"]["invalid"] == 15
        assert dino["train"]["invalid"] == 1
        assert dino["ref_area"]["population_cv"] == 0
        assert dino["outside_min_q1_median_q3_max"] == [0] * 5
        assert (folder / f"mvtec_ad_{category}_comparison.png").is_file()
        rows = pq.read_table(folder / f"mvtec_ad_{category}_dinov2_pca_test.parquet").to_pylist()
        assert all(r["object_connected"] is False and r["ref_area"] == 7361 for r in rows)
        assert all(not r["edge_eligible"] for r in rows)
