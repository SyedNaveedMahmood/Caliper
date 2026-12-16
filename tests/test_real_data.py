"""Opt-in only. Requires the real MVTec AD dev tree and fixed manifest."""

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from caliper.cli import main
from caliper.config import load_config
from caliper.ground_truth import schema


@pytest.mark.data
def test_real_dev_subset(tmp_path, monkeypatch):
    config = load_config("dev", "mvtec_ad")
    manifest = Path(config.subset.manifest)
    before = manifest.read_bytes()
    args = ["--data", "mvtec_ad", "--machine", "dev"]
    output = tmp_path / "mvtec_ad.parquet"
    monkeypatch.setattr("caliper.ground_truth.table_path", lambda cfg: output)
    assert main(["check-data", *args]) == 0
    assert main(["build-gt", *args]) == 0
    assert manifest.read_bytes() == before
    table = pq.read_table(output)
    assert table.schema.equals(schema(), check_metadata=True)
    rows = table.to_pylist()
    assert len(rows) == 45
    assert [r["image_id"] for r in rows] == json.loads(before)
    for r in rows:
        if not r["is_good"]:
            assert r["count"] >= 1 or r["tiny_only"]
        if r["category"] == "carpet":
            assert r["objectmask_backend"] == "none" and r["normalizer"] == "image_width"
            assert r["edge_distance_ratio"] is None and r["objectmask_valid"] is None
        else:
            assert r["normalizer"] == "object_feret" and r["objectmask_valid"] is not None
        if r["category"] == "metal_nut" and r["defect_type"] == "flip":
            assert r["geometry_valid"] is False and r["presence_only"]
        if r["whole_object"] or r["geometry_valid"] is False:
            assert not any(v for k, v in r.items() if k.endswith("_eligible"))
        if r["objectmask_valid"] is False:
            assert not (r["length_eligible"] or r["edge_eligible"] or r["area_eligible"])
