import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from caliper.cli import main
from caliper.data.images import write_png
from caliper.data.mvtec_ad import MVTecAD
from caliper.geometry.hard import measure
from caliper.ground_truth import QUANTITIES, make_row, schema, size_band, table_path


def test_build_gt(dataset, capsys):
    assert main(["build-gt", "--data", "mvtec_ad", "--machine", "dev"]) == 0
    report = capsys.readouterr().out
    assert "tiny_only: 3" in report
    assert all(report.count(f"  {q}: n=") == 3 for q in QUANTITIES)
    path = dataset.root / "_derived/gt/mvtec_ad.parquet"
    table = pq.read_table(path)
    assert table.schema.equals(schema(), check_metadata=True)
    assert table.schema.field("tiny_only").type == pa.bool_()
    for suffix in ("", "_eroded", "_dilated"):
        field = table.schema.field("skeleton_length_ratio" + suffix)
        assert field.metadata[b"status"] == b"provisional"
    rows = table.to_pylist()
    assert len(rows) == len({r["image_id"] for r in rows}) == 45
    for row in rows:
        assert (row["height"], row["width"]) == (96, 112)
        if row["is_good"]:
            assert not row["tiny_only"] and row["count"] == row["area_ratio"] == 0
            assert row["size_band"] is None
        elif row["tiny_only"]:
            assert row["count"] == 0 and row["area_ratio"] > 0
            assert row["length_ratio"] is row["edge_distance_ratio"] is None
            assert row["skeleton_length_ratio"] is None
            assert row["count_dilated"] == 1 and row["area_ratio_eroded"] == 0
        else:
            assert row["count"] >= 1
            assert row["area_ratio_eroded"] < row["area_ratio"] < row["area_ratio_dilated"]
        if row["category"] == "carpet":
            assert row["normalizer"] == "image_width"
            assert row["edge_distance_ratio"] is None
            assert all(v is None for k, v in row.items() if k.endswith("_delta"))


def test_sensitivity(dataset):
    sample = next(
        s
        for s in MVTecAD.load(dataset).samples
        if s.image_id.endswith("metal_nut/test/mark/001.png")
    )
    row = make_row(dataset, sample)
    # The 92 x 80 rectangle has a 2% radius between 2 and sqrt(8) pixels.
    assert row["area_ratio"] == pytest.approx(130 / (92 * 80))
    assert row["area_ratio_object_eroded_delta"] == pytest.approx(130 / (88 * 76) - 130 / (92 * 80))
    assert row["length_ratio_object_eroded_delta"] == pytest.approx(
        math.hypot(9, 12) * (1 / math.hypot(87, 75) - 1 / math.hypot(91, 79))
    )
    assert row["area_ratio_object_dilated_delta"] < 0
    assert row["length_ratio_object_dilated_delta"] < 0
    assert row["objectmask_backend"] == "classical"


@pytest.mark.parametrize(
    ("length", "band"), [(2, "small"), (3, "medium"), (9, "medium"), (10, "large")]
)
def test_size_boundaries(length, band):
    mask = np.zeros((40, 100), np.uint8)
    mask[0, : length + 1] = 1
    assert size_band(measure(mask, None)) == band


def test_size_uses_largest_area():
    mask = np.zeros((200, 200), np.uint8)
    mask[10:20, 10:20] = 1
    mask[40, :65] = 1
    m = measure(mask, None)
    assert m.length_ratio == 64 / 200
    assert size_band(m) == "medium"


@pytest.mark.parametrize("shape", [(96, 112), (20, 30)])
def test_bad_annotation(dataset, shape):
    sample = next(s for s in MVTecAD.load(dataset).samples if not s.is_good)
    write_png(sample.mask, np.zeros(shape, np.uint8))
    with pytest.raises(ValueError, match="Empty anomalous|shape"):
        make_row(dataset, sample)
    assert not table_path(dataset).exists()
