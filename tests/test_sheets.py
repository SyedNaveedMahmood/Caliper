import numpy as np
import pyarrow.parquet as pq
import pytest

from caliper.cli import main
from caliper.data.images import read_png
from caliper.data.mvtec_ad import MVTecAD
from caliper.ground_truth import table_path
from caliper.sheets import DEFECT, GAP, HEIGHT, OBJECT, WIDTH, gt_sheet

DATA = ["--data", "mvtec_ad"]


def test_objectmask_preview(dataset, capsys):
    args = ["objectmask-sheet", *DATA, "--category", "metal_nut"]
    assert main(args) == 0
    assert "Preview only: 15 of 20" in capsys.readouterr().out
    path = dataset.root / "_derived/sheets/dev/mvtec_ad_metal_nut_objectmask.png"
    sheet = read_png(path, color=True)
    assert sheet.shape == (70 + 3 * (HEIGHT + GAP), GAP + 5 * (WIDTH + GAP), 3)
    assert np.any(np.all(sheet[80:340] == OBJECT, axis=-1))
    original = path.read_bytes()
    assert main(args) == 0
    assert path.read_bytes() == original


def test_gt_overlays_and_consistency(dataset):
    samples = MVTecAD.load(dataset).samples
    with pytest.raises(FileNotFoundError, match="build-gt"):
        gt_sheet(dataset, samples)
    assert main(["build-gt", *DATA]) == 0
    assert main(["gt-sheet", *DATA]) == 0
    path = dataset.root / "_derived/sheets/dev/mvtec_ad_gt.png"
    sheet = read_png(path, color=True)
    assert sheet.shape == (70 + 2 * (HEIGHT + GAP), GAP + 5 * (WIDTH + GAP), 3)
    for color in (OBJECT, DEFECT):
        assert np.any(np.all(sheet[80:340] == color, axis=-1))
    table = pq.read_table(table_path(dataset))
    pq.write_table(table.slice(1), table_path(dataset))
    with pytest.raises(ValueError, match="build-gt"):
        gt_sheet(dataset, samples)


def test_unknown_category(dataset, capsys):
    with pytest.raises(SystemExit, match="2"):
        main(["objectmask-sheet", *DATA, "--category", "unknown"])
    assert "Category unavailable" in capsys.readouterr().err
