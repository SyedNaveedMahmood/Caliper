import json
from dataclasses import replace
from pathlib import Path

import pytest

from caliper.cli import main
from caliper.data.mvtec_ad import MVTecAD, select_subset


def test_env_command(workspace, monkeypatch):
    monkeypatch.setattr("caliper.runlog._query", lambda *args: None)
    monkeypatch.setattr("caliper.runlog._version", lambda name: None)
    assert main(["env-report", "--machine", "dev"]) == 0
    (path,) = Path("runs").glob("*/env.json")
    assert json.loads(path.read_text())["profile"] == "dev"


def test_check_command(dataset, capsys):
    assert main(["check-data", "--data", "mvtec_ad"]) == 0
    output = capsys.readouterr().out
    assert "selected test: 45, good: 15, anomalous masks: 30" in output
    assert "train/good files: 3" in output


def test_absent(workspace, capsys):
    with pytest.raises(SystemExit, match="2"):
        main(["check-data", "--data", "mvtec_ad"])
    assert str(workspace.root / "mvtec_ad") in capsys.readouterr().err
    assert not Path(workspace.subset.manifest).exists()


def test_write_once(dataset):
    records = list(MVTecAD.load(dataset).samples)
    assert len(records) == 45 and all("\\" not in r.image_id for r in records)
    spec = dataset.subset
    path = Path(spec.manifest)
    original = path.read_bytes()
    assert select_subset(records[::-1], spec, 97) == records
    assert select_subset(records, replace(spec, manifest="other.json"), dataset.seed) == records
    with pytest.raises(FileNotFoundError, match="Missing fixed"):
        select_subset(records[1:], spec, 0)
    assert original == path.read_bytes()
    path.write_text("[]")
    with pytest.raises(ValueError, match="membership"):
        MVTecAD.load(dataset)
    assert path.read_text() == "[]"


@pytest.mark.parametrize(
    "name", ["ground_truth/mark/000_mask.png", "test/good/000.png", "train/good/000.png"]
)
def test_missing_file(dataset, name):
    path = dataset.root / "mvtec_ad/metal_nut" / name
    path.unlink()
    with pytest.raises((FileNotFoundError, ValueError), match="metal_nut"):
        MVTecAD.load(dataset)
    assert not Path(dataset.subset.manifest).exists()


def test_orphan(dataset):
    (dataset.root / "mvtec_ad/carpet/ground_truth/mark/orphan.png").touch()
    with pytest.raises(ValueError, match="orphan.png"):
        MVTecAD.load(dataset)
