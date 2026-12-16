"""Build temporary contract fixtures. Never select into the checkout's manifest."""

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from caliper.config import load_config


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    for name in ("machine/dev.yaml", "data/mvtec_ad.yaml"):
        path = Path("configs") / name
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, tmp_path / path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CALIPER_DATA", str(tmp_path / "fixtures"))
    return load_config("dev", "mvtec_ad")


@pytest.fixture
def dataset(workspace):
    image = np.zeros((96, 112, 3), np.uint8)
    image[8:88, 10:102] = (210, 170, 80)
    for name in workspace.subset.categories:
        root = workspace.root / "mvtec_ad" / name
        for folder, n in (
            ("train/good", 1),
            ("test/good", 5),
            ("test/mark", 10),
            ("ground_truth/mark", 10),
        ):
            (root / folder).mkdir(parents=True)
            for i in range(n):
                mask = np.zeros(image.shape[:2], np.uint8)
                mask[35 : 36 if i == 0 else 48, 40:50] = 255
                annotation = folder.startswith("ground_truth")
                path = root / folder / (f"{i:03}_mask.png" if annotation else f"{i:03}.png")
                pixels = mask if annotation else image
                path.write_bytes(cv2.imencode(".png", pixels)[1].tobytes())
    return workspace
