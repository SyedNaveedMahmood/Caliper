import numpy as np
import pytest

from caliper.data.images import read_png, write_png
from caliper.data.mvtec_ad import MVTecAD
from caliper.geometry.objectmask import cached_object_mask, object_mask


@pytest.mark.parametrize("background", [0, 255])
def test_classical(background):
    image = np.full((100, 120, 3), background, np.uint8)
    image[10:65, 20:105] = [20, 130, 190]
    image[30:50, 50:65] = background
    image[70:75, 25:30] = [20, 130, 190]
    expected = np.zeros(image.shape[:2], bool)
    expected[10:65, 20:105] = True
    assert np.array_equal(object_mask(image, "synthetic", "part", "classical"), expected)


def test_backends():
    flat = np.ones((25, 25), np.uint8)
    assert object_mask(flat, "synthetic", "texture", "none") is None
    with pytest.raises(ValueError, match="Unsupported"):
        object_mask(flat, "synthetic", "part", "unsupported")
    with pytest.raises(ValueError, match="foreground"):
        object_mask(flat, "synthetic", "part", "classical")


def test_cache(dataset):
    samples = MVTecAD.load(dataset).samples
    sample = samples[0]
    image = read_png(dataset.root / sample.image_id, color=True)
    mask = cached_object_mask(image, sample, dataset)
    path = dataset.root / "_derived/objectmask/classical" / sample.image_id
    assert np.array_equal(read_png(path) > 0, mask)
    assert np.array_equal(cached_object_mask(image * 0, sample, dataset), mask)
    texture = next(s for s in samples if s.category == "carpet")
    assert cached_object_mask(image, texture, dataset) is None
    assert not (dataset.root / "_derived/objectmask/none").exists()
    write_png(path, np.ones((3, 3), np.uint8))
    with pytest.raises(ValueError, match="Invalid cached"):
        cached_object_mask(image, sample, dataset)
