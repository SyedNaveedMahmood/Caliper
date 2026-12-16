"""Section 5.2. Expected values come from shapes, independently of the implementation."""

import math

import cv2
import numpy as np
import pytest

from caliper.geometry.hard import components, dilate, erode, max_feret, measure


def blank():
    return np.zeros((256, 256), np.uint8)


def square():
    obj = blank()
    obj[10:246, 10:246] = 1
    return obj


def disk(x, y, radius):
    rows, cols = np.ogrid[:256, :256]
    return ((cols - x) ** 2 + (rows - y) ** 2 <= radius**2).astype(np.uint8)


def test_rectangle():
    mask = blank()
    w, h = 67, 31
    mask[20 : 20 + h, 5 : 5 + w] = 255
    assert max_feret(mask) == pytest.approx(math.hypot(w - 1, h - 1), abs=1)
    m = measure(mask, None)
    assert m.largest_component_area_px == w * h
    assert m.area_ratio == w * h / mask.size
    assert m.ref_length == 256 and m.ref_area == mask.size
    assert m.edge_distance_ratio is None


@pytest.mark.parametrize("r", [10, 20, 60])
def test_disk(r):
    mask = disk(100, 100, r)
    assert max_feret(mask) == pytest.approx(2 * r, abs=1)
    assert measure(mask, None).area_ratio * mask.size == pytest.approx(math.pi * r * r, rel=0.02)


@pytest.mark.parametrize("degrees", [0, 30, 45, 90])
def test_line(degrees):
    angle = math.radians(degrees)
    dx, dy = round(100 * math.cos(angle)), round(100 * math.sin(angle))
    mask = cv2.line(blank(), (50, 50), (50 + dx, 50 + dy), 1, 1)
    result = measure(mask, None)
    assert result.count == 1
    assert result.length_ratio * 256 == pytest.approx(100, abs=1.5)
    if degrees != 30:
        assert result.skeleton_length_ratio * 256 == pytest.approx(math.hypot(dx, dy), abs=2)


def test_separation_and_bridge():
    mask = disk(50, 80, 20) | disk(140, 80, 20)
    m = measure(mask, None)
    assert m.count == 2
    assert m.length_ratio * 256 == pytest.approx(40)
    mask[80, 70:121] = 1
    assert measure(mask, None).count == 1


def test_size_cutoff_and_pixel_centres():
    obj = square()
    mask = blank()
    mask[10, 10:25] = 1
    m = measure(mask, obj)
    assert m.count == 0 and m.area_ratio == 15 / obj.sum()
    assert m.length_ratio is m.edge_distance_ratio is m.skeleton_length_ratio is None
    assert measure(mask, obj, min_component_px=15).count == 1
    mask[80:84, 80:84] = 1
    counted = components(mask, 16)
    assert len(counted) == 1 and counted[0].sum() == 16
    m = measure(mask, obj)
    assert m.ref_length == pytest.approx(math.hypot(235, 235))
    assert m.area_ratio == 31 / obj.sum()
    assert m.length_ratio * m.ref_length == pytest.approx(math.hypot(3, 3))
    assert m.edge_distance_ratio * m.ref_length == pytest.approx(70, abs=1)
    mask[10] = 0
    assert m.skeleton_length_ratio == measure(mask, obj).skeleton_length_ratio


def test_edge_distance():
    m = measure(disk(65, 100, 20), square())
    assert m.edge_distance_ratio * m.ref_length == pytest.approx(35, abs=1)
    assert measure(disk(30, 100, 20), square()).edge_distance_ratio == 0


@pytest.mark.parametrize("obj", [None, square()])
def test_empty_defect(obj):
    m = measure(blank(), obj)
    assert m.count == m.area_ratio == m.largest_component_area_px == 0
    assert m.length_ratio is m.edge_distance_ratio is m.skeleton_length_ratio is None


def test_symmetries_and_scale():
    defect = blank()
    defect[85, 55:176] = 1
    obj = square()
    original = measure(defect, obj)
    ratios = ("length_ratio", "area_ratio", "edge_distance_ratio", "skeleton_length_ratio")
    for transform in (np.rot90, np.fliplr):
        changed = measure(transform(defect), transform(obj))
        for key in ratios:
            assert getattr(changed, key) == pytest.approx(getattr(original, key))
    scaled = measure(np.kron(defect, np.ones((2, 2))), np.kron(obj, np.ones((2, 2))))
    for key in ratios:
        assert getattr(scaled, key) == pytest.approx(getattr(original, key), rel=0.02)


def test_exact_disk_morphology():
    point = disk(100, 90, 0)
    assert np.array_equal(dilate(point), disk(100, 90, 2))
    assert np.array_equal(erode(disk(100, 90, 2)), point)
    assert np.array_equal(erode(point, 0), point)
    assert not erode(np.ones((3, 3))).any()
    assert not dilate(blank()).any()


def test_invalid_input():
    with pytest.raises(ValueError, match="shape"):
        measure(blank(), np.ones((20, 20)))
    with pytest.raises(ValueError, match="object"):
        measure(blank(), blank())
    with pytest.raises(ValueError, match="object"):
        measure(blank(), disk(30, 30, 0))
    with pytest.raises(ValueError):
        measure(np.zeros((2, 2, 3)), None)
    with pytest.raises(ValueError):
        erode(blank(), -1)
