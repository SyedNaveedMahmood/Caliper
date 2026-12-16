from dataclasses import replace

import numpy as np
import pytest

from caliper.data.mvtec_ad import MVTecAD
from caliper.geometry.dino import foreground
from caliper.geometry.validity import check_mask, eligibility
from caliper.ground_truth import make_row


def test_outside_and_connectivity():
    obj = np.zeros((20, 20), bool)
    obj[:10, :10] = True
    defect = obj.copy()
    defect[0, :2] = False
    defect[18, :2] = True
    original = obj.copy()
    checks = check_mask(defect, obj, 100)
    assert checks.objectmask_valid and checks.defect_outside_frac == 0.02
    assert np.array_equal(obj, original)
    defect[18, 2] = True
    assert not check_mask(defect, obj, 100).objectmask_valid
    obj[10, 10] = True
    assert check_mask(None, obj, 100).object_connected
    obj[19, 19] = True
    bad = check_mask(None, obj, 100)
    assert not bad.object_connected and not bad.objectmask_valid
    assert bad.defect_outside_frac is None
    assert check_mask(defect, None, None).objectmask_valid is None


@pytest.mark.parametrize(("area", "valid"), [(74, False), (75, True), (125, True), (126, False)])
def test_area_boundaries(area, valid):
    result = check_mask(None, np.ones((1, area), bool), 100)
    assert result.objectmask_valid is valid
    assert result.obj_area_dev == pytest.approx(area / 100 - 1)


def test_exclusions():
    def flags(geo=None, area=0.01, tiny=False, valid=True):
        return eligibility(geo, area, tiny, valid, is_good=False)

    for row in (flags(False), flags(True, 0.5), flags(area=0.9)):
        assert row["presence_only"]
        assert not any(v for k, v in row.items() if k.endswith("_eligible"))
    assert not flags(area=0.4999)["whole_object"]
    assert flags()["geometry_valid"] is None
    bad = flags(valid=False)
    assert bad["count_eligible"] and not bad["area_eligible"] and not bad["edge_eligible"]
    assert not bad["length_eligible"]
    assert flags(tiny=True, valid=False)["presence_only"]
    assert flags(tiny=True)["area_eligible"] and not flags(tiny=True)["count_eligible"]
    assert flags(valid=None)["length_eligible"] and not flags(valid=None)["edge_eligible"]


def test_flag_does_not_change_raw_geometry(dataset):
    sample = next(s for s in MVTecAD.load(dataset).samples if not s.is_good)
    settings = {sample.category: {sample.defect_type: {"geometry_valid": False}}}
    original = make_row(dataset, sample)
    flagged = make_row(replace(dataset, defect_types=settings), sample)
    assert flagged["presence_only"] and flagged["geometry_valid"] is False
    assert original["geometry_valid"] is None
    for q in ("area_ratio", "length_ratio", "edge_distance_ratio", "count"):
        assert original[q] == flagged[q]


def test_reference_sign_and_flat_morphology():
    values = np.zeros((10, 10), np.float32)
    values[2:8, 2:8] = 11
    values[0, 9] = 11
    result = foreground(values, values.shape)
    assert np.array_equal(result, foreground(-values, values.shape))
    assert result[1, 0] and not result[1, 5]  # flat patch neighbour across row boundary
    assert not foreground(np.full((10, 10), 10), values.shape).any()
