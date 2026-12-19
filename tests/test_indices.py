"""Every spectral index against hand-calculated values.

Hand calculation (DN -> reflectance x 0.0001):
  B2=500->0.05  B3=1000->0.10  B4=2000->0.20  B8=4000->0.40  B11=3000->0.30  B12=2000->0.20
  NDVI      = (0.4-0.2)/(0.4+0.2)               = 0.333333
  SAVI      = 1.5*(0.4-0.2)/(0.4+0.2+0.5)       = 0.272727
  NDSI_SWIR = (0.3-0.2)/(0.3+0.2)               = 0.2
  SI1       = sqrt(0.1^2+0.2^2) = sqrt(0.05)    = 0.223607
  SI2       = sqrt(0.1*0.2)     = sqrt(0.02)    = 0.141421
  SI3       = sqrt(0.05*0.2)    = sqrt(0.01)    = 0.1
  SI4       = 0.2*0.4/0.1                       = 0.8
  VSSI      = 2*0.1 - 5*(0.2+0.4)               = -2.8
"""
import numpy as np
import pytest

from src import config, indices

DN = {"B2": 500, "B3": 1000, "B4": 2000, "B8": 4000, "B11": 3000, "B12": 2000}
EXPECTED = {"B4": 0.2, "B8": 0.4, "B11": 0.3, "B12": 0.2, "NDVI": 1 / 3, "SAVI": 0.3 / 1.1,
            "NDSI_SWIR": 0.2, "SI1": 0.05 ** 0.5, "SI2": 0.02 ** 0.5, "SI3": 0.1,
            "SI4": 0.8, "VSSI": -2.8}


@pytest.mark.parametrize("name", list(EXPECTED))
def test_hand_calculated(name):
    out = indices.compute_all({k: np.array([v]) for k, v in DN.items()})
    assert out[name][0] == pytest.approx(EXPECTED[name], rel=1e-9)


def test_feature_names_match_config():
    out = indices.compute_all({k: np.array([v]) for k, v in DN.items()})
    assert list(out) == config.RAW_FEATURE_BANDS + config.INDEX_NAMES


def test_savi_scaling_order():
    """SAVI on raw DN (wrong order) differs from SAVI on reflectance (right order)."""
    right = indices.savi(indices.scale_dn(2000), indices.scale_dn(4000))
    wrong = indices.savi(np.float64(2000), np.float64(4000))
    assert right == pytest.approx(0.272727, abs=1e-6)
    assert wrong == pytest.approx(1.5 * 2000 / 6000.5, rel=1e-9)
    assert abs(right - wrong) > 0.2


def test_zero_denominator_gives_nan_not_inf():
    assert np.isnan(indices.si4(np.array([0.0]), np.array([0.2]), np.array([0.4])))[0]
    assert np.isnan(indices.ndvi(np.array([0.0]), np.array([0.0])))[0]
    assert np.isnan(indices.ndsi_swir(np.array([0.0]), np.array([0.0])))[0]


def test_negative_reflectance_rejected():
    dn = {k: np.array([v, v]) for k, v in DN.items()}
    dn["B3"] = np.array([-5, 1000])
    out = indices.compute_all(dn)
    for name, arr in out.items():
        assert np.isnan(arr[0]), name          # whole pixel masked
        assert np.isfinite(arr[1]), name       # good pixel untouched


def test_nan_and_inf_propagate_as_nan():
    for bad in (np.nan, np.inf):
        dn = {k: np.array([v], dtype=float) for k, v in DN.items()}
        dn["B8"] = np.array([bad])
        out = indices.compute_all(dn)
        assert all(np.isnan(v[0]) for v in out.values())
        assert not any(np.isinf(v[0]) for v in out.values())


def test_vectorised_matches_scalar():
    rng = np.random.default_rng(1)
    dn = {b: rng.uniform(100, 6000, 50) for b in config.OPTICAL_BANDS}
    out = indices.compute_all(dn)
    i = 17
    one = indices.compute_all({k: v[i:i + 1] for k, v in dn.items()})
    for k in out:
        assert out[k][i] == pytest.approx(one[k][0])
