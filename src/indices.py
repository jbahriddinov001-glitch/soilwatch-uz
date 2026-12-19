"""Reference (NumPy) implementation of every spectral index.

The Earth Engine implementation in ``gee_pipeline.add_indices_ee`` mirrors
these formulas one-to-one; the unit tests check this module against
hand-calculated values.

Order of operations matters: digital numbers (DN) are scaled to surface
reflectance (x 0.0001) BEFORE any index is computed. SAVI's additive soil
constant L = 0.5 is defined for reflectance in [0, 1]; applying it to DN
(0..10000) would make L negligible and silently change the index.
"""
from __future__ import annotations

import numpy as np

from . import config


def scale_dn(dn):
    """Scale Sentinel-2 L2A DN to reflectance."""
    return np.asarray(dn, dtype="float64") * config.REFLECTANCE_SCALE


def _valid(*arrays):
    """True where every input is finite and strictly positive reflectance."""
    ok = np.ones(np.broadcast(*arrays).shape, dtype=bool)
    for a in arrays:
        a = np.asarray(a, dtype="float64")
        ok &= np.isfinite(a) & (a > 0)
    return ok


def _safe_div(num, den, valid):
    num = np.asarray(num, dtype="float64")
    den = np.asarray(den, dtype="float64")
    out = np.full(np.broadcast(num, den).shape, np.nan)
    good = valid & np.isfinite(den) & (den != 0)
    np.divide(num, den, out=out, where=good)
    return out


def ndvi(b4, b8):
    v = _valid(b4, b8)
    return _safe_div(np.subtract(b8, b4), np.add(b8, b4), v)


def savi(b4, b8, L=config.SAVI_L):
    v = _valid(b4, b8)
    return _safe_div((1 + L) * np.subtract(b8, b4), np.add(np.add(b8, b4), L), v)


def ndsi_swir(b11, b12):
    v = _valid(b11, b12)
    return _safe_div(np.subtract(b11, b12), np.add(b11, b12), v)


def si1(b3, b4):
    v = _valid(b3, b4)
    return np.where(v, np.sqrt(np.square(b3, dtype="float64") + np.square(b4, dtype="float64")), np.nan)


def si2(b3, b4):
    v = _valid(b3, b4)
    return np.where(v, np.sqrt(np.clip(np.multiply(b3, b4, dtype="float64"), 0, None)), np.nan)


def si3(b2, b4):
    v = _valid(b2, b4)
    return np.where(v, np.sqrt(np.clip(np.multiply(b2, b4, dtype="float64"), 0, None)), np.nan)


def si4(b3, b4, b8):
    v = _valid(b3, b4, b8)
    return _safe_div(np.multiply(b4, b8, dtype="float64"), b3, v)


def vssi(b3, b4, b8):
    v = _valid(b3, b4, b8)
    return np.where(v, 2 * np.asarray(b3, "float64") - 5 * (np.add(b4, b8, dtype="float64")), np.nan)


def compute_all(dn: dict) -> dict:
    """Compute every feature from a dict of raw DN arrays keyed by band name.

    Returns reflectance bands (B4, B8, B11, B12) plus all indices. Pixels with
    any non-positive / non-finite reflectance become NaN in every output, which
    mirrors the masking done in Earth Engine.
    """
    r = {b: scale_dn(dn[b]) for b in config.OPTICAL_BANDS}
    valid = _valid(*r.values())
    out = {
        "B4": r["B4"], "B8": r["B8"], "B11": r["B11"], "B12": r["B12"],
        "NDVI": ndvi(r["B4"], r["B8"]),
        "SAVI": savi(r["B4"], r["B8"]),
        "NDSI_SWIR": ndsi_swir(r["B11"], r["B12"]),
        "SI1": si1(r["B3"], r["B4"]),
        "SI2": si2(r["B3"], r["B4"]),
        "SI3": si3(r["B2"], r["B4"]),
        "SI4": si4(r["B3"], r["B4"], r["B8"]),
        "VSSI": vssi(r["B3"], r["B4"], r["B8"]),
    }
    return {k: np.where(valid, v, np.nan) for k, v in out.items()}
