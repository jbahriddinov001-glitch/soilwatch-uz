"""Administrative boundaries of Uzbekistan, fetched once from Earth Engine.

Country outline: USDOS LSIB Simple 2017 (U.S. Department of State, public domain).
Regions (viloyatlar): FAO GAUL 2025 level 1 (FAO, non-commercial use).
Both are simplified to ~500 m for plotting only; nothing analytical uses them.
Saved as small GeoJSON files in ``data/boundaries/`` (committed to git) so
figures and maps can be redrawn offline.
"""
from __future__ import annotations

import json
from pathlib import Path

from .config import Paths

COUNTRY_ASSET = "USDOS/LSIB_SIMPLE/2017"
REGIONS_ASSET = "FAO/GAUL/2025/level1"
SIMPLIFY_M = 500


def boundary_dir(paths: Paths) -> Path:
    d = paths.root / "data" / "boundaries"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch(paths: Paths) -> dict[str, Path]:
    from .preflight import get_info, init_ee
    ee = init_ee()
    country = (ee.FeatureCollection(COUNTRY_ASSET)
               .filter(ee.Filter.eq("country_na", "Uzbekistan"))
               .map(lambda f: ee.Feature(f.geometry().simplify(SIMPLIFY_M),
                                         {"name": "Uzbekistan"})))
    regions = (ee.FeatureCollection(REGIONS_ASSET)
               .filter(ee.Filter.eq("ISO3_CODE", "UZB"))
               .map(lambda f: ee.Feature(f.geometry().simplify(SIMPLIFY_M),
                                         {"name": f.get("GAUL1_NAME")})))
    out = {}
    for name, fc, src in (("uzbekistan", country, COUNTRY_ASSET),
                          ("uzbekistan_regions", regions, REGIONS_ASSET)):
        gj = get_info(fc, f"{name} boundary")
        if not gj.get("features"):
            raise RuntimeError(f"No features returned for {name} from {src}")
        gj = normalize(gj)
        gj["source"] = src
        gj["note"] = f"simplified to {SIMPLIFY_M} m for display only"
        p = boundary_dir(paths) / f"{name}.geojson"
        p.write_text(json.dumps(gj))
        out[name] = p
        print(f"[boundaries] {len(gj['features'])} feature(s) -> {p}")
    return out


def normalize(gj: dict) -> dict:
    """Turn GeometryCollections (simplification can leave stray lines) into MultiPolygons."""
    for f in gj.get("features", []):
        g = f["geometry"]
        if g["type"] == "GeometryCollection":
            polys = []
            for sub in g["geometries"]:
                if sub["type"] == "Polygon":
                    polys.append(sub["coordinates"])
                elif sub["type"] == "MultiPolygon":
                    polys += sub["coordinates"]
            f["geometry"] = {"type": "MultiPolygon", "coordinates": polys}
    return gj


def load(paths: Paths) -> tuple[dict | None, dict | None]:
    d = paths.root / "data" / "boundaries"
    c, r = d / "uzbekistan.geojson", d / "uzbekistan_regions.geojson"
    return (normalize(json.loads(c.read_text())) if c.exists() else None,
            normalize(json.loads(r.read_text())) if r.exists() else None)


def iter_rings(geojson: dict):
    """Yield (feature_name, exterior_ring) for every polygon part (lon, lat lists)."""
    for f in geojson.get("features", []):
        g, name = f["geometry"], f["properties"].get("name", "")
        polys = []
        if g["type"] == "Polygon":
            polys = [g["coordinates"]]
        elif g["type"] == "MultiPolygon":
            polys = g["coordinates"]
        elif g["type"] == "GeometryCollection":
            for sub in g["geometries"]:
                if sub["type"] == "Polygon":
                    polys.append(sub["coordinates"])
                elif sub["type"] == "MultiPolygon":
                    polys += sub["coordinates"]
        for poly in polys:
            yield name, poly[0]
