"""Earth Engine feature extraction and sampling.

Order of operations (per Sentinel-2 image, then per window):
  1. link Cloud Score+ (``linkCollection``) and keep pixels with cs_cdf >= threshold
  2. scale DN -> reflectance (x 0.0001) BEFORE any index (SAVI's L=0.5 assumes [0,1])
  3. reject non-positive reflectance in any optical band (guards B3 > 0 etc.)
  4. median composite over the window
  5. compute indices on the composite, masking zero denominators explicitly
  6. mask to ESA WorldCover cropland (class 40)

Sampling: random pixels at the native SWIR scale (20 m) inside each basin box,
split into tiles so each request stays small; transient failures are retried
with exponential backoff and memory/timeout failures split the tile further.
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

from . import config
from .config import Paths


# ---------------------------------------------------------------------------
# Image building
# ---------------------------------------------------------------------------
def _rect(ee, bbox):
    return ee.Geometry.Rectangle(bbox, proj="EPSG:4326", geodesic=False)


def cloud_masked_reflectance(ee, region, start: str, end: str):
    cs = ee.ImageCollection(config.CLOUD_SCORE_PLUS)
    col = (ee.ImageCollection(config.S2_SR).filterBounds(region).filterDate(start, end)
           .linkCollection(cs, [config.CS_BAND])
           .filter(ee.Filter.listContains("system:band_names", config.CS_BAND)))

    def prep(img):
        clear = img.select(config.CS_BAND).gte(config.CS_THRESHOLD)
        refl = img.select(config.OPTICAL_BANDS).multiply(config.REFLECTANCE_SCALE)
        positive = refl.reduce(ee.Reducer.min()).gt(0)
        return ee.Image(refl.updateMask(clear).updateMask(positive)
                        .copyProperties(img, ["system:time_start"]))

    return col.map(prep)


def window_composite(ee, region, year: int, window: str):
    """Median reflectance composite (bands B2..B12, reflectance units)."""
    start, end = config.window_dates(year, window)
    return cloud_masked_reflectance(ee, region, start, end).median()


def add_indices(ee, refl, prefix: str):
    """Feature stack for one window, mirroring ``src/indices.py`` exactly."""
    b2, b3, b4, b8, b11, b12 = (refl.select(b) for b in config.OPTICAL_BANDS)
    L = config.SAVI_L
    valid = (b2.gt(0).And(b3.gt(0)).And(b4.gt(0)).And(b8.gt(0))
             .And(b11.gt(0)).And(b12.gt(0)))

    def ratio(num, den):
        return num.divide(den).updateMask(den.neq(0))

    feats = [
        b4.rename("B4"), b8.rename("B8"), b11.rename("B11"), b12.rename("B12"),
        ratio(b8.subtract(b4), b8.add(b4)).rename("NDVI"),
        ratio(b8.subtract(b4).multiply(1 + L), b8.add(b4).add(L)).rename("SAVI"),
        ratio(b11.subtract(b12), b11.add(b12)).rename("NDSI_SWIR"),
        b3.pow(2).add(b4.pow(2)).sqrt().rename("SI1"),
        b3.multiply(b4).sqrt().rename("SI2"),
        b2.multiply(b4).sqrt().rename("SI3"),
        ratio(b4.multiply(b8), b3).rename("SI4"),
        b3.multiply(2).subtract(b4.add(b8).multiply(5)).rename("VSSI"),
    ]
    names = config.RAW_FEATURE_BANDS + config.INDEX_NAMES
    return ee.Image.cat(feats).updateMask(valid).rename([f"{prefix}_{n}" for n in names]).toFloat()


def cropland_mask(ee):
    wc = ee.ImageCollection(config.WORLDCOVER).first().select(config.WORLDCOVER_BAND)
    return wc.eq(config.CROPLAND_CLASS)


def salinity_label(ee, specs: dict):
    sal = specs["salinity"]
    if sal["asset_type"].upper() == "IMAGE":
        img = ee.Image(config.SALINITY)
    else:
        img = (ee.ImageCollection(config.SALINITY)
               .filter(ee.Filter.inList("system:index", sal["selected_tiles"])).mosaic())
    lab = img.select(sal["band"]).rename("target")
    return lab.toInt() if sal["target_kind"] == "classification" else lab.toFloat()


def feature_stack(ee, region, year: int):
    bare = add_indices(ee, window_composite(ee, region, year, "bare"), "bare")
    peak = add_indices(ee, window_composite(ee, region, year, "peak"), "peak")
    return bare.addBands(peak).updateMask(cropland_mask(ee))


# ---------------------------------------------------------------------------
# Robust requests
# ---------------------------------------------------------------------------
TRANSIENT = ("Too many concurrent", "429", "503", "Deadline", "temporarily",
             "Internal error", "Connection", "reset by peer")
SPLITTABLE = ("timed out", "memory limit", "User memory", "too many pixels",
              "Collection query aborted", "more than 5000")


def with_retry(fn, what: str, tries: int = 5, base: float = 2.0):
    delay = base
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            text = str(exc)
            if any(k in text for k in SPLITTABLE):
                raise _NeedsSplit(text) from exc
            if not any(k in text for k in TRANSIENT) or attempt == tries:
                raise
            print(f"    [retry {attempt}/{tries}] {what}: {text[:100]} - sleep {delay:.0f}s", flush=True)
            time.sleep(delay)
            delay *= 2


class _NeedsSplit(RuntimeError):
    pass


def _split_bbox(bbox, nx=2, ny=2):
    w, s, e, n = bbox
    dx, dy = (e - w) / nx, (n - s) / ny
    return [[w + i * dx, s + j * dy, w + (i + 1) * dx, s + (j + 1) * dy]
            for j in range(ny) for i in range(nx)]


def _fc_to_rows(fc_info: dict) -> list[dict]:
    rows = []
    for f in fc_info.get("features", []):
        p = dict(f.get("properties", {}))
        lon, lat = f["geometry"]["coordinates"]
        p["longitude"], p["latitude"] = lon, lat
        rows.append(p)
    return rows


def country_geometry(ee):
    """Full-resolution Uzbekistan polygon (LSIB), used to clip sampling regions."""
    return (ee.FeatureCollection(config.COUNTRY_ASSET)
            .filter(ee.Filter.eq("country_na", config.COUNTRY_NAME)).geometry())


def _region(ee, bbox):
    r = _rect(ee, bbox)
    return r.intersection(country_geometry(ee), maxError=10) if config.CLIP_TO_COUNTRY else r


def _sample_tile(ee, image, bbox, n: int, seed: int, depth: int = 0) -> list[dict]:
    region = _region(ee, bbox)

    def go():
        fc = image.sample(region=region, scale=config.EXPORT_SCALE_M, numPixels=n * 6,
                          seed=seed, geometries=True, dropNulls=True, tileScale=4)
        fc = fc.randomColumn("rnd", seed).sort("rnd").limit(n)
        return fc.getInfo()

    try:
        return _fc_to_rows(with_retry(go, f"tile {bbox}"))
    except _NeedsSplit as exc:
        if depth >= 2:
            raise RuntimeError(f"Tile {bbox} still fails after 2 splits: {exc}") from exc
        print(f"    [split] tile {bbox} -> 4 sub-tiles ({str(exc)[:80]})", flush=True)
        rows = []
        for k, sub in enumerate(_split_bbox(bbox)):
            rows += _sample_tile(ee, image, sub, max(1, -(-n // 4)), seed + 101 * (k + 1), depth + 1)
        return rows


def sample_basin(ee, specs: dict, basin: str, n_points: int, year: int, seed: int,
                 paths: Paths) -> pd.DataFrame:
    bbox = config.BASINS[basin]
    image = feature_stack(ee, _rect(ee, bbox), year).addBands(salinity_label(ee, specs))
    tiles = _split_bbox(bbox)
    if config.CLIP_TO_COUNTRY:
        # allocate points by the Uzbek share of each tile, so density stays uniform
        areas = with_retry(lambda: ee.List([_region(ee, t).area(10) for t in tiles]).getInfo(),
                           f"{basin} tile areas")
        full = with_retry(lambda: _rect(ee, bbox).area(10).getInfo(), f"{basin} box area")
        share = sum(areas) / full
        if share < 0.999:
            config.log_fallback(paths, "sampling",
                                f"{basin}: only {share:.1%} of the box is inside {config.COUNTRY_NAME}; "
                                "sampling is restricted to that part")
        keep = [(t, a) for t, a in zip(tiles, areas) if a > 0]
        quotas = [max(1, round(n_points * a / sum(areas))) for _, a in keep]
        tiles = [t for t, _ in keep]
    else:
        quotas = [-(-n_points // len(tiles))] * len(tiles)
    rows = []
    for i, (tile, quota) in enumerate(zip(tiles, quotas)):
        got = _sample_tile(ee, image, tile, quota, seed + i)
        print(f"  [{basin}] tile {i + 1}/{len(tiles)}: {len(got)} valid points", flush=True)
        rows += got
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(
            f"No valid sample in {basin}: cropland ∩ cloud-free ∩ labelled pixels is empty. "
            "Check DATASET_AUDIT.md coverage and the basin box.")
    df = df.drop(columns=[c for c in ("rnd",) if c in df.columns])
    df["basin"] = basin
    df["year"] = year
    if len(df) < n_points:
        config.log_fallback(paths, "sampling",
                            f"{basin}: requested {n_points} points, only {len(df)} valid "
                            "(masks remove pixels); continuing with what exists")
    return df


def resample_points(ee, df: pd.DataFrame, year: int, chunk: int = 400) -> pd.DataFrame:
    """Re-extract features for the SAME point locations in another year."""
    out = []
    for basin, sub in df.groupby("basin"):
        stack = feature_stack(ee, _rect(ee, config.BASINS[basin]), year)
        for i in range(0, len(sub), chunk):
            part = sub.iloc[i:i + chunk]
            fc = ee.FeatureCollection([
                ee.Feature(ee.Geometry.Point([r.longitude, r.latitude]), {"pid": r.pid})
                for r in part.itertuples()])
            info = with_retry(lambda: stack.sampleRegions(
                collection=fc, scale=config.EXPORT_SCALE_M, geometries=False,
                tileScale=4).getInfo(), f"resample {basin} {year}")
            out += [f["properties"] for f in info["features"]]
        print(f"  [{basin}] {year}: {sum(1 for r in out if r['pid'] in set(sub.pid))}/{len(sub)} "
              "points have valid features", flush=True)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Previews for figures / map
# ---------------------------------------------------------------------------
PREVIEW_LAYERS = {"bare_SI1": ("bare", "SI1", ["#0d0887", "#7e03a8", "#cc4778", "#f89540", "#f0f921"]),
                  "peak_NDVI": ("peak", "NDVI", ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"])}


def export_previews(ee, year: int, paths: Paths) -> dict:
    """Small PNG thumbnails + (short-lived) XYZ tile URLs for each basin and layer."""
    meta = {"year": year, "layers": {}}
    for basin, bbox in config.BASINS.items():
        region = _rect(ee, bbox)
        stack = feature_stack(ee, region, year)
        for name, (_, _, palette) in PREVIEW_LAYERS.items():
            band = stack.select(name)
            try:
                pct = with_retry(lambda: band.reduceRegion(
                    ee.Reducer.percentile([2, 98]), region, scale=200, maxPixels=1e9,
                    bestEffort=True).getInfo(), f"preview stretch {basin}/{name}")
                lo, hi = pct.get(f"{name}_p2"), pct.get(f"{name}_p98")
                if lo is None or hi is None:
                    raise RuntimeError("no valid pixels for the stretch")
                vis = {"min": lo, "max": hi, "palette": palette}
                url = band.getThumbURL({**vis, "region": region, "dimensions": 512, "format": "png"})
                png = paths.previews / f"{basin}_{name}.png"
                urllib.request.urlretrieve(url, png)
                tiles = band.getMapId(vis)["tile_fetcher"].url_format
                meta["layers"][f"{basin}|{name}"] = {"png": str(png.relative_to(paths.root)),
                                                     "bbox": bbox, "min": lo, "max": hi,
                                                     "palette": palette, "tile_url": tiles}
                print(f"  preview {basin}/{name}: ok", flush=True)
            except Exception as exc:  # noqa: BLE001
                config.log_fallback(paths, "previews", f"{basin}/{name} preview failed: {exc}")
    (paths.previews / "previews.json").write_text(json.dumps(meta, indent=2))
    return meta


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run(mode: str, specs: dict, paths: Paths | None = None) -> dict[str, Path]:
    from .preflight import init_ee
    paths = (paths or Paths()).ensure()
    ee = init_ee()
    n = config.PILOT_POINTS_PER_BASIN if mode == "pilot" else config.FULL_POINTS_PER_BASIN
    year = specs["years"]["primary_s2_year"]
    print(f"[gee] mode={mode}: {n} points/basin, imagery year {year}, "
          f"labels {specs['salinity']['selected_image_id']}", flush=True)
    frames = []
    for k, basin in enumerate(config.BASINS):
        frames.append(sample_basin(ee, specs, basin, n, year, config.SEED + 1000 * k, paths))
    df = pd.concat(frames, ignore_index=True)
    df.insert(0, "pid", [f"{b}_{i:05d}" for i, b in enumerate(df["basin"])])
    out = {"samples": paths.processed / f"samples_{mode}.csv"}
    df.to_csv(out["samples"], index=False)
    print(f"[gee] wrote {len(df)} rows -> {out['samples']}")
    print("[gee] class/target summary per basin:\n" +
          df.groupby("basin")["target"].describe().to_string())

    sens = specs["years"].get("sensitivity_year")
    if sens:
        print(f"[gee] sensitivity: re-extracting the same points with {sens} imagery", flush=True)
        rec = resample_points(ee, df, sens)
        out["recent"] = paths.processed / f"samples_{mode}_recent_{sens}.csv"
        rec.to_csv(out["recent"], index=False)
    else:
        config.log_fallback(paths, "sampling", "no sensitivity year available; recent-year check skipped")

    from . import boundaries
    if boundaries.load(paths)[0] is None:
        boundaries.fetch(paths)
    print("[gee] exporting previews ...", flush=True)
    export_previews(ee, year, paths)
    return out
