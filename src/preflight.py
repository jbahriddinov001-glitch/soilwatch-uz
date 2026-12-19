"""Phase 1 preflight: authenticate to Earth Engine and inspect every dataset live.

Nothing here is assumed: band names, dates, scales, value ranges and coverage
are all queried from Earth Engine and written to
``data/processed/preflight_specs.json`` and ``reports/DATASET_AUDIT.md``.
Later stages read the specs file instead of hardcoding dataset properties.

If authentication or dataset access fails, ``PreflightBlocked`` is raised with
the root cause and the exact command a human must run. No outputs are faked.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import time
from pathlib import Path

from . import config
from .config import Paths


class PreflightBlocked(RuntimeError):
    """A hard blocker that needs human action (auth, project, dataset access)."""

    def __init__(self, cause: str, commands: list[str]):
        self.cause = cause
        self.commands = commands
        super().__init__(cause)

    def render(self) -> str:
        lines = ["", "=" * 72, "BLOCKED: human action required", "=" * 72,
                 f"Root cause: {self.cause}", "", "Run:"]
        lines += [f"  {c}" for c in self.commands]
        lines.append("=" * 72)
        return "\n".join(lines)


AUTH_COMMANDS = [
    "cd saltwatch-uz && source .venv/bin/activate",
    "earthengine authenticate            # or: earthengine authenticate --auth_mode=notebook",
    "export GCP_PROJECT_ID=<your-cloud-project-id>   # must be registered for Earth Engine",
    "python run_all.py --mode preflight",
]


# ---------------------------------------------------------------------------
# Earth Engine helpers
# ---------------------------------------------------------------------------
def init_ee(project: str | None = None):
    """Initialise Earth Engine or raise PreflightBlocked with exact instructions."""
    try:
        project = project or config.get_project_id()
    except config.ConfigError as exc:
        raise PreflightBlocked(str(exc).splitlines()[0], AUTH_COMMANDS) from exc
    import ee
    try:
        ee.Initialize(project=project)
        ee.Number(1).getInfo()          # forces a real authenticated round trip
    except Exception as exc:  # noqa: BLE001 - we re-raise with the root cause
        msg = f"{type(exc).__name__}: {exc}"
        if "not registered" in msg.lower() or "permission" in msg.lower():
            cmds = ["Register the project for Earth Engine at "
                    "https://code.earthengine.google.com/register",
                    "Then make sure the Earth Engine API is enabled for it in the "
                    "Google Cloud console", *AUTH_COMMANDS[-2:]]
        else:
            cmds = AUTH_COMMANDS
        raise PreflightBlocked(f"ee.Initialize(project={project!r}) failed -> {msg}", cmds) from exc
    return ee


def get_info(obj, what: str, tries: int = 5):
    """getInfo with exponential backoff for transient EE errors."""
    delay = 2.0
    for attempt in range(1, tries + 1):
        try:
            return obj.getInfo()
        except Exception as exc:  # noqa: BLE001
            text = str(exc)
            transient = any(k in text for k in (
                "Too many concurrent", "429", "503", "Deadline", "timed out",
                "Internal error", "temporarily"))
            if not transient or attempt == tries:
                raise RuntimeError(f"Earth Engine query failed for {what}: {text}") from exc
            print(f"  [retry {attempt}/{tries}] {what}: {text[:120]} - sleeping {delay:.0f}s")
            time.sleep(delay)
            delay *= 2


def _rect(ee, bbox):
    return ee.Geometry.Rectangle(bbox, proj="EPSG:4326", geodesic=False)


def _asset_type(ee, asset_id: str) -> str:
    try:
        return ee.data.getAsset(asset_id)["type"]
    except Exception as exc:  # noqa: BLE001
        raise PreflightBlocked(
            f"Dataset {asset_id} is not accessible: {type(exc).__name__}: {exc}",
            ["Open https://code.earthengine.google.com and check the asset id / your access",
             "If it is a community (sat-io) asset, confirm it still exists at "
             "https://gee-community-catalog.org",
             "python run_all.py --mode preflight"]) from exc


def _band_specs(ee, img) -> dict:
    """Band names, data types, CRS and nominal scale (m) of every band."""
    names = img.bandNames()
    specs = names.map(lambda b: ee.Dictionary({
        "band": b,
        "crs": img.select([b]).projection().crs(),
        "nominal_scale_m": img.select([b]).projection().nominalScale(),
    }))
    return {"bands": specs, "types": img.bandTypes()}


# ---------------------------------------------------------------------------
# Inspections
# ---------------------------------------------------------------------------
def inspect_s2(ee) -> dict:
    """Band specs plus exact per-window image counts.

    Counting is done client-side from one list of acquisition dates per basin
    (raw collection and Cloud-Score+-linked collection), instead of one server
    query per basin/year/window: identical counts, ~20x fewer requests.
    """
    region0 = _rect(ee, config.BASINS[config.TRAIN_BASIN])
    col0 = ee.ImageCollection(config.S2_SR).filterBounds(region0)
    first = ee.Image(col0.filterDate("2015-06-01", "2018-01-01").sort("system:time_start").first())
    info = get_info(ee.Dictionary({
        "first_date": ee.Date(col0.aggregate_min("system:time_start")).format("YYYY-MM-dd"),
        "last_date": ee.Date(col0.filterDate(
            dt.date.today().replace(day=1).isoformat(), "2100-01-01")
            .aggregate_max("system:time_start")).format("YYYY-MM-dd"),
        "first_id": first.id(),
        **_band_specs(ee, first.select(config.OPTICAL_BANDS + ["SCL"])),
    }), "S2 metadata")
    info["date_range_note"] = (f"dates are for images intersecting the {config.TRAIN_BASIN} box")

    cs = ee.ImageCollection(config.CLOUD_SCORE_PLUS)
    y0, y1 = min(config.CANDIDATE_YEARS), max(config.CANDIDATE_YEARS)
    months = ee.Filter.Or(ee.Filter.calendarRange(3, 4, "month"),
                          ee.Filter.calendarRange(7, 8, "month"))
    counts = {}
    for basin, bbox in config.BASINS.items():
        print(f"  [s2] listing acquisitions for {basin} ...", flush=True)
        c = (ee.ImageCollection(config.S2_SR).filterBounds(_rect(ee, bbox))
             .filterDate(f"{y0}-01-01", f"{y1 + 1}-01-01").filter(months))
        linked = c.linkCollection(cs, [config.CS_BAND]).filter(
            ee.Filter.listContains("system:band_names", config.CS_BAND))
        got = get_info(ee.Dictionary({"raw": c.aggregate_array("system:time_start"),
                                      "cs": linked.aggregate_array("system:time_start")}),
                       f"S2 acquisition dates {basin}")
        days = {k: [dt.datetime.fromtimestamp(t / 1000, dt.UTC).date() for t in v]
                for k, v in got.items()}
        for year in config.CANDIDATE_YEARS:
            for win in config.SEASONS:
                a, b = (dt.date.fromisoformat(d) for d in config.window_dates(year, win))
                counts[f"{basin}|{year}|{win}"] = {
                    "n_images": sum(a <= d < b for d in days["raw"]),
                    "n_with_cs_plus": sum(a <= d < b for d in days["cs"])}
    info["counts"] = counts
    info["count_note"] = ("counts are image granules (tiles x dates) intersecting the box; "
                          "one date can contribute several granules")
    return info


def inspect_cloud_score(ee) -> dict:
    col = ee.ImageCollection(config.CLOUD_SCORE_PLUS).filterBounds(
        _rect(ee, config.BASINS[config.TRAIN_BASIN]))
    first = col.sort("system:time_start").first()
    last = col.sort("system:time_start", False).first()
    info = get_info(ee.Dictionary({
        "first_date": first.date().format("YYYY-MM-dd"),
        "last_date": last.date().format("YYYY-MM-dd"),
        **_band_specs(ee, first),
    }), "Cloud Score+ metadata")
    info["has_cs_cdf"] = any(b["band"] == config.CS_BAND for b in info["bands"])
    if not info["has_cs_cdf"]:
        raise PreflightBlocked(
            f"Cloud Score+ band {config.CS_BAND!r} not found; bands are "
            f"{[b['band'] for b in info['bands']]}",
            ["Update CS_BAND in src/config.py to the correct band name",
             "python run_all.py --mode preflight"])
    return info


def inspect_worldcover(ee) -> dict:
    img = ee.ImageCollection(config.WORLDCOVER).first()
    info = get_info(ee.Dictionary({"id": img.id(), **_band_specs(ee, img)}),
                    "WorldCover metadata")
    if not any(b["band"] == config.WORLDCOVER_BAND for b in info["bands"]):
        raise PreflightBlocked(f"WorldCover band {config.WORLDCOVER_BAND!r} missing",
                               ["Fix WORLDCOVER_BAND in src/config.py"])
    hist = {}
    for basin, bbox in config.BASINS.items():
        hist[basin] = img.select(config.WORLDCOVER_BAND).reduceRegion(
            ee.Reducer.frequencyHistogram(), _rect(ee, bbox), scale=100,
            maxPixels=1e9, bestEffort=True).get(config.WORLDCOVER_BAND)
    info["class_histogram_100m"] = get_info(ee.Dictionary(hist), "WorldCover histograms")
    for basin, h in info["class_histogram_100m"].items():
        total = sum(h.values()) or 1
        info.setdefault("cropland_fraction", {})[basin] = h.get(str(config.CROPLAND_CLASS), 0) / total
    return info


def _year_from(text: str) -> int | None:
    m = re.findall(r"(19[89]\d|20[0-3]\d)", text or "")
    return int(m[-1]) if m else None


def inspect_salinity(ee) -> dict:
    asset_type = _asset_type(ee, config.SALINITY)
    info: dict = {"asset_id": config.SALINITY, "asset_type": asset_type}
    if asset_type.upper() == "IMAGE":
        images = [{"id": config.SALINITY}]
        col = ee.ImageCollection([ee.Image(config.SALINITY)])
    else:
        col = ee.ImageCollection(config.SALINITY)
        meta = get_info(col.map(lambda im: ee.Feature(None, {
            "id": im.id(),
            "time_start": im.get("system:time_start"),
            "bands": im.bandNames(),
            "props": im.propertyNames(),
        })).limit(200), "salinity collection listing")
        images = [f["properties"] for f in meta["features"]]
    info["collection_size"] = len(images)
    for im in images:
        ts = im.get("time_start")
        im["date"] = (dt.datetime.fromtimestamp(ts / 1000, dt.UTC).date().isoformat()
                      if ts is not None else None)
        im["year"] = int(im["date"][:4]) if im["date"] else _year_from(im["id"])
    info["images"] = images

    # Choose the reference image: the latest year (closest to the Sentinel-2 era).
    dated = [im for im in images if im.get("year")]
    if not dated:
        raise PreflightBlocked("Could not determine a year for any salinity image",
                               ["Inspect the asset in the Code Editor and set the year manually"])
    ref_year = max(im["year"] for im in dated)
    tiles = sorted(im["id"] for im in dated if im["year"] == ref_year)
    if asset_type.upper() == "IMAGE":
        img = ee.Image(config.SALINITY)
        native = img
    else:
        # The collection stores each year as several spatial tiles: mosaic every
        # tile of the chosen year. A mosaic has no native projection, so pixel
        # counts below use the projection of one source tile (all tiles share it).
        ycol = col.filter(ee.Filter.inList("system:index", tiles))
        native = ee.Image(ycol.first())
        img = ycol.mosaic()
    spec = get_info(ee.Dictionary(_band_specs(ee, native)), "salinity band specs")
    band = spec["bands"][0]["band"]
    if len(spec["bands"]) > 1:
        info["band_note"] = (f"Image has {len(spec['bands'])} bands; using the first "
                             f"({band!r}). All: {[b['band'] for b in spec['bands']]}")
    info.update({"selected_year": ref_year, "selected_tiles": tiles,
                 "selected_image_id": f"mosaic of {len(tiles)} tile(s) for {ref_year}",
                 "band": band, "band_specs": spec})

    # Per-basin value distribution and real non-null coverage.
    native_scale = spec["bands"][0]["nominal_scale_m"]
    per_basin = {}
    for basin, bbox in config.BASINS.items():
        region = _rect(ee, bbox)
        b = img.select(band)
        grid = dict(crs=native.select(band).projection(), scale=native_scale, maxPixels=1e9)
        per_basin[basin] = ee.Dictionary({
            "hist": b.reduceRegion(ee.Reducer.frequencyHistogram(), region, **grid).get(band),
            "stats": b.reduceRegion(ee.Reducer.minMax().combine(ee.Reducer.mean(), "", True)
                                    .combine(ee.Reducer.percentile([2, 50, 98]), "", True),
                                    region, **grid),
            "valid_px": b.mask().gt(0).reduceRegion(ee.Reducer.sum(), region, **grid).get(band),
            "total_px": ee.Image.constant(1).reduceRegion(ee.Reducer.count(), region,
                                                         **grid).get("constant"),
            # overlap of a valid label with cropland, both at the label's scale
            "valid_and_cropland_px": b.mask().gt(0).And(
                ee.ImageCollection(config.WORLDCOVER).first().select(config.WORLDCOVER_BAND)
                .eq(config.CROPLAND_CLASS)).reduceRegion(
                    ee.Reducer.sum(), region, **grid).get(band),
        })
    info["per_basin"] = get_info(ee.Dictionary(per_basin), "salinity per-basin coverage")
    for basin, d in info["per_basin"].items():
        d["coverage_fraction"] = (d["valid_px"] or 0) / (d["total_px"] or 1)

    # Decide the target type from what is actually in the data.
    values = set()
    for d in info["per_basin"].values():
        values |= {float(k) for k in (d.get("hist") or {})}
    is_int_type = "int" in json.dumps(spec["types"]).lower()
    integral = all(abs(v - round(v)) < 1e-9 for v in values)
    if values and integral and len(values) <= config.MAX_CLASSES_FOR_CLASSIFICATION:
        info["target_kind"] = "classification"
        info["class_values"] = sorted(int(v) for v in values)
    else:
        info["target_kind"] = "regression"
    info["integer_band_type"] = is_int_type
    return info


def inspect_hwsd(ee) -> dict:
    """Metadata context ONLY: mapping-unit ids are not EC values."""
    try:
        t = _asset_type(ee, config.HWSD_SMU)
        img = ee.Image(config.HWSD_SMU) if t.upper() == "IMAGE" else ee.ImageCollection(config.HWSD_SMU).first()
        info = get_info(ee.Dictionary(_band_specs(ee, img)), "HWSD metadata")
        info["asset_type"] = t
    except (PreflightBlocked, RuntimeError) as exc:
        info = {"error": str(exc)}
    info["usage"] = "metadata context only - mapping-unit ids are NOT treated as EC values"
    return info


def inspect_local_rasters(paths: Paths) -> list[dict]:
    out = []
    for f in sorted(list(paths.raw.glob("*.tif")) + list(paths.raw.glob("*.tiff"))):
        try:
            import rasterio
            with rasterio.open(f) as ds:
                out.append({"file": f.name, "crs": str(ds.crs), "bounds": list(ds.bounds),
                            "res": list(ds.res), "dtype": ds.dtypes[0], "nodata": ds.nodata,
                            "count": ds.count})
        except Exception as exc:  # noqa: BLE001
            out.append({"file": f.name, "error": str(exc)})
    return out


def choose_years(s2: dict, salinity_year: int) -> dict:
    """Pick the earliest usable S2 year and a recent sensitivity year from real counts."""
    def usable(year):
        return all(s2["counts"].get(f"{b}|{year}|{w}", {}).get("n_with_cs_plus", 0)
                   >= config.MIN_IMAGES_PER_WINDOW
                   for b in config.BASINS for w in config.SEASONS)

    today = dt.date.today()
    complete = [y for y in config.CANDIDATE_YEARS
                if dt.date.fromisoformat(config.window_dates(y, "peak")[1]) <= today]
    usable_years = [y for y in complete if usable(y)]
    if not usable_years:
        raise PreflightBlocked(
            f"No year has >= {config.MIN_IMAGES_PER_WINDOW} Cloud-Score+-linked Sentinel-2 "
            "images in both windows for every basin",
            ["Inspect reports/DATASET_AUDIT.md (image count table)",
             "Lower MIN_IMAGES_PER_WINDOW or widen WINDOWS in src/config.py, then re-run preflight"])
    primary = usable_years[0]
    recent = [y for y in config.SENSITIVITY_YEARS_WANTED if y in usable_years]
    return {
        "salinity_reference_year": salinity_year,
        "primary_s2_year": primary,
        "temporal_gap_years": primary - salinity_year,
        "sensitivity_year": recent[-1] if recent else None,
        "usable_years": usable_years,
        "rule": (f"primary = earliest complete year where every basin has >= "
                 f"{config.MIN_IMAGES_PER_WINDOW} Cloud-Score+-linked images in both windows; "
                 f"sensitivity = latest such year in {config.SENSITIVITY_YEARS_WANTED}"),
    }


# ---------------------------------------------------------------------------
# Audit report
# ---------------------------------------------------------------------------
def _fmt(v, nd=4):
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def write_audit(specs: dict, paths: Paths) -> Path:
    L = ["# DATASET AUDIT — SaltWatch UZ", "",
         f"Generated by `src/preflight.py` on {specs.get('generated', '?')}.", ""]
    if specs.get("status") == "BLOCKED":
        L += ["## Status: BLOCKED", "", f"**Root cause:** {specs['blocked']['cause']}", "",
              "**Run:**", "", "```bash", *specs["blocked"]["commands"], "```", "",
              "No dataset was inspected, so no specs exist yet. "
              "Later stages refuse to run until this is fixed.", ""]
        out = paths.reports / "DATASET_AUDIT.md"
        out.write_text("\n".join(L))
        return out

    L += ["Every value below was queried live from Earth Engine; nothing is assumed.", ""]
    s2, cs, wc, sal = specs["s2"], specs["cloud_score_plus"], specs["worldcover"], specs["salinity"]
    yrs = specs["years"]
    L += ["## Temporal pairing", "",
          f"- Salinity reference image: `{sal['selected_image_id']}` (year **{yrs['salinity_reference_year']}**)",
          f"- Sentinel-2 SR (harmonized) archive over Uzbekistan: {s2['first_date']} → {s2['last_date']}",
          f"- Primary Sentinel-2 year: **{yrs['primary_s2_year']}** "
          f"(gap = **{yrs['temporal_gap_years']} years** after the label year)",
          f"- Recent sensitivity year: **{yrs['sensitivity_year']}**",
          f"- Rule: {yrs['rule']}",
          f"- Usable years found: {yrs['usable_years']}", "",
          "The salinity labels pre-date every usable Sentinel-2 image. Any land-use or "
          "salinity change between the label year and the imagery year is unmodelled noise "
          "in the labels. The sensitivity run (same points, recent imagery) quantifies how "
          "much the results depend on the imagery year.", ""]

    L += ["## COPERNICUS/S2_SR_HARMONIZED", "",
          "| band | CRS | nominal scale (m) |", "|---|---|---|"]
    L += [f"| {b['band']} | {b['crs']} | {_fmt(b['nominal_scale_m'], 1)} |" for b in s2["bands"]]
    L += ["", "Image counts per window (raw / with linked Cloud Score+):", "",
          "| basin | year | bare | peak |", "|---|---|---|---|"]
    for basin in config.BASINS:
        for year in config.CANDIDATE_YEARS:
            c = [s2["counts"].get(f"{basin}|{year}|{w}", {}) for w in config.SEASONS]
            L.append(f"| {basin} | {year} | " + " | ".join(
                f"{x.get('n_images', 0)} / {x.get('n_with_cs_plus', 0)}" for x in c) + " |")
    if specs.get("composite_stats"):
        L += ["", f"Median-composite reflectance stats (scaled ×{config.REFLECTANCE_SCALE}, "
              f"Cloud Score+ ≥ {config.CS_THRESHOLD}, cropland only, 100 m, year "
              f"{yrs['primary_s2_year']}):", "", "| basin | window | band | min | mean | max |",
              "|---|---|---|---|---|---|"]
        for key, st in specs["composite_stats"].items():
            basin, win = key.split("|")
            for b in config.OPTICAL_BANDS:
                L.append(f"| {basin} | {win} | {b} | {_fmt(st.get(b + '_min'))} | "
                         f"{_fmt(st.get(b + '_mean'))} | {_fmt(st.get(b + '_max'))} |")

    L += ["", "## GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED", "",
          f"- Dates over Syrdarya box: {cs['first_date']} → {cs['last_date']}",
          f"- Bands: {[b['band'] for b in cs['bands']]} — `cs_cdf` present: **{cs['has_cs_cdf']}**",
          f"- Threshold used: cs_cdf ≥ {config.CS_THRESHOLD}", ""]

    L += ["## ESA/WorldCover/v200", "", f"- Image: `{wc['id']}`",
          f"- Bands: {[b['band'] for b in wc['bands']]}, scale "
          f"{_fmt(wc['bands'][0]['nominal_scale_m'], 1)} m",
          f"- Cropland class used: {config.CROPLAND_CLASS}", "",
          "| basin | cropland fraction (100 m) |", "|---|---|"]
    L += [f"| {b} | {_fmt(f, 3)} |" for b, f in wc["cropland_fraction"].items()]

    L += ["", f"## {config.SALINITY}", "",
          "Ivushkin et al. (2019), *Global mapping of soil salinity change*, "
          "Remote Sensing of Environment 231:111260.", "",
          f"- Asset type: {sal['asset_type']}; collection size: {sal['collection_size']}",
          f"- Images: " + ", ".join(f"`{im['id']}` ({im.get('date') or im.get('year')})"
                                    for im in sal["images"]),
          f"- Selected: `{sal['selected_image_id']}`, band `{sal['band']}`",
          f"- Band types: `{json.dumps(sal['band_specs']['types'])}`",
          f"- Native scale: {_fmt(sal['band_specs']['bands'][0]['nominal_scale_m'], 1)} m, "
          f"CRS {sal['band_specs']['bands'][0]['crs']}",
          f"- Target type decided from the data: **{sal['target_kind']}**"
          + (f", class values {sal.get('class_values')}" if sal.get("class_values") else ""),
          ]
    if sal.get("band_note"):
        L.append(f"- Note: {sal['band_note']}")
    L += ["", "| basin | valid px | total px | coverage | valid ∩ cropland px | min | mean | max | histogram |",
          "|---|---|---|---|---|---|---|---|---|"]
    for basin, d in sal["per_basin"].items():
        st = d.get("stats") or {}
        b = sal["band"]
        L.append(f"| {basin} | {d['valid_px']} | {d['total_px']} | {_fmt(d['coverage_fraction'], 3)} | "
                 f"{d['valid_and_cropland_px']} | {_fmt(st.get(b + '_min'))} | {_fmt(st.get(b + '_mean'))} | "
                 f"{_fmt(st.get(b + '_max'))} | `{json.dumps(d.get('hist'))}` |")
    L += ["", "All coverage numbers are pixel counts on the label's own grid (its CRS and "
          "native scale), without `bestEffort`, so they are exact."]

    hw = specs.get("hwsd", {})
    L += ["", f"## {config.HWSD_SMU} (context only)", "",
          f"- {hw.get('usage')}",
          f"- Bands: {[b['band'] for b in hw.get('bands', [])] or hw.get('error')}"]
    L += ["", "## Local rasters in data/raw/", ""]
    L += ([f"- `{r['file']}`: {json.dumps({k: v for k, v in r.items() if k != 'file'})}"
           for r in specs["local_rasters"]] or ["- none found (no user-supplied GeoTIFF)"])
    if specs.get("warnings"):
        L += ["", "## Warnings", ""] + [f"- {w}" for w in specs["warnings"]]
    out = paths.reports / "DATASET_AUDIT.md"
    out.write_text("\n".join(L) + "\n")
    return out


def composite_stats(ee, year: int) -> dict:
    from . import gee_pipeline as gp
    out = {}
    for basin, bbox in config.BASINS.items():
        region = _rect(ee, bbox)
        for win in config.SEASONS:
            comp = gp.window_composite(ee, region, year, win).updateMask(gp.cropland_mask(ee))
            out[f"{basin}|{win}"] = comp.reduceRegion(
                ee.Reducer.minMax().combine(ee.Reducer.mean(), "", True),
                region, scale=100, maxPixels=1e9, bestEffort=True)
    return get_info(ee.Dictionary(out), "composite stats")


def run(paths: Paths | None = None) -> dict:
    paths = (paths or Paths()).ensure()
    specs: dict = {"generated": dt.datetime.now().isoformat(timespec="seconds")}
    try:
        ee = init_ee()
        print("[preflight] Earth Engine initialised")
        print("[preflight] inspecting Cloud Score+ ...");  specs["cloud_score_plus"] = inspect_cloud_score(ee)
        print("[preflight] inspecting Sentinel-2 ...");    specs["s2"] = inspect_s2(ee)
        print("[preflight] inspecting WorldCover ...");    specs["worldcover"] = inspect_worldcover(ee)
        print("[preflight] inspecting salinity ...");      specs["salinity"] = inspect_salinity(ee)
        print("[preflight] inspecting HWSD (context) ..."); specs["hwsd"] = inspect_hwsd(ee)
        specs["local_rasters"] = inspect_local_rasters(paths)
        specs["years"] = choose_years(specs["s2"], specs["salinity"]["selected_year"])
        print("[preflight] composite reflectance stats ...")
        specs["composite_stats"] = composite_stats(ee, specs["years"]["primary_s2_year"])
    except PreflightBlocked as blk:
        specs.update(status="BLOCKED", blocked={"cause": blk.cause, "commands": blk.commands})
        write_audit(specs, paths)
        if paths.specs.exists():
            paths.specs.unlink()      # never leave stale specs behind a blocked run
        raise

    warnings = []
    for basin, d in specs["salinity"]["per_basin"].items():
        if d["coverage_fraction"] < 0.2 or (d["valid_and_cropland_px"] or 0) < 50:
            warnings.append(f"Low salinity-label coverage in {basin}: coverage "
                            f"{d['coverage_fraction']:.3f}, valid∩cropland px "
                            f"{d['valid_and_cropland_px']}. Consider moving the box in config.BASINS.")
    if specs["years"]["sensitivity_year"] is None:
        warnings.append("No usable recent sensitivity year; the sensitivity check will be skipped.")
    specs["warnings"] = warnings
    for w in warnings:
        config.log_fallback(paths, "preflight", w)
    specs["status"] = "OK"
    paths.specs.write_text(json.dumps(specs, indent=2, default=str))
    audit = write_audit(specs, paths)
    y = specs["years"]
    print(f"[preflight] OK. target={specs['salinity']['target_kind']} label_year="
          f"{y['salinity_reference_year']} primary_s2_year={y['primary_s2_year']} "
          f"sensitivity_year={y['sensitivity_year']}")
    print(f"[preflight] specs -> {paths.specs}\n[preflight] audit -> {audit}")
    return specs


def load_specs(paths: Paths) -> dict:
    if not paths.specs.exists():
        raise PreflightBlocked("No preflight specs found (preflight has not succeeded yet)",
                               ["python run_all.py --mode preflight"])
    return json.loads(paths.specs.read_text())
