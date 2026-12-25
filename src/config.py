"""Central configuration for SoilWatch UZ.

Every tunable constant lives here so that methodological choices are visible
in one place. Nothing in this file is a result: it only describes *how* the
pipeline runs.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Google Cloud / Earth Engine
# ---------------------------------------------------------------------------
GCP_PROJECT_PLACEHOLDER = "<YOUR_GCP_PROJECT_ID>"


class ConfigError(RuntimeError):
    """Raised when configuration needs human action (e.g. a missing project id)."""


def get_project_id() -> str:
    """Return the GCP project id from the GCP_PROJECT_ID env var.

    Fails clearly when the variable is unset or still the placeholder.
    """
    pid = os.environ.get("GCP_PROJECT_ID", GCP_PROJECT_PLACEHOLDER).strip()
    if not pid or pid == GCP_PROJECT_PLACEHOLDER or pid.startswith("<"):
        raise ConfigError(
            "GCP_PROJECT_ID is not set (still the placeholder "
            f"{GCP_PROJECT_PLACEHOLDER!r}).\n"
            "  Fix: export GCP_PROJECT_ID=<your-cloud-project-id>\n"
            "  The project must be registered for Earth Engine at "
            "https://code.earthengine.google.com/register"
        )
    return pid


# ---------------------------------------------------------------------------
# Datasets (Earth Engine asset ids)
# ---------------------------------------------------------------------------
S2_SR = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_SCORE_PLUS = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
CS_BAND = "cs_cdf"
WORLDCOVER = "ESA/WorldCover/v200"
WORLDCOVER_BAND = "Map"
CROPLAND_CLASS = 40
SALINITY = "projects/sat-io/open-datasets/global_soil_salinity"
HWSD_SMU = "projects/sat-io/open-datasets/FAO/HWSD_V2_SMU"  # metadata context only

# ---------------------------------------------------------------------------
# Study areas: [west, south, east, north] in EPSG:4326 degrees
# ---------------------------------------------------------------------------
BASINS: dict[str, list[float]] = {
    "syrdarya": [68.40, 40.35, 68.90, 40.70],   # training + spatial block CV
    "khorezm": [60.40, 41.35, 60.85, 41.70],    # zero-shot cross-basin holdout
    "samarkand": [66.75, 39.55, 67.20, 39.90],  # low-salinity negative control
}
TRAIN_BASIN = "syrdarya"
TRANSFER_PAIRS = [("syrdarya", "khorezm"), ("khorezm", "syrdarya")]
CONTROL_BASIN = "samarkand"

# ---------------------------------------------------------------------------
# Seasonal windows (month-day, applied to a chosen year)
# ---------------------------------------------------------------------------
WINDOWS: dict[str, tuple[str, str]] = {
    "bare": ("03-01", "04-25"),   # bare-soil window
    "peak": ("07-01", "08-31"),   # peak-canopy window
}
CANDIDATE_YEARS = list(range(2017, _dt.date.today().year + 1))
SENSITIVITY_YEARS_WANTED = [2024, 2025, 2026]
MIN_IMAGES_PER_WINDOW = 3   # images per basin per window for a year to be "usable"

# ---------------------------------------------------------------------------
# Processing constants
# ---------------------------------------------------------------------------
SEED = 42
CS_THRESHOLD = 0.60
REFLECTANCE_SCALE = 0.0001
OPTICAL_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
EXPORT_SCALE_M = 20          # native SWIR resolution
BLOCK_SIZE_DEG = 0.05        # ~5 km spatial blocks
N_SPLITS = 5
SAVI_L = 0.5

RAW_FEATURE_BANDS = ["B4", "B8", "B11", "B12"]
INDEX_NAMES = ["NDVI", "SAVI", "NDSI_SWIR", "SI1", "SI2", "SI3", "SI4", "VSSI"]
SWIR_FEATURES = {"B11", "B12", "NDSI_SWIR"}
SEASONS = ["bare", "peak"]

# Restrict sampling to Uzbek territory. The Syrdarya box crosses the Kazakhstan border:
# before this was added, 562/3000 (18.7%) of its points fell in Kazakhstan.
COUNTRY_ASSET = "USDOS/LSIB_SIMPLE/2017"
COUNTRY_NAME = "Uzbekistan"
CLIP_TO_COUNTRY = True

PILOT_POINTS_PER_BASIN = 100
FULL_POINTS_PER_BASIN = 3000


def window_dates(year: int, window: str) -> tuple[str, str]:
    """Return ISO start (inclusive) and end (exclusive) dates of a window."""
    start_md, end_md = WINDOWS[window]
    end = _dt.date.fromisoformat(f"{year}-{end_md}") + _dt.timedelta(days=1)
    return f"{year}-{start_md}", end.isoformat()


def feature_columns() -> list[str]:
    """All model features, in a fixed order: bare_* then peak_*."""
    per_season = RAW_FEATURE_BANDS + INDEX_NAMES
    return [f"{s}_{f}" for s in SEASONS for f in per_season]


def feature_sets() -> dict[str, list[str]]:
    """The four ablation feature sets (hypotheses H1 and H2)."""
    full = feature_columns()
    return {
        "Visible+NIR Only": [c for c in full if c.split("_", 1)[1] not in SWIR_FEATURES],
        "Bare-Soil Window Only": [c for c in full if c.startswith("bare_")],
        "Peak-Canopy Window Only": [c for c in full if c.startswith("peak_")],
        "Dual-Window + SWIR (Full)": full,
    }


# ---------------------------------------------------------------------------
# Reader-facing definitions (dashboard + map)
# ---------------------------------------------------------------------------
# Names and ECe ranges: Ivushkin et al. (2019), Table 1. The map stores codes 0-4;
# they are matched to the paper's five classes in order.
SALINITY_CLASSES: dict[int, dict[str, str]] = {
    0: {"name": "Non-saline", "ec": "<2", "plain": "Salt has little or no effect on most crops."},
    1: {"name": "Slightly saline", "ec": "2–4", "plain": "Salt-sensitive crops may yield less."},
    2: {"name": "Moderately saline", "ec": "4–8", "plain": "Many crops yield less."},
    3: {"name": "Highly saline", "ec": "8–16", "plain": "Only salt-tolerant crops yield well."},
    4: {"name": "Extremely saline", "ec": ">16", "plain": "Only a few very salt-tolerant crops grow."},
}
GLOSSARY: dict[str, str] = {
    "macro F1": "A score from 0 to 1 for how well the model finds each class. Every class counts equally, so a "
                "model cannot score well by ignoring rare ones.",
    "ECe": "Electrical conductivity of water extracted from saturated soil, in decisiemens per metre (dS/m). "
           "Higher means saltier.",
    "SWIR": "Shortwave infrared: light just beyond what we can see. It responds to soil moisture and minerals. "
            "Sentinel-2 measures it in bands B11 and B12.",
    "NDSI_SWIR": "An index that compares the two shortwave-infrared bands: (B11 − B12) ÷ (B11 + B12).",
    "bare-soil window": "1 March to 25 April, when most fields are bare and the soil itself is visible.",
    "peak-canopy window": "1 July to 31 August, when crops are fullest and salt stress can show in the plants.",
    "spatial block CV": "A fair test: the area is cut into blocks of about 5 km, and the model is tested only on "
                        "blocks it did not train on. CV means cross-validation.",
    "SHAP": "A method that measures how much each input pushes the model's predictions up or down.",
}

# ---------------------------------------------------------------------------
# Paths (parametrised by root so tests can use a temp dir)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Paths:
    root: Path = PROJECT_ROOT

    @property
    def raw(self) -> Path: return self.root / "data" / "raw"
    @property
    def processed(self) -> Path: return self.root / "data" / "processed"
    @property
    def previews(self) -> Path: return self.processed / "previews"
    @property
    def outputs(self) -> Path: return self.root / "outputs"
    @property
    def figures(self) -> Path: return self.outputs / "figures"
    @property
    def models(self) -> Path: return self.outputs / "models"
    @property
    def reports(self) -> Path: return self.root / "reports"
    @property
    def specs(self) -> Path: return self.processed / "preflight_specs.json"
    @property
    def fallbacks(self) -> Path: return self.outputs / "fallbacks.jsonl"

    def ensure(self) -> "Paths":
        for p in (self.raw, self.processed, self.previews, self.figures,
                  self.models, self.reports):
            p.mkdir(parents=True, exist_ok=True)
        return self


def log_fallback(paths: Paths, stage: str, message: str) -> None:
    """Print a methodological fallback AND persist it for the fact sheet."""
    print(f"[FALLBACK][{stage}] {message}", flush=True)
    paths.outputs.mkdir(parents=True, exist_ok=True)
    with open(paths.fallbacks, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": _dt.datetime.now().isoformat(timespec="seconds"),
                             "stage": stage, "message": message}) + "\n")


def read_fallbacks(paths: Paths) -> list[dict]:
    if not paths.fallbacks.exists():
        return []
    seen, out = set(), []
    for line in paths.fallbacks.read_text().splitlines():
        if line.strip():
            f = json.loads(line)
            if (f["stage"], f["message"]) not in seen:      # re-runs log the same event again
                seen.add((f["stage"], f["message"]))
                out.append(f)
    return out


# ---------------------------------------------------------------------------
# Evaluation constants
# ---------------------------------------------------------------------------
N_BOOTSTRAP = 1000           # cluster-bootstrap resamples for 95% CIs
CI_LEVEL = 0.95
RANDOM_TEST_SIZE = 0.20      # naive split (diagnostic only)
MAX_CLASSES_FOR_CLASSIFICATION = 12
UZBEKISTAN_BBOX = [55.9, 37.1, 73.2, 45.6]   # used only for metadata queries
PROTOCOLS = ["random_split", "block_cv", "transfer_syrdarya_to_khorezm",
             "transfer_khorezm_to_syrdarya"]
