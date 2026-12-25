# SoilWatch UZ

Multi-seasonal Sentinel-2 soil-salinity classification and cross-basin transferability in
irrigated farmland of Uzbekistan (Syrdarya, Khorezm, Samarkand). RSEF 2027, Earth and
Environmental Sciences.

Labels come from the global soil salinity map of Ivushkin et al. (2019), not from field EC
samples. See `reports/RESULTS_FACT_SHEET.md` for the limitations.

## Setup (from a clean checkout)

```bash
cd soilwatch-uz
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # exact transitive lock: requirements-lock.txt
earthengine authenticate                 # or: earthengine authenticate --auth_mode=notebook
export GCP_PROJECT_ID=saltwatch-uz      # registered for noncommercial use (Community tier)
```

## Run

```bash
pytest -v                                 # unit + smoke tests (synthetic data, no Earth Engine)
python run_all.py --mode preflight        # inspect datasets live -> reports/DATASET_AUDIT.md
python run_all.py --mode pilot            # 100 points/basin end to end
python run_all.py --mode full             # 3000 points/basin end to end
python run_all.py --mode full --reuse-samples   # re-run ML/plots without re-sampling
python run_all.py --mode viz              # redraw figures, map, dashboard (no retraining)
python run_all.py --mode reports          # rebuild fact sheet + study guide from outputs
```

Exit codes: `0` success, `2` blocked (needs you: auth, project, dataset access), `1` error.

## Outputs

| path | what |
|---|---|
| **`outputs/dashboard.html`** | **start here: interactive map, basins and change over time, plus the model audit** |
| `reports/DATASET_AUDIT.md` | live dataset specs, coverage, temporal pairing |
| `outputs/metrics_summary.json` | every metric, CI, paired test, hypothesis verdict |
| `outputs/ablation_table.csv` | feature set × model × protocol table |
| `outputs/figures/01..06_*.png` | 300-DPI figures |
| `outputs/soilwatch_map.html` | interactive map (open in a browser) |
| `outputs/models/*.joblib` | best model trained on Syrdarya / Khorezm |
| `reports/RESULTS_FACT_SHEET.md` | numbers + hypothesis outcomes + citations |
| `reports/STUDY_GUIDE.md` | walkthrough + judge Q&A |
| `reports/AI_USAGE_LOG.md` | what the AI assistant did |

All settings live in `src/config.py`. Methodological fallbacks are printed as `[FALLBACK]`
and collected in the fact sheet.

The map's basemaps and Leaflet library load from the internet when it is opened; Earth Engine
tile layers in it expire after some hours (re-run to refresh).

Sampling is restricted to Uzbek territory (`CLIP_TO_COUNTRY` in `src/config.py`): 15.9% of the
Syrdarya box lies in Kazakhstan. Borders (`data/boundaries/`) come from USDOS LSIB 2017 and
FAO GAUL 2025 via Earth Engine.
