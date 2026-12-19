# AI USAGE LOG — SaltWatch UZ

Assistant: Claude Code (Anthropic, model Claude Opus 5.5). The student supplied the full project
specification (research questions, datasets, study boxes, windows, indices, protocols, hypotheses).

## Chronological log

**2026-12-19 (session 1, earlier)**
- Created `.venv` (Python 3.13), installed earthengine-api, geemap, numpy, pandas, scipy,
  scikit-learn, xgboost, shap, matplotlib, seaborn, folium, rasterio, pytest, joblib; pinned
  versions in `requirements.txt` and the full lock in `requirements-lock.txt`.
- Wrote `src/config.py` and `src/indices.py`.

**2026-12-19 (session 2)**
- Checked the machine: no Earth Engine credentials (`~/.config/earthengine` absent), no
  `GCP_PROJECT_ID`, no gcloud. Real-data stages therefore cannot run yet.
- Wrote `src/preflight.py` (live dataset inspection, audit report, clean BLOCKED handling),
  `src/gee_pipeline.py` (Cloud Score+ masking, scaling before indices, dual-window stack,
  tiled sampling with retry/backoff/tile splitting, previews), `src/data_checks.py`,
  `src/train_eval.py` (3 protocols, 4-way ablation, cluster bootstrap CIs, paired tests,
  fixed hypothesis rules, temporal sensitivity), `src/explain_and_viz.py` (figures 01–06,
  SHAP with a logged permutation-importance fallback, folium map), `src/reporting.py`, `run_all.py`.
- Wrote `tests/` (30 tests). All passed on the first run.
- Issues found and fixed:
  - scikit-learn FutureWarning (default `average` of `precision_recall_fscore_support` changes in
    1.12): now passes `average=None` explicitly.
  - Figure 03 listed feature sets alphabetically; now in hypothesis order.
  - Figure 01 overview panel was tiny and the Samarkand label overlapped the Syrdarya box.
  - Salinity coverage counts used different pixel grids (could give coverage > 1); all now use
    the label's own CRS and scale.
  - DATASET_AUDIT claimed "queried live" even on a blocked run; wording fixed.
- Ran `python run_all.py --mode preflight` and `--mode pilot`: both stop with exit code 2 and the
  exact commands to authenticate. **No real data has been downloaded and no real results exist.**
- Not done by the AI: pilot and full runs with real data (blocked on authentication).

**2026-12-19 (session 3: connecting real data)**
- Signed the user's Google account in to Earth Engine (`earthengine authenticate`, the user
  approved the sign-in in their browser). Enabled the Earth Engine API on project `saltwatch-uz`
  and, at the user's request, filled in the noncommercial (Community tier, no billing)
  registration form in their browser, using the school name the user gave.
- Bug: preflight timed out (>15 min) because it sent 60 separate image-count queries. Fixed by
  fetching acquisition dates once per basin and counting locally (now ~1 min, same counts).
- Bug: the salinity collection stores each year as 15 spatial tiles; the code read only one tile
  (outside Uzbekistan), so coverage was 0 in all basins. Fixed by mosaicking all tiles of the
  chosen year and counting on the native 250 m grid. The three bogus "low coverage" warnings were
  deleted from the fallback log because they came from this bug, not from the data.
- Ran pilot (100 points/basin) and full (3000 points/basin) with real data: both exit 0.
- Added a chance baseline (random guesses in the training class proportions) to every protocol,
  because macro-F1 values near 0.3 cannot be judged without one. It is never chosen as the best
  model and changed no other result.
- Figure 01 panel titles were cut off; shortened.

**2026-12-19 (session 4: visuals, and a real border error)**
- Fetched Uzbekistan's country border (USDOS LSIB 2017) and 14 regions (FAO GAUL 2025; the 2015
  version is deprecated) from Earth Engine into `data/boundaries/`.
- Redesigned figure 01 (Uzbekistan map with regions, labelled study boxes, scale bar, composites
  grid), applied one validated colour-blind-safe palette to all figures, and drew the chance
  baseline as a dashed reference line in figure 02.
- Rebuilt the interactive map: satellite basemap, everything outside Uzbekistan dimmed, panning
  limited to the country, region borders with names, results side panel, legends, click popups.
  Bugs: overlay script ran before the map existed (blank map) — deferred to page load; CartoDB
  tiles now need an API key — switched to Esri light grey; 5 regions were GeometryCollections —
  converted to MultiPolygons.
- Added `outputs/dashboard.html` (results, comparisons with chance, hypotheses, map, tables,
  figures, limitations) generated from `metrics_summary.json`.
- **Found a real data error while checking the map: 562 of 3000 Syrdarya points (18.7%) were in
  Kazakhstan**, because the study box crosses the border (only 84.1% of it is in Uzbekistan).
  Sampling is now clipped to Uzbekistan, `data_checks` fails if >1% of points are outside the
  country, and a test covers it. The full run was repeated. **Results changed:** H1 went from
  "supported" to "not supported", H2 from "supported" to "partially supported"; all models are now
  at or below the chance baseline. The earlier numbers in git history are invalid.

Synthetic data appears only inside `tests/` and is never written to `outputs/` or `reports/`
of the project.

## What YOU must write yourself

- [ ] Abstract
- [ ] Research question and hypotheses in your own words (why H1–H3 matter)
- [ ] Interpretation of every result (why SWIR did or did not help, why transfer drops or not)
- [ ] Discussion of limitations and what you would do next (e.g., field EC sampling)
- [ ] Conclusions and final report prose
- [ ] Poster text and the conclusions section of the poster
- [ ] Check each citation against its DOI
- [ ] Teacher / mentor sign-off, and the RSEF AI-disclosure form if one is required
