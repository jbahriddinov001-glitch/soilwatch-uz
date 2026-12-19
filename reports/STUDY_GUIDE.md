# STUDY GUIDE — SaltWatch UZ

A plain-English walkthrough so you can explain every part of the project yourself. Numbers in the Q&A are pulled from the latest run; if a number says 'not computed yet', the real-data pipeline has not finished.

## 1. What the project asks

Can Sentinel-2 imagery from two seasons (bare soil in spring, full canopy in summer) predict the soil-salinity class shown on a published global salinity map, in irrigated cropland of Uzbekistan — and does a model trained in one basin still work in another?

## 2. Files, one by one

- `src/config.py` — every setting: boxes, dates, seed 42, Cloud Score+ threshold 0.60, 20 m scale, 0.05° blocks.
- `src/preflight.py` — logs into Earth Engine and reads the real properties of each dataset (dates, bands, pixel size, coverage). Writes `reports/DATASET_AUDIT.md`. Decides whether the labels are classes or continuous numbers, and which Sentinel-2 years to use.
- `src/gee_pipeline.py` — builds cloud-free median composites, computes the indices, keeps cropland only and samples random points with their label.
- `src/indices.py` — the same formulas in NumPy, used by the tests to prove the maths is right.
- `src/data_checks.py` — removes broken rows (NaN, duplicates, reflectance outside 0–1), assigns each point to a ~5 km block, and stops if the data cannot support the experiment.
- `src/train_eval.py` — trains Logistic Regression / Random Forest / XGBoost, runs the three validation protocols and the four feature sets, computes confidence intervals and the H1–H3 verdicts.
- `src/explain_and_viz.py` — figures 01–06, SHAP importance and the interactive map.
- `src/reporting.py` — writes the fact sheet and this guide from the saved numbers.
- `run_all.py` — runs the stages in order (`--mode preflight|pilot|full`).
- `tests/` — checks formulas, block separation and an end-to-end run on fake data (tests only).

## 3. Key formulas (reflectance = DN × 0.0001, scaled FIRST)

- NDVI = (B8 − B4) / (B8 + B4)
- SAVI = 1.5 × (B8 − B4) / (B8 + B4 + 0.5). The 0.5 only makes sense for reflectance in 0–1; on raw DN (0–10000) it would vanish, which is why scaling happens before indices.
- NDSI_SWIR = (B11 − B12) / (B11 + B12)
- SI1 = √(B3² + B4²), SI2 = √(B3·B4), SI3 = √(B2·B4), SI4 = B4·B8 / B3
- VSSI = 2·B3 − 5·(B4 + B8)
- Pixels with any band ≤ 0 or a zero denominator are masked, never filled.

## 4. Validation choices

- **Random 80/20 split**: neighbouring pixels are nearly identical, so test points have a 'twin' in training. This inflates scores. It is shown only to demonstrate that problem.
- **Spatial block CV**: the map is cut into ~5 km squares; a whole square is either in training or in testing, never both. This is the honest within-basin estimate.
- **Cross-basin transfer**: train in one basin, test in a basin the model never saw.
- **Confidence intervals**: whole blocks are resampled 1000 times (cluster bootstrap), because points inside one block are not independent.

## 5. Ten tough judge questions

**Q1. Your labels come from a global map, not from soil samples. What are you actually measuring?**

A: Agreement between Sentinel-2 features and the Ivushkin et al. (2019) salinity map. It is not accuracy against measured EC. The fact sheet lists this as a limitation.

**Q2. How much did the random split inflate your score?**

A: Random split (not computed yet — run the pipeline) vs spatial block CV (not computed yet — run the pipeline) ((best model not chosen yet), Full features). H3 verdict: not computed yet.

**Q3. Does the model transfer to a new basin?**

A: Syrdarya→Khorezm (not computed yet — run the pipeline); Khorezm→Syrdarya (not computed yet — run the pipeline).

**Q4. Did SWIR bands help (H1)?**

A: Visible+NIR only: (not computed yet — run the pipeline); Full: (not computed yet — run the pipeline). Verdict: not computed yet (paired difference {}).

**Q5. Why two seasons (H2)?**

A: Bare-soil only (not computed yet — run the pipeline), peak-canopy only (not computed yet — run the pipeline), both (not computed yet — run the pipeline). Verdict: not computed yet.

**Q6. The salinity map is from before Sentinel-2. Isn't that a problem?**

A: Yes. The sensitivity run re-extracts the same points with recent imagery: (not computed yet).

**Q7. Which features mattered most?**

A: SHAP on (best model not chosen yet): top features (not computed yet); share by window (not computed yet).

**Q8. Where does the model fail?**

A: See figure 06 and `outputs/error_analysis_medians.csv`: median spectral values of correct, over-predicted and under-predicted points. (not computed yet)

**Q9. Why did you sample at 20 m when the label is much coarser?**

A: 20 m is the native resolution of the SWIR bands. The label is read from the coarse pixel that contains each point. That mismatch is a stated limitation; block CV stops near-duplicate points from leaking between training and testing.

**Q10. Could clouds or non-farm land explain the results?**

A: Clouds are removed with Cloud Score+ (cs_cdf ≥ 0.60) before compositing and only WorldCover cropland (class 40) is used. Any data dropped by checks is logged in the fact sheet's fallback list.

## 6. What you must write yourself

The abstract, interpretation, discussion, conclusions and poster text. Use the numbers in `RESULTS_FACT_SHEET.md`; do not copy text from this guide into your report as your own words.
