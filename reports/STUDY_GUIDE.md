# STUDY GUIDE — SoilWatch UZ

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

A: Random split 0.329 [95% CI 0.303–0.355] vs spatial block CV 0.247 [95% CI 0.237–0.342] (RandomForest, Full features). H3 verdict: partially supported.

**Q3. Does the model transfer to a new basin?**

A: Syrdarya→Khorezm 0.217 [95% CI 0.198–0.239]; Khorezm→Syrdarya 0.184 [95% CI 0.173–0.260].

**Q4. Did SWIR bands help (H1)?**

A: Visible+NIR only: 0.248 [95% CI 0.239–0.341]; Full: 0.247 [95% CI 0.237–0.342]. Verdict: not supported (paired difference {"diff": -0.0014410030618818293, "ci_low": -0.009143745959935194, "ci_high": 0.006542208855891157, "p_bootstrap": 0.76, "n_boot_valid": 1000, "n_groups": 63, "wilcoxon_folds_p": 0.625, "wilcoxon_note": "5 folds: very low power, supplementary only"}).

**Q5. Why two seasons (H2)?**

A: Bare-soil only 0.245 [95% CI 0.236–0.335], peak-canopy only 0.236 [95% CI 0.226–0.328], both 0.247 [95% CI 0.237–0.342]. Verdict: partially supported.

**Q6. The salinity map is from before Sentinel-2. Isn't that a problem?**

A: Yes. The sensitivity run re-extracts the same points with recent imagery: 0.247 vs 0.242 (macro_f1).

**Q7. Which features mattered most?**

A: SHAP TreeExplainer on RandomForest: top features ['bare_NDSI_SWIR', 'bare_B11', 'bare_SAVI', 'peak_VSSI', 'peak_SI4']; share by window {'bare': 0.15095727658249689, 'peak': 0.13217538085207584}.

**Q8. Where does the model fail?**

A: See figure 06 and `outputs/error_analysis_medians.csv`: median spectral values of correct, over-predicted and under-predicted points. Medians: [{"protocol": "block_cv", "error": "correct", "bare_SI1": 0.1883, "bare_NDVI": 0.1694, "bare_NDSI_SWIR": 0.1007, "bare_B11": 0.2394, "peak_NDVI": 0.4255, "peak_SI3": 0.1058}, {"protocol": "block_cv", "error": "over", "bare_SI1": 0.2139, "bare_NDVI": 0.2239, "bare_NDSI_SWIR": 0.0858, "bare_B11": 0.2723, "peak_NDVI": 0.1913, "peak_SI3": 0.1595}, {"protocol": "block_cv", "error": "under", "bare_SI1": 0.1908, "bare_NDVI": 0.175, "bare_NDSI_SWIR": 0.0962, "bare_B11": 0.2437, "peak_NDVI": 0.4092, "peak_SI3": 0.1064}, {"protocol": "transfer_syrdarya_to_khorezm", "error": "correct", "bare_SI1": 0.2077, "bare_NDVI": 0.1355, "bare_NDSI_SWIR": 0.0859, "bare_B11": 0.2409, "peak_NDVI": 0.3738, "peak_SI3": 0.1011}] …

**Q9. Why did you sample at 20 m when the label is much coarser?**

A: 20 m is the native resolution of the SWIR bands. The label is read from the coarse pixel that contains each point. That mismatch is a stated limitation; block CV stops near-duplicate points from leaking between training and testing.

**Q10. Could clouds or non-farm land explain the results?**

A: Clouds are removed with Cloud Score+ (cs_cdf ≥ 0.60) before compositing and only WorldCover cropland (class 40) is used. Any data dropped by checks is logged in the fact sheet's fallback list.

## 6. What you must write yourself

The abstract, interpretation, discussion, conclusions and poster text. Use the numbers in `RESULTS_FACT_SHEET.md`; do not copy text from this guide into your report as your own words.
