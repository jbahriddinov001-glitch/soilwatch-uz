"""Write RESULTS_FACT_SHEET.md and STUDY_GUIDE.md from the saved outputs.

Every number is read from outputs/metrics_summary.json and
outputs/ablation_table.csv. When those files do not exist, the reports say so
plainly instead of showing numbers.
"""
from __future__ import annotations

import json

import pandas as pd

from . import config
from .config import Paths

CITATIONS_APA = [
    "Drusch, M., Del Bello, U., Carlier, S., Colin, O., Fernandez, V., Gascon, F., Hoersch, B., "
    "Isola, C., Laberinti, P., Martimort, P., Meygret, A., Spoto, F., Sy, O., Marchese, F., & "
    "Bargellini, P. (2012). Sentinel-2: ESA's optical high-resolution mission for GMES operational "
    "services. *Remote Sensing of Environment, 120*, 25–36. https://doi.org/10.1016/j.rse.2011.11.026",
    "Pasquarella, V. J., Brown, C. F., Czerwinski, W., & Rucklidge, W. J. (2023). Comprehensive "
    "quality assessment of optical satellite imagery using weakly supervised video learning. "
    "*Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) "
    "Workshops*. (Cloud Score+)",
    "Zanaga, D., Van De Kerchove, R., Daems, D., De Keersmaecker, W., Brockmann, C., Kirches, G., "
    "Wevers, J., Cartus, O., Santoro, M., Fritz, S., Lesiv, M., Herold, M., Tsendbazar, N.-E., Xu, P., "
    "Ramoino, F., & Arino, O. (2022). *ESA WorldCover 10 m 2021 v200* [Data set]. Zenodo. "
    "https://doi.org/10.5281/zenodo.7254221",
    "Ivushkin, K., Bartholomeus, H., Bregt, A. K., Pulatov, A., Kempen, B., & de Sousa, L. (2019). "
    "Global mapping of soil salinity change. *Remote Sensing of Environment, 231*, 111260. "
    "https://doi.org/10.1016/j.rse.2019.111260",
    "Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., & Moore, R. (2017). Google "
    "Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment, "
    "202*, 18–27. https://doi.org/10.1016/j.rse.2017.06.031",
    "Huete, A. R. (1988). A soil-adjusted vegetation index (SAVI). *Remote Sensing of Environment, "
    "25*(3), 295–309. https://doi.org/10.1016/0034-4257(88)90106-X",
    "FAO & IIASA. (2023). *Harmonized World Soil Database version 2.0*. Rome and Laxenburg. "
    "https://doi.org/10.4060/cc3823en (metadata context only; not used as labels)",
]
BIBTEX = r"""@article{drusch2012sentinel2,
  author  = {Drusch, M. and Del Bello, U. and Carlier, S. and Colin, O. and Fernandez, V. and Gascon, F. and Hoersch, B. and Isola, C. and Laberinti, P. and Martimort, P. and Meygret, A. and Spoto, F. and Sy, O. and Marchese, F. and Bargellini, P.},
  title   = {Sentinel-2: {ESA}'s Optical High-Resolution Mission for {GMES} Operational Services},
  journal = {Remote Sensing of Environment}, volume = {120}, pages = {25--36}, year = {2012},
  doi     = {10.1016/j.rse.2011.11.026}}
@inproceedings{pasquarella2023cloudscore,
  author    = {Pasquarella, Valerie J. and Brown, Christopher F. and Czerwinski, Wanda and Rucklidge, William J.},
  title     = {Comprehensive Quality Assessment of Optical Satellite Imagery Using Weakly Supervised Video Learning},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
  year      = {2023}}
@misc{zanaga2022worldcover,
  author = {Zanaga, D. and Van De Kerchove, R. and Daems, D. and De Keersmaecker, W. and Brockmann, C. and Kirches, G. and Wevers, J. and Cartus, O. and Santoro, M. and Fritz, S. and Lesiv, M. and Herold, M. and Tsendbazar, N.-E. and Xu, P. and Ramoino, F. and Arino, O.},
  title  = {{ESA} {WorldCover} 10 m 2021 v200}, publisher = {Zenodo}, year = {2022},
  doi    = {10.5281/zenodo.7254221}}
@article{ivushkin2019salinity,
  author  = {Ivushkin, Konstantin and Bartholomeus, Harm and Bregt, Arnold K. and Pulatov, Alim and Kempen, Bas and de Sousa, Luis},
  title   = {Global mapping of soil salinity change},
  journal = {Remote Sensing of Environment}, volume = {231}, pages = {111260}, year = {2019},
  doi     = {10.1016/j.rse.2019.111260}}
@article{gorelick2017gee,
  author  = {Gorelick, Noel and Hancher, Matt and Dixon, Mike and Ilyushchenko, Simon and Thau, David and Moore, Rebecca},
  title   = {Google Earth Engine: Planetary-scale geospatial analysis for everyone},
  journal = {Remote Sensing of Environment}, volume = {202}, pages = {18--27}, year = {2017},
  doi     = {10.1016/j.rse.2017.06.031}}
@article{huete1988savi,
  author  = {Huete, A. R.}, title = {A soil-adjusted vegetation index ({SAVI})},
  journal = {Remote Sensing of Environment}, volume = {25}, number = {3}, pages = {295--309}, year = {1988},
  doi     = {10.1016/0034-4257(88)90106-X}}"""


def _load(paths: Paths):
    mfile, tfile = paths.outputs / "metrics_summary.json", paths.outputs / "ablation_table.csv"
    if not (mfile.exists() and tfile.exists()):
        return None, None
    return json.loads(mfile.read_text()), pd.read_csv(tfile)


def _f(v, nd=3):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "n/a"


def _specs(paths):
    return json.loads(paths.specs.read_text()) if paths.specs.exists() else None


def fact_sheet(paths: Paths) -> str:
    s, t = _load(paths)
    specs = _specs(paths)
    L = ["# RESULTS FACT SHEET — SaltWatch UZ", "",
         "Generated by `src/reporting.py` from `outputs/metrics_summary.json` and "
         "`outputs/ablation_table.csv`. Do not edit numbers by hand: re-run the pipeline.", ""]
    if s is None:
        L += ["## Status: NO RESULTS YET", "",
              "The real-data pipeline has not completed, so **there are no results to report**. "
              "No number on this page may be quoted until this section is replaced by a generated one.", "",
              "See `reports/DATASET_AUDIT.md` for the blocker and the command to run.", ""]
    else:
        pm = s["primary_metric"]
        y = s.get("years") or {}
        L += ["## Run", "",
              f"- Mode: **{s['mode']}**, generated {s['generated']}",
              f"- Task (decided from the reference data): **{s['task']}**, primary metric **{pm}**",
              f"- Labels: `{s.get('label_source')}` (year {y.get('salinity_reference_year')}); "
              f"imagery year {y.get('primary_s2_year')}; gap {y.get('temporal_gap_years')} years",
              f"- Points per basin: {s['n_points_per_basin']}; spatial blocks per basin: {s['blocks_per_basin']}",
              f"- Best model: **{s['best_model']}** ({s['best_model_selection']})",
              f"- Bootstrap resamples: {s['n_bootstrap']} (cluster bootstrap over ~5 km blocks)", ""]
        if s.get("target_distribution"):
            L += ["Reference class counts per basin: `" + json.dumps(s["target_distribution"]) + "`", ""]
        L += ["## Key metrics (Full feature set)", "",
              "| model | random split | block CV | Syr→Khz | Khz→Syr | Samarkand control |",
              "|---|---|---|---|---|---|"]
        full = t[t.feature_set == "Dual-Window + SWIR (Full)"]
        for m, d in full.groupby("model", sort=False):
            d = d.set_index("protocol")
            cell = lambda p: (f"{_f(d.loc[p, pm])} [{_f(d.loc[p, pm + '_ci_low'])}, "
                              f"{_f(d.loc[p, pm + '_ci_high'])}]" if p in d.index else "—")
            L.append(f"| {m} | " + " | ".join(cell(p) for p in (
                "random_split", "block_cv", "transfer_syrdarya_to_khorezm",
                "transfer_khorezm_to_syrdarya", "control_samarkand")) + " |")
        L += ["", f"Cells: {pm} [95% CI]. `ChanceBaseline` guesses classes at random in the "
              "training proportions: any model must beat it to show real skill.", "",
              "## Ablation (best model)", "",
              "| feature set | random split | block CV | Syr→Khz | Khz→Syr |", "|---|---|---|---|---|"]
        b = t[t.model == s["best_model"]]
        for fs, d in b.groupby("feature_set", sort=False):
            d = d.set_index("protocol")
            L.append(f"| {fs} | " + " | ".join(_f(d.loc[p, pm]) if p in d.index else "—" for p in (
                "random_split", "block_cv", "transfer_syrdarya_to_khorezm", "transfer_khorezm_to_syrdarya")) + " |")
        L += ["", "## Hypotheses (verdicts from fixed rules in `src/train_eval.py`)", ""]
        for h, v in s["hypotheses"].items():
            L += [f"### {h}: **{v['verdict']}**", "", f"- Statement: {v['statement']}",
                  f"- Rule: {v['rule']}", f"- Evidence: `{json.dumps(v['evidence'], default=str)}`", ""]
        if s.get("samarkand_control"):
            c = s["samarkand_control"]
            L += ["## Samarkand negative control", "",
                  f"- Reference distribution: `{c['reference_distribution']}`",
                  f"- Predicted distribution: `{c['predicted_distribution']}`"]
            if "over_prediction_rate" in c:
                L += [f"- Over-prediction rate: {_f(c['over_prediction_rate'])} — {c['note']}"]
            L.append("")
        sens = s.get("sensitivity_recent_year")
        L += ["## Temporal sensitivity", ""]
        if sens:
            d = sens["paired_diff_primary_minus_recent"]
            L += [f"Same {sens['n_points']} Syrdarya points, same folds, {sens['model']}: "
                  f"{pm} with {y.get('primary_s2_year')} imagery = {_f(sens['primary_year_metric'])}, "
                  f"with {sens['recent_year']} imagery = {_f(sens['recent_year_metric'])}; "
                  f"difference {_f(d['diff'])} [95% CI {_f(d['ci_low'])}, {_f(d['ci_high'])}].", ""]
        else:
            L += ["Not run (no usable recent year or too few valid points — see fallbacks).", ""]
        ex = s.get("explainability")
        if ex:
            L += ["## Explainability", "", f"- {ex['method']} on {ex['model']}",
                  f"- Top 10: `{json.dumps(ex['top10'])}`",
                  f"- Importance by window: `{json.dumps(ex['importance_by_window'])}`", ""]
    fb = config.read_fallbacks(paths)
    L += ["## Methodological fallbacks (logged automatically)", ""]
    L += [f"- `{f['time']}` [{f['stage']}] {f['message']}" for f in fb] or ["- none"]
    L += ["", "## Limitations (always apply)", "",
          "- **Resolution mismatch:** features are 20 m Sentinel-2 pixels; labels come from a much coarser "
          "global map (native scale: see DATASET_AUDIT.md). Many 20 m points share one label pixel, so "
          "the labels cannot describe field-scale variation.",
          "- **Temporal gap:** the salinity map pre-dates the Sentinel-2 imagery used "
          + (f"({specs['years']['salinity_reference_year']} vs {specs['years']['primary_s2_year']})."
             if specs and specs.get('years') else "(exact years: see DATASET_AUDIT.md)."),
          "- **No field EC samples:** the reference is itself a model output (Ivushkin et al., 2019), so "
          "this project measures agreement with that map, not with measured soil EC.",
          "- **Cropland mask** is ESA WorldCover 2021, applied to imagery from other years.",
          "- **Three boxes** in one country: transfer results describe these basins only.", "",
          "## Citations (APA)", ""] + [f"{i + 1}. {c}" for i, c in enumerate(CITATIONS_APA)]
    L += ["", "Index formulas (SI1–SI4, VSSI, NDSI_SWIR) follow the project specification; check each "
          "against its original source before citing it.", "", "## BibTeX", "", "```bibtex", BIBTEX, "```", ""]
    return "\n".join(L)


def study_guide(paths: Paths) -> str:
    s, t = _load(paths)
    pm = s["primary_metric"] if s else "macro_f1 / r2"

    def val(fs, proto, model=None):
        if t is None:
            return "(not computed yet — run the pipeline)"
        d = t[(t.feature_set == fs) & (t.protocol == proto) & (t.model == (model or s["best_model"]))]
        if d.empty:
            return "(n/a)"
        r = d.iloc[0]
        return f"{_f(r[pm])} [95% CI {_f(r[pm + '_ci_low'])}–{_f(r[pm + '_ci_high'])}]"

    F = "Dual-Window + SWIR (Full)"
    best = s["best_model"] if s else "(best model not chosen yet)"
    hyp = (s or {}).get("hypotheses", {})
    ex = (s or {}).get("explainability") or {}
    err = (s or {}).get("error_analysis_medians")
    L = ["# STUDY GUIDE — SaltWatch UZ", "",
         "A plain-English walkthrough so you can explain every part of the project yourself. "
         "Numbers in the Q&A are pulled from the latest run; if a number says 'not computed yet', "
         "the real-data pipeline has not finished.", "",
         "## 1. What the project asks", "",
         "Can Sentinel-2 imagery from two seasons (bare soil in spring, full canopy in summer) predict "
         "the soil-salinity class shown on a published global salinity map, in irrigated cropland of "
         "Uzbekistan — and does a model trained in one basin still work in another?", "",
         "## 2. Files, one by one", "",
         "- `src/config.py` — every setting: boxes, dates, seed 42, Cloud Score+ threshold 0.60, 20 m scale, 0.05° blocks.",
         "- `src/preflight.py` — logs into Earth Engine and reads the real properties of each dataset "
         "(dates, bands, pixel size, coverage). Writes `reports/DATASET_AUDIT.md`. Decides whether the "
         "labels are classes or continuous numbers, and which Sentinel-2 years to use.",
         "- `src/gee_pipeline.py` — builds cloud-free median composites, computes the indices, keeps "
         "cropland only and samples random points with their label.",
         "- `src/indices.py` — the same formulas in NumPy, used by the tests to prove the maths is right.",
         "- `src/data_checks.py` — removes broken rows (NaN, duplicates, reflectance outside 0–1), assigns "
         "each point to a ~5 km block, and stops if the data cannot support the experiment.",
         "- `src/train_eval.py` — trains Logistic Regression / Random Forest / XGBoost, runs the three "
         "validation protocols and the four feature sets, computes confidence intervals and the H1–H3 verdicts.",
         "- `src/explain_and_viz.py` — figures 01–06, SHAP importance and the interactive map.",
         "- `src/reporting.py` — writes the fact sheet and this guide from the saved numbers.",
         "- `run_all.py` — runs the stages in order (`--mode preflight|pilot|full`).",
         "- `tests/` — checks formulas, block separation and an end-to-end run on fake data (tests only).", "",
         "## 3. Key formulas (reflectance = DN × 0.0001, scaled FIRST)", "",
         "- NDVI = (B8 − B4) / (B8 + B4)",
         "- SAVI = 1.5 × (B8 − B4) / (B8 + B4 + 0.5). The 0.5 only makes sense for reflectance in 0–1; "
         "on raw DN (0–10000) it would vanish, which is why scaling happens before indices.",
         "- NDSI_SWIR = (B11 − B12) / (B11 + B12)",
         "- SI1 = √(B3² + B4²), SI2 = √(B3·B4), SI3 = √(B2·B4), SI4 = B4·B8 / B3",
         "- VSSI = 2·B3 − 5·(B4 + B8)",
         "- Pixels with any band ≤ 0 or a zero denominator are masked, never filled.", "",
         "## 4. Validation choices", "",
         "- **Random 80/20 split**: neighbouring pixels are nearly identical, so test points have a "
         "'twin' in training. This inflates scores. It is shown only to demonstrate that problem.",
         "- **Spatial block CV**: the map is cut into ~5 km squares; a whole square is either in training "
         "or in testing, never both. This is the honest within-basin estimate.",
         "- **Cross-basin transfer**: train in one basin, test in a basin the model never saw.",
         "- **Confidence intervals**: whole blocks are resampled 1000 times (cluster bootstrap), because "
         "points inside one block are not independent.", "",
         "## 5. Ten tough judge questions", ""]
    qa = [
        ("Your labels come from a global map, not from soil samples. What are you actually measuring?",
         "Agreement between Sentinel-2 features and the Ivushkin et al. (2019) salinity map. It is not "
         "accuracy against measured EC. The fact sheet lists this as a limitation."),
        ("How much did the random split inflate your score?",
         f"Random split {val(F, 'random_split')} vs spatial block CV {val(F, 'block_cv')} "
         f"({best}, Full features). H3 verdict: {hyp.get('H3', {}).get('verdict', 'not computed yet')}."),
        ("Does the model transfer to a new basin?",
         f"Syrdarya→Khorezm {val(F, 'transfer_syrdarya_to_khorezm')}; Khorezm→Syrdarya "
         f"{val(F, 'transfer_khorezm_to_syrdarya')}."),
        ("Did SWIR bands help (H1)?",
         f"Visible+NIR only: {val('Visible+NIR Only', 'block_cv')}; Full: {val(F, 'block_cv')}. "
         f"Verdict: {hyp.get('H1', {}).get('verdict', 'not computed yet')} "
         f"(paired difference {json.dumps(hyp.get('H1', {}).get('evidence', {}), default=str)})."),
        ("Why two seasons (H2)?",
         f"Bare-soil only {val('Bare-Soil Window Only', 'block_cv')}, peak-canopy only "
         f"{val('Peak-Canopy Window Only', 'block_cv')}, both {val(F, 'block_cv')}. "
         f"Verdict: {hyp.get('H2', {}).get('verdict', 'not computed yet')}."),
        ("The salinity map is from before Sentinel-2. Isn't that a problem?",
         "Yes. The sensitivity run re-extracts the same points with recent imagery: "
         + (f"{_f(s['sensitivity_recent_year']['primary_year_metric'])} vs "
            f"{_f(s['sensitivity_recent_year']['recent_year_metric'])} ({pm})."
            if s and s.get("sensitivity_recent_year") else "(not computed yet).")),
        ("Which features mattered most?",
         f"{ex.get('method', 'SHAP')} on {ex.get('model', best)}: top features "
         f"{list((ex.get('top10') or {}).keys())[:5] or '(not computed yet)'}; share by window "
         f"{ex.get('importance_by_window', '(not computed yet)')}."),
        ("Where does the model fail?",
         "See figure 06 and `outputs/error_analysis_medians.csv`: median spectral values of correct, "
         "over-predicted and under-predicted points. "
         + (f"Medians: {json.dumps(err[:4])} …" if err else "(not computed yet)")),
        ("Why did you sample at 20 m when the label is much coarser?",
         "20 m is the native resolution of the SWIR bands. The label is read from the coarse pixel that "
         "contains each point. That mismatch is a stated limitation; block CV stops near-duplicate "
         "points from leaking between training and testing."),
        ("Could clouds or non-farm land explain the results?",
         "Clouds are removed with Cloud Score+ (cs_cdf ≥ 0.60) before compositing and only WorldCover "
         "cropland (class 40) is used. Any data dropped by checks is logged in the fact sheet's fallback list."),
    ]
    for i, (q, a) in enumerate(qa, 1):
        L += [f"**Q{i}. {q}**", "", f"A: {a}", ""]
    L += ["## 6. What you must write yourself", "",
          "The abstract, interpretation, discussion, conclusions and poster text. Use the numbers in "
          "`RESULTS_FACT_SHEET.md`; do not copy text from this guide into your report as your own words.", ""]
    return "\n".join(L)


def write_reports(paths: Paths) -> list:
    paths.ensure()
    out = []
    for name, fn in (("RESULTS_FACT_SHEET.md", fact_sheet), ("STUDY_GUIDE.md", study_guide)):
        p = paths.reports / name
        p.write_text(fn(paths))
        out.append(p)
        print(f"[reports] {p}")
    return out
