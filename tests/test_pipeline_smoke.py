"""End-to-end smoke test on SYNTHETIC data in a temp dir (tests only)."""
import json
import re

import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_samples
from src import config, dashboard, data_checks, explain_and_viz, reporting, train_eval


def _nonempty(p):
    assert p.exists() and p.stat().st_size > 0, p


def test_classification_end_to_end(tmp_paths):
    df = synthetic_samples(150)
    df.loc[3, "bare_B4"] = np.nan                     # must be dropped and logged
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)   # duplicate
    clean, rep = data_checks.run_checks(df, tmp_paths, task="classification", label="smoke")
    assert rep["dropped_nan_inf"] == 1 and rep["dropped_duplicates"] == 1
    assert len(config.read_fallbacks(tmp_paths)) >= 2

    s = train_eval.run(clean, tmp_paths, "classification", mode="smoke", n_boot=30, fast=True)
    assert set(s["hypotheses"]) == {"H1", "H2", "H3"}
    assert s["best_model"] in ("LogisticRegression", "RandomForest", "XGBoost")
    assert set(s["chance_baseline"]) >= {"random_split", "block_cv"}
    out = explain_and_viz.run(clean, tmp_paths, fast=True)
    assert out["explainability"]["top10"]
    reporting.write_reports(tmp_paths)

    o = tmp_paths.outputs
    for f in ("metrics_summary.json", "ablation_table.csv", "soilwatch_map.html",
              "predictions_best_model.csv"):
        _nonempty(o / f)
    for f in ("01_study_areas_and_composites", "02_leakage_vs_blockcv_vs_transfer",
              "03_ablation_matrix", "04_confusion_matrices", "05_shap_importance",
              "06_error_analysis"):
        _nonempty(tmp_paths.figures / f"{f}.png")
    assert list(tmp_paths.models.glob("*.joblib"))
    for f in ("RESULTS_FACT_SHEET.md", "STUDY_GUIDE.md"):
        _nonempty(tmp_paths.reports / f)

    table = pd.read_csv(o / "ablation_table.csv")
    assert table.macro_f1.between(0, 1).all()
    assert (table.macro_f1_ci_low <= table.macro_f1_ci_high).all()
    assert set(table.feature_set) == set(config.feature_sets())
    summ = json.loads((o / "metrics_summary.json").read_text())
    assert summ["explainability"]["method"].startswith("SHAP")
    assert "<html" in (o / "soilwatch_map.html").read_text()[:500].lower()

    # The dashboard must build with no 2026 imagery, preflight specs or borders on disk.
    page = dashboard.write(tmp_paths).read_text()
    assert "@@" not in page.split("<script>")[1] and 'id="change"' not in page
    visible = re.sub(r"<(script|style)\b.*?</\1>", "", page, flags=re.S)
    for raw in ("macro_f1", "-&gt;", "src/", "outputs/", "reports/", "{&quot;"):
        assert raw not in visible, raw
    data = json.loads(re.search(r'id="sw-data">(.*?)</script>', page, re.S)[1])
    assert len(data["points"]["lat"]) == len(clean)
    alone = dashboard.write_standalone(tmp_paths).read_text()
    assert 'src="figures/' not in alone and "soilwatch_map.html" not in alone


def test_regression_path(tmp_paths):
    df = synthetic_samples(120, task="regression")
    clean, _ = data_checks.run_checks(df, tmp_paths, task="regression", label="smoke_reg")
    s = train_eval.run(clean, tmp_paths, "regression", mode="smoke", n_boot=20, fast=True)
    assert s["primary_metric"] == "r2"
    assert {"ChanceBaseline", "Ridge", "PLSR", "RandomForest", "XGBoost"} == set(pd.read_csv(
        tmp_paths.outputs / "ablation_table.csv").model)


def test_degenerate_single_class_fails_loudly(tmp_paths):
    df = synthetic_samples(80)
    df["target"] = 1
    with pytest.raises(data_checks.DataCheckError, match="Degenerate"):
        data_checks.run_checks(df, tmp_paths, task="classification", label="degenerate")


def test_reports_without_results_say_so(tmp_paths):
    reporting.write_reports(tmp_paths)
    text = (tmp_paths.reports / "RESULTS_FACT_SHEET.md").read_text()
    assert "NO RESULTS YET" in text


def test_infer_task():
    assert train_eval.infer_task([0, 1, 2, 3, 1]) == "classification"
    assert train_eval.infer_task(np.linspace(0, 20, 50)) == "regression"
