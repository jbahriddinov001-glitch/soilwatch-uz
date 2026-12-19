"""Model training and the three evaluation protocols plus the feature ablation.

Protocols
  random_split   naive 80/20 inside Syrdarya - DIAGNOSTIC ONLY (shows leakage)
  block_cv       5-fold GroupKFold on ~5 km blocks inside Syrdarya
  transfer_*     train on one basin, predict the other (zero-shot), both directions
  samarkand      low-salinity control predicted by the Syrdarya model

Uncertainty
  95% CIs come from a cluster bootstrap over spatial blocks (rows for the
  random split). Feature-set comparisons are PAIRED: the same resampled blocks
  are applied to both predictions. Hypothesis verdicts follow fixed rules
  written below, decided before any result was seen.
"""
from __future__ import annotations

import datetime as dt
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_recall_fscore_support, r2_score)
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from . import config
from .config import Paths

CLS, REG = "classification", "regression"
BASELINE = "ChanceBaseline"   # reference only: never selected as the best model
FULL = "Dual-Window + SWIR (Full)"
VISNIR = "Visible+NIR Only"
BARE = "Bare-Soil Window Only"
PEAK = "Peak-Canopy Window Only"


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class LabelEncodedClassifier(ClassifierMixin, BaseEstimator):
    """Fits the wrapped classifier on 0..k-1 labels (required by XGBoost) and
    returns predictions in the original label space."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        if len(self.classes_) < 2:
            raise ValueError(f"training data has a single class {self.classes_}")
        self.est_ = clone(self.estimator).fit(X, self.le_.transform(y))
        return self

    def predict(self, X):
        return self.le_.inverse_transform(np.asarray(self.est_.predict(X)).astype(int).ravel())

    def predict_proba(self, X):
        return self.est_.predict_proba(X)


class RavelRegressor(RegressorMixin, BaseEstimator):
    """PLSRegression returns 2-D predictions; flatten them."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.est_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X):
        return np.asarray(self.est_.predict(X)).ravel()


def make_models(task: str, n_features: int, fast: bool = False) -> dict:
    n_trees = 60 if fast else 400
    seed = config.SEED
    if task == CLS:
        return {
            BASELINE: LabelEncodedClassifier(DummyClassifier(strategy="stratified",
                                                             random_state=seed)),
            "LogisticRegression": LabelEncodedClassifier(make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced",
                                                     random_state=seed))),
            "RandomForest": LabelEncodedClassifier(RandomForestClassifier(
                n_estimators=n_trees, min_samples_leaf=2, class_weight="balanced_subsample",
                n_jobs=-1, random_state=seed)),
            "XGBoost": LabelEncodedClassifier(XGBClassifier(
                n_estimators=n_trees, max_depth=4, learning_rate=0.05, subsample=0.8,
                colsample_bytree=0.8, tree_method="hist", n_jobs=4, random_state=seed,
                verbosity=0)),
        }
    return {
        BASELINE: DummyRegressor(strategy="mean"),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "PLSR": RavelRegressor(make_pipeline(StandardScaler(),
                                             PLSRegression(n_components=min(5, n_features)))),
        "RandomForest": RandomForestRegressor(n_estimators=n_trees, min_samples_leaf=2,
                                              n_jobs=-1, random_state=seed),
        "XGBoost": XGBRegressor(n_estimators=n_trees, max_depth=4, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                n_jobs=4, random_state=seed, verbosity=0),
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def infer_task(y, specs: dict | None = None) -> str:
    kind = ((specs or {}).get("salinity") or {}).get("target_kind")
    if kind in (CLS, REG):
        return kind
    y = pd.Series(y).dropna().astype(float)
    integral = np.allclose(y, np.round(y))
    return CLS if integral and y.nunique() <= config.MAX_CLASSES_FOR_CLASSIFICATION else REG


def primary_metric(task: str) -> str:
    return "macro_f1" if task == CLS else "r2"


def _metric_fn(task):
    if task == CLS:
        return lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0)
    return lambda yt, yp: r2_score(yt, yp) if len(np.unique(yt)) > 1 else np.nan


def score(task: str, y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if task == CLS:
        y_true, y_pred = y_true.astype(int), y_pred.astype(int)
        labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
        p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None,
                                                  zero_division=0)
        return {
            "n": int(len(y_true)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "kappa": float(cohen_kappa_score(y_true, y_pred)) if len(labels) > 1 else float("nan"),
            "per_class": {str(l): {"precision": float(pi), "recall": float(ri), "f1": float(fi),
                                   "support": int(si)} for l, pi, ri, fi, si in zip(labels, p, r, f, s)},
            "labels": [int(l) for l in labels],
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        }
    return {"n": int(len(y_true)),
            "r2": float(r2_score(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "bias": float(np.mean(y_pred - y_true))}


def cluster_bootstrap(task, y, pred, groups, n_boot, seed=config.SEED) -> tuple[float, float]:
    """95% CI of the primary metric, resampling whole groups with replacement."""
    fn = _metric_fn(task)
    y, pred, groups = np.asarray(y), np.asarray(pred), np.asarray(groups)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug), replace=True)])
        vals.append(fn(y[take], pred[take]))
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    a = (1 - config.CI_LEVEL) / 2
    return (float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))) if len(vals) else (np.nan, np.nan)


def paired_bootstrap(task, y, pred_a, pred_b, groups, n_boot, seed=config.SEED) -> dict:
    """Difference A - B of the primary metric with a paired cluster bootstrap."""
    fn = _metric_fn(task)
    y, pa, pb, groups = map(np.asarray, (y, pred_a, pred_b, groups))
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug), replace=True)])
        diffs.append(fn(y[take], pa[take]) - fn(y[take], pb[take]))
    diffs = np.asarray(diffs, float)
    diffs = diffs[np.isfinite(diffs)]
    a = (1 - config.CI_LEVEL) / 2
    point = fn(y, pa) - fn(y, pb)
    # two-sided bootstrap p-value for H0: difference = 0
    p = float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))) if len(diffs) else np.nan
    return {"diff": float(point), "ci_low": float(np.quantile(diffs, a)),
            "ci_high": float(np.quantile(diffs, 1 - a)), "p_bootstrap": p,
            "n_boot_valid": int(len(diffs)), "n_groups": int(len(ug))}


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------
def _fit(model, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        return clone(model).fit(X, y)


def random_split(task, model, df, feats):
    strat = df["target"] if task == CLS and df["target"].value_counts().min() >= 2 else None
    tr, te = train_test_split(df.index, test_size=config.RANDOM_TEST_SIZE,
                              random_state=config.SEED, stratify=strat)
    m = _fit(model, df.loc[tr, feats], df.loc[tr, "target"])
    return te, m.predict(df.loc[te, feats])


def block_cv(task, model, df, feats, paths=None):
    """Out-of-fold predictions from GroupKFold on block_id."""
    oof = pd.Series(np.nan, index=df.index, dtype=float)
    folds = pd.Series(-1, index=df.index, dtype=int)
    gkf = GroupKFold(n_splits=config.N_SPLITS)
    fold_scores = []
    for k, (tr, va) in enumerate(gkf.split(df[feats], df["target"], df["block_id"])):
        assert not set(df.block_id.iloc[tr]) & set(df.block_id.iloc[va]), "block leakage"
        ytr = df["target"].iloc[tr]
        if task == CLS and ytr.nunique() < 2:
            if paths is not None:
                config.log_fallback(paths, "block_cv", f"fold {k}: single training class; "
                                    "fold left without predictions")
            continue
        m = _fit(model, df[feats].iloc[tr], ytr)
        oof.iloc[va] = m.predict(df[feats].iloc[va])
        folds.iloc[va] = k
        fold_scores.append(_metric_fn(task)(df["target"].iloc[va], oof.iloc[va]))
    return oof, folds, fold_scores


def transfer(model, src, dst, feats):
    m = _fit(model, src[feats], src["target"])
    return m, m.predict(dst[feats])


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def _row(task, fs, name, protocol, y, pred, groups, n_train, n_boot, extra=None):
    s = score(task, y, pred)
    lo, hi = cluster_bootstrap(task, y, pred, groups, n_boot)
    pm = primary_metric(task)
    row = {"feature_set": fs, "model": name, "protocol": protocol, "n_train": int(n_train),
           "n_test": s["n"], pm: s[pm], f"{pm}_ci_low": lo, f"{pm}_ci_high": hi}
    for k in (("accuracy", "weighted_f1", "kappa") if task == CLS else ("rmse", "mae", "bias")):
        row[k] = s[k]
    row.update(extra or {})
    return row, s


def verdict_h1(t):
    if t["ci_low"] > 0:
        return "supported"
    if t["diff"] > 0:
        return "partially supported (positive difference, 95% CI includes 0)"
    return "not supported"


def verdict_h2(t_bare, t_peak):
    sig = [t["ci_low"] > 0 for t in (t_bare, t_peak)]
    pos = [t["diff"] > 0 for t in (t_bare, t_peak)]
    if all(sig):
        return "supported"
    if any(sig) or all(pos):
        return "partially supported"
    return "not supported"


def verdict_h3(rand, blk, transfers):
    pm_r, (lo_b, hi_b), pm_b = rand["value"], blk["ci"], blk["value"]
    t_vals = [t["value"] for t in transfers]
    inflation = pm_r > hi_b
    drop = all(v < lo_b for v in t_vals)
    if inflation and drop:
        return "supported"
    if pm_r > pm_b or np.mean(t_vals) < pm_b:
        return "partially supported"
    return "not supported"


def run(df: pd.DataFrame, paths: Paths, task: str, mode: str = "unknown",
        recent: pd.DataFrame | None = None, n_boot: int = config.N_BOOTSTRAP,
        fast: bool = False, specs: dict | None = None) -> dict:
    paths.ensure()
    pm = primary_metric(task)
    fsets = config.feature_sets()
    basins = {b: d.reset_index(drop=True) for b, d in df.groupby("basin")}
    syr, khz = basins[config.TRAIN_BASIN], basins["khorezm"]
    sam = basins.get(config.CONTROL_BASIN)
    rows, preds, details = [], {}, {}

    for fs, feats in fsets.items():
        for name, model in make_models(task, len(feats), fast).items():
            print(f"[train] {fs:28s} {name:18s}", flush=True)
            te, p = random_split(task, model, syr, feats)
            r, s = _row(task, fs, name, "random_split", syr.loc[te, "target"], p,
                        te.to_numpy(), len(syr) - len(te), n_boot)
            rows.append(r); details[(fs, name, "random_split")] = s

            oof, folds, fold_scores = block_cv(task, model, syr, feats, paths)
            ok = oof.notna()
            r, s = _row(task, fs, name, "block_cv", syr.target[ok], oof[ok].to_numpy(),
                        syr.block_id[ok].to_numpy(), int(len(syr) * (1 - 1 / config.N_SPLITS)),
                        n_boot, {"fold_mean": float(np.mean(fold_scores)),
                                 "fold_std": float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else np.nan})
            rows.append(r); details[(fs, name, "block_cv")] = s
            preds[(fs, name, "block_cv")] = oof.to_numpy()
            details[(fs, name, "block_cv_folds")] = {"scores": fold_scores, "fold": folds.tolist()}

            for src_name, dst_name in config.TRANSFER_PAIRS:
                src, dst = basins[src_name], basins[dst_name]
                m, p = transfer(model, src, dst, feats)
                proto = f"transfer_{src_name}_to_{dst_name}"
                r, s = _row(task, fs, name, proto, dst.target, p, dst.block_id.to_numpy(),
                            len(src), n_boot)
                rows.append(r); details[(fs, name, proto)] = s
                preds[(fs, name, proto)] = p
                if src_name == config.TRAIN_BASIN and sam is not None:
                    ps = m.predict(sam[feats])
                    r, s = _row(task, fs, name, "control_samarkand", sam.target, ps,
                                sam.block_id.to_numpy(), len(src), n_boot)
                    rows.append(r); details[(fs, name, "control_samarkand")] = s
                    preds[(fs, name, "control_samarkand")] = ps

    table = pd.DataFrame(rows)
    # ---- best model: highest block-CV primary metric on the Full feature set
    full_blk = table[(table.feature_set == FULL) & (table.protocol == "block_cv")
                     & (table.model != BASELINE)]
    best = full_blk.sort_values(pm, ascending=False).iloc[0]["model"]
    print(f"[train] best model by block-CV {pm} (Full set): {best}")

    # ---- paired tests (block-CV OOF, same rows and folds) -----------------
    ok = ~np.isnan(preds[(FULL, best, "block_cv")])
    for fs in (VISNIR, BARE, PEAK):
        ok &= ~np.isnan(preds[(fs, best, "block_cv")])
    paired = {}
    for name in table.model.unique():
        for fs in (VISNIR, BARE, PEAK):
            a, b = preds[(FULL, name, "block_cv")], preds[(fs, name, "block_cv")]
            m = ~np.isnan(a) & ~np.isnan(b)
            t = paired_bootstrap(task, syr.target[m], a[m], b[m], syr.block_id[m], n_boot)
            fa = details[(FULL, name, "block_cv_folds")]["scores"]
            fb = details[(fs, name, "block_cv_folds")]["scores"]
            if len(fa) == len(fb) and len(fa) >= 2 and np.any(np.asarray(fa) != np.asarray(fb)):
                t["wilcoxon_folds_p"] = float(stats.wilcoxon(fa, fb).pvalue)
                t["wilcoxon_note"] = f"{len(fa)} folds: very low power, supplementary only"
            paired[f"{name}|Full_vs_{fs}|block_cv"] = t
        for src_name, dst_name in config.TRANSFER_PAIRS:
            proto = f"transfer_{src_name}_to_{dst_name}"
            dst = basins[dst_name]
            t = paired_bootstrap(task, dst.target, preds[(FULL, name, proto)],
                                 preds[(VISNIR, name, proto)], dst.block_id, n_boot)
            paired[f"{name}|Full_vs_{VISNIR}|{proto}"] = t

    # ---- hypotheses (fixed rules, best model) ----------------------------
    def get(fs, proto):
        r = table[(table.feature_set == fs) & (table.model == best) & (table.protocol == proto)].iloc[0]
        return {"value": float(r[pm]), "ci": (float(r[f"{pm}_ci_low"]), float(r[f"{pm}_ci_high"]))}

    h1 = paired[f"{best}|Full_vs_{VISNIR}|block_cv"]
    h2b, h2p = paired[f"{best}|Full_vs_{BARE}|block_cv"], paired[f"{best}|Full_vs_{PEAK}|block_cv"]
    rand, blk = get(FULL, "random_split"), get(FULL, "block_cv")
    trs = [get(FULL, f"transfer_{a}_to_{b}") for a, b in config.TRANSFER_PAIRS]
    hyp = {
        "H1": {"statement": "Adding SWIR (B11, B12, NDSI_SWIR) improves spatial block-CV "
                            f"{pm} over Visible+NIR only",
               "rule": "supported if paired 95% CI of (Full - VisNIR) > 0; partially if diff > 0",
               "evidence": h1, "verdict": verdict_h1(h1)},
        "H2": {"statement": f"Dual-window features improve block-CV {pm} over either single window",
               "rule": "supported if both paired CIs > 0; partially if one CI > 0 or both diffs > 0",
               "evidence": {"Full_vs_bare": h2b, "Full_vs_peak": h2p}, "verdict": verdict_h2(h2b, h2p)},
        "H3": {"statement": "Random splits inflate accuracy relative to spatial block CV, and "
                            "cross-basin transfer is lower still",
               "rule": "supported if random > block-CV CI upper AND every transfer < block-CV CI "
                       "lower; partially if random > block-CV or mean transfer < block-CV",
               "evidence": {"random_split": rand, "block_cv": blk,
                            "transfers": dict(zip([f"{a}->{b}" for a, b in config.TRANSFER_PAIRS], trs))},
               "verdict": verdict_h3(rand, blk, trs)},
    }

    # ---- Samarkand control --------------------------------------------------
    control = None
    if sam is not None:
        ps = preds[(FULL, best, "control_samarkand")]
        control = {"reference_distribution": sam.target.value_counts().sort_index().to_dict(),
                   "predicted_distribution": pd.Series(ps).value_counts().sort_index().to_dict(),
                   "metrics": details[(FULL, best, "control_samarkand")]}
        if task == CLS:
            control["over_prediction_rate"] = float(np.mean(ps > sam.target.to_numpy()))
            control["note"] = ("over_prediction_rate = share of points predicted in a HIGHER "
                               "class code than the reference; it means 'more saline' only if "
                               "higher codes are more saline (check DATASET_AUDIT.md).")
        control = json.loads(json.dumps(control, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

    # ---- sensitivity: same points, recent imagery --------------------------
    sensitivity = None
    if recent is not None and len(recent):
        sensitivity = sensitivity_check(task, df, recent, best, paths, n_boot, fast, specs)

    # ---- save models ---------------------------------------------------------
    models_out = {}
    feats = fsets[FULL]
    for b in (config.TRAIN_BASIN, "khorezm"):
        m = _fit(make_models(task, len(feats), fast)[best], basins[b][feats], basins[b].target)
        path = paths.models / f"best_{best}_{FULL.split()[0].lower()}_trained_on_{b}.joblib"
        joblib.dump({"model": m, "features": feats, "task": task, "trained_on": b}, path)
        models_out[b] = str(path.relative_to(paths.root))

    # ---- point-level predictions for figures and map -------------------------
    pts = []
    syr_p = syr.assign(protocol="block_cv", pred=preds[(FULL, best, "block_cv")])
    pts.append(syr_p)
    pts.append(khz.assign(protocol="transfer_syrdarya_to_khorezm",
                          pred=preds[(FULL, best, "transfer_syrdarya_to_khorezm")]))
    if sam is not None:
        pts.append(sam.assign(protocol="control_samarkand", pred=preds[(FULL, best, "control_samarkand")]))
    pts = pd.concat(pts, ignore_index=True)
    pts["error"] = np.sign(pts["pred"] - pts["target"]).map({1.0: "over", -1.0: "under", 0.0: "correct"}) \
        if task == CLS else np.where((pts.pred - pts.target).abs() <= pts.target.std() * 0.5,
                                     "within_0.5sd", np.where(pts.pred > pts.target, "over", "under"))
    pts.to_csv(paths.outputs / "predictions_best_model.csv", index=False)

    table.to_csv(paths.outputs / "ablation_table.csv", index=False)
    conf = {}
    if task == CLS:
        for proto in ("block_cv", "transfer_syrdarya_to_khorezm", "transfer_khorezm_to_syrdarya"):
            d = details[(FULL, best, proto)]
            conf[proto] = {"labels": d["labels"], "matrix": d["confusion_matrix"],
                           "per_class": d["per_class"]}
    summary = {
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "mode": mode, "task": task, "primary_metric": pm,
        "label_source": (specs or {}).get("salinity", {}).get("selected_image_id"),
        "years": (specs or {}).get("years"),
        "n_points_per_basin": df.basin.value_counts().to_dict(),
        "blocks_per_basin": df.groupby("basin").block_id.nunique().to_dict(),
        "target_distribution": {b: d.target.value_counts().sort_index().to_dict()
                                for b, d in df.groupby("basin")} if task == CLS else None,
        "feature_sets": fsets,
        "best_model": best,
        "best_model_selection": f"highest block-CV {pm} on the Full feature set "
                                f"({BASELINE} excluded: it is the chance reference)",
        "chance_baseline": {p: float(table[(table.feature_set == FULL) & (table.model == BASELINE)
                                           & (table.protocol == p)][pm].iloc[0])
                            for p in table.protocol.unique()},
        "n_bootstrap": n_boot,
        "results": json.loads(table.to_json(orient="records")),
        "best_model_details": {proto: details[(FULL, best, proto)] for proto in
                               ["random_split", "block_cv", *[f"transfer_{a}_to_{b}" for a, b in config.TRANSFER_PAIRS]]},
        "block_cv_fold_scores": {f"{fs}|{n}": details[(fs, n, "block_cv_folds")]["scores"]
                                 for fs in fsets for n in table.model.unique()},
        "confusion_matrices": conf,
        "paired_tests": paired,
        "hypotheses": hyp,
        "samarkand_control": control,
        "sensitivity_recent_year": sensitivity,
        "saved_models": models_out,
        "fallbacks": config.read_fallbacks(paths),
    }
    (paths.outputs / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"[train] wrote {paths.outputs / 'metrics_summary.json'} and ablation_table.csv")
    for h, v in hyp.items():
        print(f"[train] {h}: {v['verdict']}")
    return summary


def sensitivity_check(task, df, recent, best, paths, n_boot, fast, specs):
    """Same Syrdarya points and folds, features from the recent year instead."""
    feats = config.feature_sets()[FULL]
    syr = df[df.basin == config.TRAIN_BASIN].reset_index(drop=True)
    rec = recent.drop_duplicates("pid").set_index("pid")
    have = syr.pid.isin(rec.index) & syr.pid.map(lambda p: p in rec.index and rec.loc[p, feats].notna().all())
    if have.sum() < 0.5 * len(syr):
        config.log_fallback(paths, "sensitivity", f"only {int(have.sum())}/{len(syr)} Syrdarya points "
                            "have valid recent-year features; sensitivity check skipped")
        return None
    if have.sum() < len(syr):
        config.log_fallback(paths, "sensitivity", f"{int((~have).sum())} Syrdarya points lack valid "
                            "recent-year features and are excluded from BOTH runs of the comparison")
    a = syr[have].reset_index(drop=True)
    b = a.copy()
    b[feats] = rec.loc[a.pid, feats].to_numpy(dtype=float)
    model = make_models(task, len(feats), fast)[best]
    oof_a, _, fa = block_cv(task, model, a, feats, paths)
    oof_b, _, fb = block_cv(task, model, b, feats, paths)
    m = oof_a.notna() & oof_b.notna()
    t = paired_bootstrap(task, a.target[m], oof_a[m], oof_b[m], a.block_id[m], n_boot)
    year = (specs or {}).get("years", {}).get("sensitivity_year")
    return {"model": best, "feature_set": FULL, "recent_year": year, "n_points": int(m.sum()),
            "primary_year_metric": float(_metric_fn(task)(a.target[m], oof_a[m])),
            "recent_year_metric": float(_metric_fn(task)(a.target[m], oof_b[m])),
            "paired_diff_primary_minus_recent": t,
            "fold_scores_primary": fa, "fold_scores_recent": fb}
