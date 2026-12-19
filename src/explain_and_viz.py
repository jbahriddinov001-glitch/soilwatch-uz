"""Figures (300 DPI, colour-blind safe), SHAP importance and the interactive map.

Everything is drawn from files written by earlier stages: samples, metrics
JSON, ablation CSV, point predictions, saved models and EE preview PNGs.
"""
from __future__ import annotations

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from . import config  # noqa: E402
from .config import Paths  # noqa: E402

DPI = 300
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
BASIN_COLORS = dict(zip(config.BASINS, OKABE_ITO))
PROTO_LABELS = {"random_split": "Random 80/20\n(leaky, diagnostic)", "block_cv": "Spatial block CV\n(Syrdarya, 5-fold)",
                "transfer_syrdarya_to_khorezm": "Transfer\nSyrdarya→Khorezm",
                "transfer_khorezm_to_syrdarya": "Transfer\nKhorezm→Syrdarya"}
ERR_COLORS = {"correct": "#009E73", "within_0.5sd": "#009E73", "over": "#D55E00", "under": "#0072B2"}


def _save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] {path}")
    return path


def _label(metric):
    return {"macro_f1": "Macro F1 (0–1)", "r2": "R² (unitless)"}[metric]


# ---------------------------------------------------------------------------
def fig_study_areas(df, paths, previews):
    fig = plt.figure(figsize=(15, 7.5))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.3, 1, 1, 1])
    ax0 = fig.add_subplot(gs[:, 0])
    for b, (w, s, e, n) in config.BASINS.items():
        ax0.add_patch(plt.Rectangle((w, s), e - w, n - s, fill=False, lw=2, ec=BASIN_COLORS[b]))
        below = b == "samarkand"
        ax0.annotate(b.capitalize(), (w, s if below else n), xytext=(0, -12 if below else 4),
                     textcoords="offset points",
                     color=BASIN_COLORS[b], fontweight="bold")
        sub = df[df.basin == b]
        ax0.scatter(sub.longitude, sub.latitude, s=1, color=BASIN_COLORS[b])
    ax0.set(xlim=(59.5, 70), ylim=(38.8, 42.5), xlabel="Longitude (°E)", ylabel="Latitude (°N)",
            title="Study boxes (EPSG:4326)\nwith sampled cropland points")
    ax0.grid(alpha=0.3)
    layers = [("bare_SI1", "Bare-soil SI1 (reflectance)", "plasma"),
              ("peak_NDVI", "Peak-canopy NDVI (unitless)", "viridis")]
    for r, (col, lab, cmap) in enumerate(layers):
        for c, b in enumerate(config.BASINS):
            ax = fig.add_subplot(gs[r, c + 1])
            w, s, e, n = config.BASINS[b]
            pv = (previews or {}).get("layers", {}).get(f"{b}|{col}")
            src = "EE composite"
            if pv and (paths.root / pv["png"]).exists():
                ax.imshow(plt.imread(paths.root / pv["png"]), extent=[w, e, s, n])
                sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(pv["min"], pv["max"]))
            else:
                sub = df[df.basin == b]
                sm = ax.scatter(sub.longitude, sub.latitude, c=sub[col], s=4, cmap=cmap)
                ax.set_xlim(w, e); ax.set_ylim(s, n)
                src = "sample points"
            fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02).set_label(lab, fontsize=7)
            ax.set_title(f"{b.capitalize()} — {col} ({src})", fontsize=9)
            ax.tick_params(labelsize=7)
            ax.set_xlabel("Lon (°E)", fontsize=7); ax.set_ylabel("Lat (°N)", fontsize=7)
    fig.suptitle("Study areas and dual-window Sentinel-2 composites", fontsize=13)
    fig.tight_layout()
    return _save(fig, paths.figures / "01_study_areas_and_composites.png")


def fig_protocols(table, metric, paths):
    full = table[(table.feature_set == "Dual-Window + SWIR (Full)") & table.protocol.isin(PROTO_LABELS)]
    models = list(dict.fromkeys(full.model))
    protos = [p for p in PROTO_LABELS if p in set(full.protocol)]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    width = 0.8 / len(models)
    x = np.arange(len(protos))
    for i, m in enumerate(models):
        sub = full[full.model == m].set_index("protocol").loc[protos]
        err = np.vstack([sub[metric] - sub[f"{metric}_ci_low"], sub[f"{metric}_ci_high"] - sub[metric]])
        ax.bar(x + (i - (len(models) - 1) / 2) * width, sub[metric], width, yerr=np.clip(err, 0, None),
               capsize=3, color=OKABE_ITO[i], label=m)
    ax.set_xticks(x, [PROTO_LABELS[p] for p in protos])
    ax.set_ylabel(_label(metric))
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title("H3: leakage (random split) vs spatial block CV vs zero-shot cross-basin transfer\n"
                 "Full feature set; error bars = 95% cluster-bootstrap CI")
    ax.legend(title="Model", frameon=False)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, paths.figures / "02_leakage_vs_blockcv_vs_transfer.png")


def fig_ablation(table, metric, best, paths):
    sub = table[(table.model == best) & table.protocol.isin(PROTO_LABELS)]
    piv = sub.pivot(index="feature_set", columns="protocol", values=metric)
    order = [f for f in config.feature_sets() if f in piv.index]
    piv = piv.loc[order, [p for p in PROTO_LABELS if p in piv.columns]]
    lo = sub.pivot(index="feature_set", columns="protocol", values=f"{metric}_ci_low").loc[order, piv.columns]
    hi = sub.pivot(index="feature_set", columns="protocol", values=f"{metric}_ci_high").loc[order, piv.columns]
    annot = piv.round(3).astype(str) + "\n[" + lo.round(3).astype(str) + ", " + hi.round(3).astype(str) + "]"
    fig, ax = plt.subplots(figsize=(11, 4.8))
    sns.heatmap(piv, annot=annot, fmt="", cmap="cividis", ax=ax, cbar_kws={"label": _label(metric)},
                annot_kws={"fontsize": 8})
    ax.set_xticklabels([PROTO_LABELS[c].replace("\n", " ") for c in piv.columns], rotation=15, ha="right")
    ax.set_xlabel("Evaluation protocol"); ax.set_ylabel("Feature set")
    ax.set_title(f"H1 (SWIR) and H2 (dual window) feature ablation — {best}\n"
                 "cell = metric [95% cluster-bootstrap CI]")
    return _save(fig, paths.figures / "03_ablation_matrix.png")


def fig_confusion(summary, preds, paths):
    task = summary["task"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    pairs = [("block_cv", "Spatial block CV (Syrdarya)"),
             ("transfer_syrdarya_to_khorezm", "Transfer Syrdarya→Khorezm")]
    for ax, (proto, title) in zip(axes, pairs):
        if task == "classification":
            cm = summary["confusion_matrices"][proto]
            mat = np.asarray(cm["matrix"], float)
            norm = mat / np.clip(mat.sum(1, keepdims=True), 1, None)
            annot = np.array([[f"{int(c)}\n{n:.0%}" for c, n in zip(r1, r2)] for r1, r2 in zip(mat, norm)])
            sns.heatmap(norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, ax=ax,
                        xticklabels=cm["labels"], yticklabels=cm["labels"],
                        cbar_kws={"label": "Row-normalised share (recall)"})
            ax.set_xlabel("Predicted class"); ax.set_ylabel("Reference class")
        else:
            sub = preds[preds.protocol == proto]
            ax.scatter(sub.target, sub.pred, s=6, alpha=0.5, color=OKABE_ITO[0])
            lim = [min(sub.target.min(), sub.pred.min()), max(sub.target.max(), sub.pred.max())]
            ax.plot(lim, lim, "k--", lw=1)
            ax.set_xlabel("Reference salinity"); ax.set_ylabel("Predicted salinity")
        ax.set_title(title)
    fig.suptitle(f"Best model ({summary['best_model']}), Full feature set")
    fig.tight_layout()
    return _save(fig, paths.figures / "04_confusion_matrices.png")


def shap_importance(model_bundle, X: pd.DataFrame, paths, max_rows=1000):
    """Mean |SHAP| per feature. Handles list / 2-D / 3-D outputs across SHAP versions.

    Falls back to permutation importance (logged) if SHAP cannot explain the model.
    """
    model = model_bundle["model"]
    inner = getattr(model, "est_", model)
    X = X.sample(min(len(X), max_rows), random_state=config.SEED)
    method = "SHAP TreeExplainer"
    try:
        import shap
        if not hasattr(inner, "feature_importances_"):
            raise TypeError(f"{type(inner).__name__} is not a tree model")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sv = shap.TreeExplainer(inner).shap_values(X, check_additivity=False)
        if isinstance(sv, list):                       # old API: one array per class
            arr = np.mean([np.abs(a) for a in sv], axis=0)
        else:
            arr = np.abs(np.asarray(sv))
            if arr.ndim == 3:                          # new API: (rows, features, classes)
                arr = arr.mean(axis=2)
        imp = arr.mean(axis=0)
    except Exception as exc:  # noqa: BLE001
        from sklearn.inspection import permutation_importance
        config.log_fallback(paths, "shap", f"SHAP failed ({type(exc).__name__}: {exc}); "
                            "using permutation importance on the training basin instead")
        y = model_bundle.get("y")
        r = permutation_importance(model, X, y.loc[X.index], n_repeats=10, random_state=config.SEED)
        imp, method = r.importances_mean, "permutation importance (fallback)"
    return pd.Series(imp, index=X.columns).sort_values(ascending=False), method


def fig_shap(imp, method, best, paths, top=15):
    s = imp.head(top)[::-1]
    colors = [OKABE_ITO[0] if c.startswith("bare_") else OKABE_ITO[2] for c in s.index]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(s.index, s.values, color=colors)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=OKABE_ITO[0], label="Bare-soil window"),
                       Patch(color=OKABE_ITO[2], label="Peak-canopy window")], frameon=False)
    ax.set_xlabel("Mean |SHAP value| (model output units)" if method.startswith("SHAP")
                  else "Permutation importance (drop in score)")
    ax.set_title(f"Top {top} features — {best}, trained on Syrdarya\n({method})")
    ax.grid(axis="x", alpha=0.3)
    season = imp.groupby(imp.index.str.split("_").str[0]).sum()
    (paths.outputs / "feature_importance.csv").write_text(
        imp.rename("importance").to_frame().assign(method=method).to_csv())
    _save(fig, paths.figures / "05_shap_importance.png")
    return season.to_dict()


def fig_errors(preds, task, paths):
    sub = preds[preds.protocol.isin(["block_cv", "transfer_syrdarya_to_khorezm"])].copy()
    feats = ["bare_SI1", "bare_NDVI", "bare_NDSI_SWIR", "bare_B11", "peak_NDVI", "peak_SI3"]
    long = sub.melt(id_vars=["protocol", "error"], value_vars=feats, var_name="feature")
    order = [e for e in ("correct", "within_0.5sd", "over", "under") if e in set(long.error)]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, f in zip(axes.ravel(), feats):
        d = long[long.feature == f]
        sns.boxplot(d, x="protocol", y="value", hue="error", hue_order=order, ax=ax,
                    palette=ERR_COLORS, fliersize=1, linewidth=0.8)
        ax.set_xticks(ax.get_xticks(), ["Block CV", "Syr→Khz"])
        ax.set_xlabel("")
        ax.set_ylabel(f + (" (reflectance)" if f.endswith(("B11", "SI1", "SI3")) else " (unitless)"))
        if ax is not axes.ravel()[0]:
            ax.get_legend().remove()
    axes.ravel()[0].legend(title="Prediction vs reference", fontsize=7, title_fontsize=7)
    what = ("over = predicted a higher class code than the reference; under = lower"
            if task == "classification" else "over/under = residual beyond ±0.5 SD")
    fig.suptitle(f"Error analysis: spectral distribution of correct vs misclassified points\n({what})")
    fig.tight_layout()
    stats = (sub.groupby(["protocol", "error"])[feats].median().round(4))
    stats.to_csv(paths.outputs / "error_analysis_medians.csv")
    _save(fig, paths.figures / "06_error_analysis.png")
    return json.loads(stats.reset_index().to_json(orient="records"))


def make_map(preds, paths, previews):
    import folium
    from folium.plugins import MarkerCluster  # noqa: F401  (ensures plugin assets exist)
    center = [40.5, 64.5]
    m = folium.Map(location=center, zoom_start=6, tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri World Imagery", name="Esri World Imagery").add_to(m)
    for b, (w, s, e, n) in config.BASINS.items():
        folium.Rectangle([[s, w], [n, e]], color=BASIN_COLORS[b], weight=2, fill=False,
                         tooltip=b.capitalize()).add_to(m)
    vals = sorted(pd.concat([preds.target, preds.pred]).dropna().unique())
    cmap = plt.get_cmap("cividis", max(len(vals), 2))
    colour = {v: matplotlib.colors.to_hex(cmap(i)) for i, v in enumerate(vals)} if len(vals) <= 12 else None

    def col(v):
        if colour:
            return colour.get(v, "#999999")
        lo, hi = np.nanmin(vals), np.nanmax(vals)
        return matplotlib.colors.to_hex(plt.get_cmap("cividis")((v - lo) / (hi - lo or 1)))

    for name, key, show in (("Reference class", "target", True), ("Predicted class", "pred", False)):
        fg = folium.FeatureGroup(name=name, show=show)
        for r in preds.itertuples():
            folium.CircleMarker([r.latitude, r.longitude], radius=3, weight=0, fill=True,
                                fill_opacity=0.85, fill_color=col(getattr(r, key)),
                                tooltip=f"{r.basin} | ref {r.target} | pred {r.pred} | {r.protocol}").add_to(fg)
        fg.add_to(m)
    fg = folium.FeatureGroup(name="Error flag", show=False)
    for r in preds.itertuples():
        folium.CircleMarker([r.latitude, r.longitude], radius=3, weight=0, fill=True, fill_opacity=0.9,
                            fill_color=ERR_COLORS.get(r.error, "#999999"),
                            tooltip=f"{r.error} (ref {r.target}, pred {r.pred})").add_to(fg)
    fg.add_to(m)
    for key, pv in ((previews or {}).get("layers") or {}).items():
        if pv.get("tile_url"):
            folium.TileLayer(pv["tile_url"], attr="Google Earth Engine (tile URL expires)",
                             name=f"EE {key.replace('|', ' ')}", overlay=True, show=False).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    out = paths.outputs / "saltwatch_map.html"
    m.save(str(out))
    print(f"[viz] {out}")
    return out


def run(df: pd.DataFrame, paths: Paths, fast: bool = False) -> dict:
    paths.ensure()
    summary = json.loads((paths.outputs / "metrics_summary.json").read_text())
    table = pd.read_csv(paths.outputs / "ablation_table.csv")
    preds = pd.read_csv(paths.outputs / "predictions_best_model.csv")
    pv_file = paths.previews / "previews.json"
    previews = json.loads(pv_file.read_text()) if pv_file.exists() else None
    metric, best = summary["primary_metric"], summary["best_model"]
    fig_study_areas(df, paths, previews)
    fig_protocols(table, metric, paths)
    fig_ablation(table, metric, best, paths)
    fig_confusion(summary, preds, paths)

    # SHAP on a tree model: the best one, or the best tree model if a linear model won
    blk = table[(table.feature_set == "Dual-Window + SWIR (Full)") & (table.protocol == "block_cv")]
    trees = blk[blk.model.isin(["RandomForest", "XGBoost"])].sort_values(metric, ascending=False)
    explain = best if best in ("RandomForest", "XGBoost") else trees.iloc[0].model
    if explain != best:
        config.log_fallback(paths, "shap", f"best model {best} is not a tree model; SHAP explains "
                            f"the best tree model ({explain}) instead")
    feats = summary["feature_sets"]["Dual-Window + SWIR (Full)"]
    from . import train_eval
    syr = df[df.basin == config.TRAIN_BASIN]
    model = train_eval._fit(train_eval.make_models(summary["task"], len(feats), fast)[explain],
                            syr[feats], syr.target)
    imp, method = shap_importance({"model": model, "y": syr.target}, syr[feats], paths)
    season_share = fig_shap(imp, method, explain, paths)
    err = fig_errors(preds, summary["task"], paths)
    make_map(preds, paths, previews)

    summary["explainability"] = {"model": explain, "method": method,
                                 "top10": imp.head(10).round(6).to_dict(),
                                 "importance_by_window": season_share}
    summary["error_analysis_medians"] = err
    summary["fallbacks"] = config.read_fallbacks(paths)
    (paths.outputs / "metrics_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
