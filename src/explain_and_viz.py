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

from . import boundaries, config  # noqa: E402
from .config import Paths  # noqa: E402

DPI = 300
# Validated reference palette (dataviz skill, references/palette.md), light mode.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE = {100: "#cce3fd", 150: "#b6d5f8", 200: "#9dc8f7", 250: "#84b9f3", 300: "#6aabf1",
        350: "#519ced", 400: "#338ced", 450: "#257de0", 500: "#2370cd", 550: "#1b64be",
        600: "#1757ac", 650: "#0f4a96", 700: "#0e3d7e"}
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
BASIN_COLORS = dict(zip(config.BASINS, SERIES))
BASIN_ROLE = {"syrdarya": "training", "khorezm": "transfer test", "samarkand": "control"}
CLASS_STEPS = [BLUE[250], BLUE[400], BLUE[550], BLUE[700]]          # ordinal ramp
ERR_COLORS = {"correct": NEUTRAL, "within_0.5sd": NEUTRAL, "over": SERIES[7], "under": SERIES[0]}
ERR_LABELS = {"correct": "Correct", "within_0.5sd": "Within ±0.5 SD",
              "over": "Over-predicted (higher class)", "under": "Under-predicted (lower class)"}
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "sw_blue", [BLUE[100], BLUE[300], BLUE[450], BLUE[600], BLUE[700]])
PROTO_LABELS = {"random_split": "Random 80/20\n(leaky, diagnostic)",
                "block_cv": "Spatial block CV\n(Syrdarya, 5-fold)",
                "transfer_syrdarya_to_khorezm": "Transfer\nSyrdarya → Khorezm",
                "transfer_khorezm_to_syrdarya": "Transfer\nKhorezm → Syrdarya"}
BASELINE = "ChanceBaseline"
UZ_LIMITS = (55.8, 73.4, 37.0, 45.8)   # lon_min, lon_max, lat_min, lat_max


def theme():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.labelcolor": TEXT2, "axes.edgecolor": "#bdbdbd",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "legend.frameon": False, "figure.facecolor": "white",
        "savefig.facecolor": "white"})


def class_color(v, values):
    values = sorted(values)
    if len(values) <= len(CLASS_STEPS):
        steps = CLASS_STEPS[len(CLASS_STEPS) - len(values):] if len(values) < 4 else CLASS_STEPS
        return dict(zip(values, steps)).get(v, NEUTRAL)
    lo, hi = min(values), max(values)
    return matplotlib.colors.to_hex(SEQ_CMAP((v - lo) / (hi - lo or 1)))


def _save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] {path}")
    return path


def _label(metric):
    return {"macro_f1": "Macro F1 (0–1, higher is better)", "r2": "R² (unitless)"}[metric]


def _halo(lw=3):
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=lw, foreground="white")]


LABEL_AT = {"khorezm": (62.9, 43.1), "syrdarya": (70.3, 43.0), "samarkand": (64.6, 38.3)}


def _uzbekistan_panel(ax, df, paths):
    from shapely.geometry import shape
    country, regions = boundaries.load(paths)
    study = {"Syrdarya", "Khorezm", "Samarkand"}
    if regions:
        for f in regions["features"]:
            name = f["properties"]["name"]
            for _, ring in boundaries.iter_rings({"features": [f]}):
                xs, ys = zip(*ring)
                ax.fill(xs, ys, color="#e3edf9" if name in study else "#f2f2f2",
                        ec="#b9bec5", lw=0.7, zorder=1)
            geom = shape(f["geometry"])
            if geom.area > 1.2 or name in study:          # skip labels of small regions
                pt = geom.representative_point()
                short = name.replace("Republic Of ", "")
                ax.text(pt.x, pt.y, short, fontsize=7.5, color=TEXT2, style="italic", ha="center", va="center",
                        zorder=2, path_effects=_halo(2))
    if country:
        for _, ring in boundaries.iter_rings(country):
            xs, ys = zip(*ring)
            ax.plot(xs, ys, color=TEXT, lw=1.1, zorder=3)
    for b, (w, s, e, n) in config.BASINS.items():
        ax.add_patch(plt.Rectangle((w, s), e - w, n - s, fill=True, fc=BASIN_COLORS[b] + "33",
                                   lw=2, ec=BASIN_COLORS[b], zorder=4))
        sub = df[df.basin == b]
        ax.scatter(sub.longitude, sub.latitude, s=0.4, color=BASIN_COLORS[b], zorder=5, lw=0)
        lx, ly = LABEL_AT[b]
        ax.annotate(f"{b.capitalize()} box\n{BASIN_ROLE[b]}", ((w + e) / 2, (s + n) / 2),
                    xytext=(lx, ly), textcoords="data", fontsize=9.5, fontweight="bold",
                    color=TEXT, zorder=6, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=BASIN_COLORS[b], lw=1.6),
                    arrowprops=dict(arrowstyle="-", color=BASIN_COLORS[b], lw=1.6))
    x0, x1, y0, y1 = UZ_LIMITS
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_aspect(1 / np.cos(np.deg2rad((y0 + y1) / 2)))
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    # 200 km scale bar at ~38°N and a north arrow
    km_deg = 200 / (111.32 * np.cos(np.deg2rad(37.8)))
    ax.plot([56.4, 56.4 + km_deg], [37.6, 37.6], color=TEXT, lw=2.2, solid_capstyle="butt")
    ax.text(56.4 + km_deg / 2, 37.75, "200 km", ha="center", fontsize=7)
    ax.annotate("N", xy=(72.8, 45.4), xytext=(72.8, 44.7), ha="center", fontsize=9,
                fontweight="bold", arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=1.2))
    ax.set_title("A · Uzbekistan: the three study boxes and the cropland points sampled in them",
                 loc="left")
    src = "Borders: USDOS LSIB 2017, FAO GAUL 2025" if country else "Borders not downloaded yet"
    ax.text(0.995, 0.01, src, transform=ax.transAxes, fontsize=7, color=TEXT2, ha="right")


def fig_study_areas(df, paths, previews):
    fig = plt.figure(figsize=(15, 17))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.25, 1, 1], wspace=0.18, hspace=0.3)
    _uzbekistan_panel(fig.add_subplot(gs[0, :]), df, paths)
    year = (previews or {}).get("year", "")
    layers = [("bare_SI1", "Bare-soil SI1 (Mar–Apr)", "SI1 (reflectance)", "plasma"),
              ("peak_NDVI", "Peak-canopy NDVI (Jul–Aug)", "NDVI (unitless)", "viridis")]
    for r, (col, title, unit, cmap) in enumerate(layers):
        for c, b in enumerate(config.BASINS):
            ax = fig.add_subplot(gs[r + 1, c])
            w, s, e, n = config.BASINS[b]
            pv = (previews or {}).get("layers", {}).get(f"{b}|{col}")
            if pv and (paths.root / pv["png"]).exists():
                ax.imshow(plt.imread(paths.root / pv["png"]), extent=[w, e, s, n])
                sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(pv["min"], pv["max"]))
            else:
                sub = df[df.basin == b]
                sm = ax.scatter(sub.longitude, sub.latitude, c=sub[col], s=3, cmap=cmap, lw=0)
                ax.set_xlim(w, e); ax.set_ylim(s, n)
            ax.set_aspect(1 / np.cos(np.deg2rad((s + n) / 2)))
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color(BASIN_COLORS[b]); sp.set_linewidth(2)
            ax.tick_params(labelsize=6.5, length=2)
            ax.set_title(f"{'BC'[r]}{c + 1} · {b.capitalize()} — {title}", fontsize=9.5, loc="left")
            cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.05, pad=0.13)
            cb.set_label(unit, fontsize=7); cb.ax.tick_params(labelsize=6.5)
            cb.outline.set_visible(False)
    fig.suptitle(f"SoilWatch UZ — study areas and Sentinel-2 {year} median composites",
                 x=0.06, y=0.945, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.06, 0.925, "Rows B–C: cloud-masked with Cloud Score+ (cs_cdf ≥ 0.60), ESA WorldCover "
             "cropland only; white = masked (not cropland, or no clear image).", fontsize=9.5, color=TEXT2)
    return _save(fig, paths.figures / "01_study_areas_and_composites.png")


def fig_protocols(table, metric, paths):
    full = table[(table.feature_set == "Dual-Window + SWIR (Full)") & table.protocol.isin(PROTO_LABELS)]
    models = [m for m in dict.fromkeys(full.model) if m != BASELINE]
    protos = [p for p in PROTO_LABELS if p in set(full.protocol)]
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    width = 0.78 / len(models)
    x = np.arange(len(protos))
    for i, m in enumerate(models):
        sub = full[full.model == m].set_index("protocol").loc[protos]
        err = np.vstack([sub[metric] - sub[f"{metric}_ci_low"], sub[f"{metric}_ci_high"] - sub[metric]])
        ax.bar(x + (i - (len(models) - 1) / 2) * width, sub[metric], width * 0.92,
               yerr=np.clip(err, 0, None), capsize=2.5, color=SERIES[i], label=m,
               error_kw=dict(lw=0.9, ecolor=TEXT2), zorder=3)
    base = full[full.model == BASELINE].set_index("protocol")
    if not base.empty:
        for k, p in enumerate(protos):
            v = base.loc[p, metric]
            ax.hlines(v, k - 0.43, k + 0.43, colors=TEXT, linestyles=(0, (4, 2)), lw=1.4, zorder=4,
                      label="Random guessing (chance baseline)" if k == 0 else None)
    ax.set_xticks(x, [PROTO_LABELS[p] for p in protos])
    ax.set_ylabel(_label(metric))
    ax.yaxis.grid(True, zorder=0)
    ax.set_title("H3 · Leaky random split vs spatial block CV vs zero-shot transfer "
                 "(Full feature set, bars = 95% cluster-bootstrap CI)", loc="left")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8)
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
    sns.heatmap(piv, annot=annot, fmt="", cmap=SEQ_CMAP, ax=ax, cbar_kws={"label": _label(metric)},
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
            sns.heatmap(norm, annot=annot, fmt="", cmap=SEQ_CMAP, vmin=0, vmax=1, ax=ax,
                        xticklabels=cm["labels"], yticklabels=cm["labels"],
                        cbar_kws={"label": "Row-normalised share (recall)"})
            ax.set_xlabel("Predicted class"); ax.set_ylabel("Reference class")
        else:
            sub = preds[preds.protocol == proto]
            ax.scatter(sub.target, sub.pred, s=6, alpha=0.5, color=SERIES[0])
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
    colors = [SERIES[0] if c.startswith("bare_") else SERIES[1] for c in s.index]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(s.index, s.values, color=colors)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SERIES[0], label="Bare-soil window"),
                       Patch(color=SERIES[1], label="Peak-canopy window")], frameon=False)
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


MAP_CSS = """
<style>
.sw-panel{position:absolute;z-index:1000;top:12px;left:12px;width:330px;max-height:calc(100% - 40px);
 overflow:auto;background:rgba(255,255,255,.96);color:#191919;border-radius:12px;
 box-shadow:0 6px 24px rgba(0,0,0,.25);font:13px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
.sw-panel header{padding:14px 16px 10px;border-bottom:1px solid #eee}
.sw-panel h1{font-size:18px;margin:0;font-weight:700;letter-spacing:.2px}
.sw-panel .sub{color:#666;font-size:12px;margin-top:2px}
.sw-panel section{padding:10px 16px;border-bottom:1px solid #f0f0f0}
.sw-panel h2{font-size:11px;text-transform:uppercase;letter-spacing:.6px;color:#666;margin:0 0 6px}
.sw-kpis{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.sw-kpi{background:#f6f8fb;border-radius:8px;padding:8px 10px}
.sw-kpi b{display:block;font-size:20px;font-weight:700;font-variant-numeric:tabular-nums}
.sw-kpi span{font-size:11px;color:#666}
.sw-leg{display:flex;align-items:center;gap:8px;margin:3px 0;font-size:12px}
.sw-dot{width:12px;height:12px;border-radius:50%;border:1.5px solid #fff;box-shadow:0 0 0 1px #bbb;flex:none}
.sw-box{width:14px;height:10px;border:2px dashed;flex:none}
.sw-hyp{display:flex;gap:8px;align-items:flex-start;margin:4px 0;font-size:12px}
.sw-badge{font-size:11px;font-weight:600;border-radius:999px;padding:1px 8px;white-space:nowrap}
.sw-note{font-size:11px;color:#666}
.sw-toggle{position:absolute;z-index:1001;top:12px;left:352px;background:#fff;border:0;border-radius:8px;
 box-shadow:0 2px 8px rgba(0,0,0,.25);padding:6px 10px;cursor:pointer;font:600 12px system-ui}
.leaflet-bottom.leaflet-left{left:352px}
@media (max-width:800px){.sw-panel{width:calc(100% - 24px);max-height:45%}.leaflet-bottom.leaflet-left{left:0}}
.sw-panel.hidden{display:none}.sw-panel.hidden+.sw-toggle{left:12px}
.sw-label{background:rgba(255,255,255,.92);border-left:4px solid;border-radius:4px;padding:2px 7px;
 font:600 12px system-ui;color:#191919;white-space:nowrap;box-shadow:0 1px 4px rgba(0,0,0,.3)}
.leaflet-control-layers{border-radius:10px!important;font:12px system-ui}
.leaflet-control-layers-overlays label,.leaflet-control-layers-base label{margin:2px 0}
</style>"""

VERDICT_STYLE = {"supported": ("#e3f4e6", "#0a6b1d", "✔"),
                 "partially": ("#fff3d6", "#8a5a00", "◐"),
                 "not": ("#fde4e4", "#a31b1c", "✖")}


def _verdict_badge(v):
    key = "supported" if v == "supported" else ("partially" if v.startswith("partially") else "not")
    bg, fg, icon = VERDICT_STYLE[key]
    text = {"supported": "Supported", "partially": "Partly", "not": "Not supported"}[key]
    return f'<span class="sw-badge" style="background:{bg};color:{fg}">{icon} {text}</span>'


def _class_text(v):
    c = config.SALINITY_CLASSES.get(int(v)) if float(v).is_integer() else None
    return f"Class {int(v)}: {c['name']} ({c['ec'].replace('<', '&lt;')} dS/m)" if c else f"{v}"


def _panel_html(summary, preds, class_values, year_info):
    import html
    pm = summary["primary_metric"]
    res = pd.DataFrame(summary["results"])
    full = res[res.feature_set == "Dual-Window + SWIR (Full)"]

    def val(model, proto):
        r = full[(full.model == model) & (full.protocol == proto)]
        return float(r[pm].iloc[0]) if len(r) else float("nan")

    best = summary["best_model"]
    blk, chance = val(best, "block_cv"), val(BASELINE, "block_cv")
    s2k, k2s = val(best, "transfer_syrdarya_to_khorezm"), val(best, "transfer_khorezm_to_syrdarya")
    n = sum(summary["n_points_per_basin"].values())
    yl, yi = year_info.get("salinity_reference_year", "?"), year_info.get("primary_s2_year", "?")
    legend_cls = "".join(
        f'<div class="sw-leg"><span class="sw-dot" style="background:{class_color(v, class_values)}"></span>'
        f"{_class_text(v)}</div>" for v in class_values)
    legend_err = "".join(
        f'<div class="sw-leg"><span class="sw-dot" style="background:{ERR_COLORS[e]}"></span>{ERR_LABELS[e]}</div>'
        for e in ("correct", "over", "under") if e in set(preds.error))
    boxes = "".join(
        f'<div class="sw-leg"><span class="sw-box" style="border-color:{BASIN_COLORS[b]}"></span>'
        f"{b.capitalize()} — {BASIN_ROLE[b]}</div>" for b in config.BASINS)
    hyps = "".join(
        f'<div class="sw-hyp">{_verdict_badge(h["verdict"])}<div><b>{k}</b> {html.escape(h["statement"])}</div></div>'
        for k, h in summary["hypotheses"].items())
    return f"""
<div class="sw-panel" id="swPanel">
 <header><h1>SoilWatch UZ</h1>
  <div class="sub">Sentinel-2 soil-salinity classification in irrigated cropland of Uzbekistan</div></header>
 <section><h2>Key results · {summary['mode']} run</h2><div class="sw-kpis">
  <div class="sw-kpi"><b>{n:,}</b><span>real sample points</span></div>
  <div class="sw-kpi"><b>{blk:.2f}</b><span>block-CV macro F1 ({best})</span></div>
  <div class="sw-kpi"><b>{chance:.2f}</b><span>random-guessing baseline</span></div>
  <div class="sw-kpi"><b>{s2k:.2f} / {k2s:.2f}</b><span>transfer Syr→Khz / Khz→Syr</span></div>
 </div><p class="sw-note">Labels: global salinity map {yl} (250 m). Imagery: Sentinel-2 {yi} (20 m).
 Scores near the baseline mean little real skill — see the fact sheet.</p></section>
 <section><h2>Hypotheses</h2>{hyps}</section>
 <section><h2>Salinity class (map code)</h2>{legend_cls}
  <p class="sw-note">Class names and ECe ranges: Ivushkin et al. (2019), Table 1.</p></section>
 <section><h2>Prediction error</h2>{legend_err}</section>
 <section><h2>Study boxes</h2>{boxes}</section>
 <section class="sw-note">Click any point for details. Switch layers at top right.
  Earth Engine composite layers expire a few hours after the run.<br>
  Borders: USDOS LSIB 2017 · FAO GAUL 2025. Imagery © Esri / Copernicus Sentinel-2.</section>
</div>
<button class="sw-toggle" onclick="document.getElementById('swPanel').classList.toggle('hidden')">☰ Panel</button>"""


def make_map(preds, paths, previews, summary=None, year_info=None):
    import folium
    from branca.element import Element
    country, regions = boundaries.load(paths)
    m = folium.Map(location=[41.3, 64.6], zoom_start=6, tiles=None, control_scale=True,
                   prefer_canvas=True, min_zoom=5, max_bounds=True,
                   min_lat=35.5, max_lat=47.0, min_lon=53.5, max_lon=75.5)
    sat = folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Imagery © Esri, Maxar, Earthstar Geographics", name="Satellite", max_zoom=18)
    sat.add_to(m)
    light = folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles © Esri — Esri, HERE, Garmin, OpenStreetMap contributors", name="Light map",
        max_zoom=16, show=False)
    light.add_to(m)
    osm = folium.TileLayer("OpenStreetMap", name="Streets", show=False)
    osm.add_to(m)

    if country:
        holes = [ring for _, ring in boundaries.iter_rings(country)]
        world = [[-179.9, -85], [179.9, -85], [179.9, 85], [-179.9, 85], [-179.9, -85]]
        folium.GeoJson({"type": "Feature", "properties": {},
                        "geometry": {"type": "Polygon", "coordinates": [world] + holes}},
                       style_function=lambda f: {"fillColor": "#0b1220", "fillOpacity": 0.72,
                                                 "weight": 0}, interactive=False).add_to(m)
    reg_layer = None
    if regions:
        reg_layer = folium.GeoJson(
            regions, name="Regions",
            style_function=lambda f: {"color": "#ffffff", "weight": 1, "opacity": 0.75,
                                      "fillOpacity": 0, "dashArray": "3 3"},
            highlight_function=lambda f: {"fillColor": "#ffffff", "fillOpacity": 0.12, "weight": 2},
            tooltip=folium.GeoJsonTooltip(fields=["name"], aliases=["Region:"]))
        reg_layer.add_to(m)
    if country:
        for color, w in (("#ffffff", 4.5), ("#191919", 1.6)):
            folium.GeoJson(country, interactive=False,
                           style_function=lambda f, c=color, w=w: {"color": c, "weight": w,
                                                                   "fill": False}).add_to(m)
    for b, (w, s, e, n) in config.BASINS.items():
        folium.Rectangle([[s, w], [n, e]], color=BASIN_COLORS[b], weight=2.5, dash_array="7 5",
                         fill=False, interactive=False).add_to(m)
        folium.Marker([n, w], icon=folium.DivIcon(
            icon_size=(220, 24), icon_anchor=(0, 30),
            html=f'<div class="sw-label" style="border-color:{BASIN_COLORS[b]};display:inline-block">'
                 f"{b.capitalize()} · {BASIN_ROLE[b]}</div>")).add_to(m)

    values = sorted(pd.concat([preds.target, preds.pred]).dropna().unique().tolist())
    cls_colors = {str(int(v)) if float(v).is_integer() else str(v): class_color(v, values) for v in values}
    pts = [[round(r.latitude, 5), round(r.longitude, 5), r.basin, r.target, r.pred, r.error, r.protocol]
           for r in preds.itertuples()]
    ee_groups = {}
    for key, pv in ((previews or {}).get("layers") or {}).items():
        if pv.get("tile_url"):
            ee_groups.setdefault(key.split("|")[1], []).append(pv["tile_url"])
    ee_names = {"bare_SI1": f"Sentinel-2 {(previews or {}).get('year', '')} bare-soil SI1 (expires)",
                "peak_NDVI": f"Sentinel-2 {(previews or {}).get('year', '')} peak NDVI (expires)"}
    js = f"""
window.addEventListener('load', function() {{
  var map = {m.get_name()};
  var D = {json.dumps(pts, separators=(',', ':'), default=lambda o: o.item() if hasattr(o, 'item') else str(o))};
  var CLS = {json.dumps(cls_colors)}, ERR = {json.dumps(ERR_COLORS)};
  var ERRL = {json.dumps(ERR_LABELS)};
  var R = L.canvas({{padding: 0.5}});
  function key(v) {{ return (Math.round(v) === v) ? String(v) : String(v); }}
  function opt(c) {{ return {{renderer: R, radius: 4.2, weight: 1, color: '#ffffff', opacity: 0.95,
                               fillColor: c, fillOpacity: 0.95}}; }}
  var proto = {{block_cv: 'Spatial block CV (out-of-fold)', transfer_syrdarya_to_khorezm:
               'Zero-shot transfer from Syrdarya', control_samarkand: 'Control, Syrdarya model'}};
  function pop(d) {{ return function() {{
     return '<div style="font:13px system-ui;min-width:190px"><b>' + d[2].charAt(0).toUpperCase() + d[2].slice(1) +
       '</b><br>Reference class: <b>' + d[3] + '</b><br>Predicted class: <b>' + d[4] + '</b><br>' +
       (ERRL[d[5]] || d[5]) + '<br><span style="color:#666">' + (proto[d[6]] || d[6]) + '<br>' +
       d[0].toFixed(4) + '°N, ' + d[1].toFixed(4) + '°E</span></div>'; }}; }}
  var ref = L.layerGroup(), pred = L.layerGroup(), err = L.layerGroup();
  D.forEach(function(d) {{
    ref.addLayer(L.circleMarker([d[0], d[1]], opt(CLS[key(d[3])] || '#999')).bindPopup(pop(d)));
    pred.addLayer(L.circleMarker([d[0], d[1]], opt(CLS[key(d[4])] || '#999')).bindPopup(pop(d)));
    err.addLayer(L.circleMarker([d[0], d[1]], opt(ERR[d[5]] || '#999')).bindPopup(pop(d)));
  }});
  ref.addTo(map);
  var overlays = {{
    'Reference salinity class (2016 map)': ref,
    'Predicted class (best model)': pred,
    'Prediction error': err }};
  {"overlays['Region borders'] = " + reg_layer.get_name() + ";" if reg_layer else ""}
  var EE = {json.dumps(ee_groups)}, EEN = {json.dumps(ee_names)};
  Object.keys(EE).forEach(function(k) {{
    var g = L.layerGroup(EE[k].map(function(u) {{ return L.tileLayer(u, {{opacity: 0.9, maxZoom: 18}}); }}));
    overlays[EEN[k] || k] = g; }});
  L.control.layers({{'Satellite': {sat.get_name()}, 'Light map': {light.get_name()}, 'Streets': {osm.get_name()}}},
                   overlays, {{collapsed: false, position: 'topright'}}).addTo(map);
  map.zoomControl.setPosition('bottomright');
  var panelOpen = document.getElementById('swPanel') && window.innerWidth > 800;
  map.fitBounds([[{UZ_LIMITS[2]}, {UZ_LIMITS[0]}], [{UZ_LIMITS[3]}, {UZ_LIMITS[1]}]],
                {{paddingTopLeft: [panelOpen ? 350 : 10, 10], paddingBottomRight: [10, 10]}});
}});"""
    m.get_root().header.add_child(Element(MAP_CSS + "<title>SoilWatch UZ — interactive map</title>"))
    if summary:
        m.get_root().html.add_child(Element(_panel_html(summary, preds, values, year_info or {})))
    m.get_root().script.add_child(Element(js))
    out = paths.outputs / "soilwatch_map.html"
    m.save(str(out))
    print(f"[viz] {out}")
    return out


def run(df: pd.DataFrame, paths: Paths, fast: bool = False) -> dict:
    paths.ensure()
    theme()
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
    make_map(preds, paths, previews, summary, summary.get("years") or {})

    summary["explainability"] = {"model": explain, "method": method,
                                 "top10": imp.head(10).round(6).to_dict(),
                                 "importance_by_window": season_share}
    summary["error_analysis_medians"] = err
    summary["fallbacks"] = config.read_fallbacks(paths)
    (paths.outputs / "metrics_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
