"""outputs/dashboard.html - the project as an interactive page.

Two views: "Explore salinity" (map, basins, change in imagery) and "Model audit"
(scores against random guessing, hypotheses, tables, figures, limitations).

Every number is read from pipeline outputs (metrics_summary.json, the point
predictions, the sample tables and the preflight specs); nothing is typed in by
hand. Status pills are fixed comparisons with the chance baseline. The page is
one file: CSS, JS and Leaflet come from src/dashboard_assets/ and are inlined, so
only the basemap tiles need the internet.
"""
from __future__ import annotations

import base64
import datetime as dt
import html
import json
import re
from pathlib import Path

import pandas as pd

from . import boundaries, config
from .config import Paths

ASSETS = Path(__file__).with_name("dashboard_assets")
FULL = "Dual-Window + SWIR (Full)"
BASELINE = "ChanceBaseline"
PROTOS = [("random_split", "Random 80/20 (leaky)"), ("block_cv", "Spatial block CV"),
          ("transfer_syrdarya_to_khorezm", "Syrdarya → Khorezm"),
          ("transfer_khorezm_to_syrdarya", "Khorezm → Syrdarya"),
          ("control_samarkand", "Samarkand control")]
METRIC_NAMES = {"macro_f1": "Macro F1"}
MODEL_NAMES = {BASELINE: "Random guessing (baseline)", "RandomForest": "Random forest",
               "LogisticRegression": "Logistic regression", "XGBoost": "XGBoost"}
FIGS = [("01_study_areas_and_composites", "Study areas in Uzbekistan and the Sentinel-2 composites used as input."),
        ("02_leakage_vs_blockcv_vs_transfer", "H3: how the score changes with the validation protocol. Dashed line = random guessing."),
        ("03_ablation_matrix", "H1 and H2: which feature sets help, for the best model."),
        ("04_confusion_matrices", "Which classes get confused, inside Syrdarya and when transferred to Khorezm."),
        ("05_shap_importance", "Which bands and indices the tree model relies on most."),
        ("06_error_analysis", "Spectral values of correct vs wrong predictions.")]
# One-hue ordinal ramp, checked for contrast on both the light and the dark card colour.
CLASS_COLORS = ["#84b9f3", "#338ced", "#2370cd", "#1757ac"]
CHANGE_INDICES = {
    "bare_NDSI_SWIR": ("NDSI_SWIR, spring", "contrast between two shortwave-infrared bands"),
    "bare_SI1": ("Soil brightness (SI1), spring", "brightness in green and red light; salt crusts are bright, but so is dry bare soil"),
    "peak_NDVI": ("Greenness (NDVI), summer", "how green the crops are")}
CHANGE_BINS = ["Large decrease", "Decrease", "Little change", "Increase", "Large increase"]
DOWNLOADS = [("metrics_summary.json", "All metrics (JSON)", "application/json"),
             ("ablation_table.csv", "Every model and feature set (CSV)", "text/csv"),
             ("feature_importance.csv", "Feature importance (CSV)", "text/csv")]


def esc(x):
    return html.escape(str(x), quote=True)


def _f(x, nd=3):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "–"
    return "–" if x != x else f"{x:.{nd}f}".replace("-", "−")


def _signed(x):
    return ("−" if x < 0 else "+") + f"{abs(x):.3f}"


def _human(text):
    """Pipeline strings -> reader-facing text."""
    for a, b in {**METRIC_NAMES, "->": "→", "Full - VisNIR": "Full − Visible+NIR"}.items():
        text = text.replace(a, b)
    return re.sub(r"\b(" + "|".join(config.BASINS) + r")\b", lambda m: m[0].capitalize(), text)


def _term(key, label=None):
    return f'<button type="button" class="term" data-term="{esc(key)}">{esc(label or key)}</button>'


def _status(value, lo, chance):
    """Fixed rule: good = whole CI above chance; warn = above but CI reaches chance; bad = below."""
    if lo > chance:
        return "good"
    return "warn" if value >= chance else "bad"


def _sampling_note(f):
    m = re.match(r"(\w+): only ([\d.]+)% of the box is inside Uzbekistan", f["message"])
    if m:
        return (f"<b>{m[1].capitalize()}:</b> {m[2]}% of the study box lies inside Uzbekistan. The other "
                f"{100 - float(m[2]):.1f}% is across the border, so sample points were taken only from the Uzbek part.")
    msg = _human(re.sub(r"\s*\((?:[\w./]+/)[^)]*\)", "", f["message"]))
    return f"<b>{esc(f['stage'].replace('_', ' ').capitalize())}:</b> {esc(msg[:1].upper() + msg[1:])}."


def _points(s, paths):
    """Point table for the map, plus the change in imagery between the two years."""
    preds = pd.read_csv(paths.outputs / "predictions_best_model.csv")
    preds = preds.drop_duplicates("pid").reset_index(drop=True) if "pid" in preds else preds
    names = [b for b in config.BASINS if b in set(preds.basin)]
    ints = lambda c: [None if pd.isna(v) else int(v) for v in c]  # noqa: E731
    pts = {"lat": preds.latitude.round(5).tolist(), "lon": preds.longitude.round(5).tolist(),
           "basin": [names.index(b) for b in preds.basin], "ref": ints(preds.target), "pred": ints(preds.pred)}
    y = s.get("years") or {}
    year = y.get("sensitivity_year")
    recent = paths.processed / f"samples_{s['mode']}_recent_{year}.csv"
    change = None
    if year and recent.exists() and "pid" in preds:
        rec = pd.read_csv(recent).drop_duplicates("pid").set_index("pid").reindex(preds.pid)
        change, pts["change"] = {"from": y.get("primary_s2_year"), "to": year, "bins": CHANGE_BINS, "indices": {}}, {}
        for col, (label, what) in CHANGE_INDICES.items():
            d = pd.Series(rec[col].to_numpy() - preds[col].to_numpy()).round(4)
            sd = float(preds[col].std())
            # Same 0.5 SD "little change" convention as the pipeline's error analysis.
            b = pd.cut(d / sd, [-float("inf"), -1.5, -0.5, 0.5, 1.5, float("inf")], labels=False)
            change["indices"][col] = {"name": label, "what": what, "sd": sd, "basins": {
                k: {"bins": [int((b[preds.basin == k] == i).sum()) for i in range(5)],
                    "median": round(float(d[preds.basin == k].median()), 4)} for k in names}}
            pts["change"][col] = [None if pd.isna(v) else v for v in d]
    protos = preds.groupby("basin").protocol.first().to_dict() if "protocol" in preds else {}
    return pts, change, names, protos


def _round_geo(g):
    """3 decimals (~100 m) is plenty for an outline and halves the file."""
    if isinstance(g, dict):
        return {k: _round_geo(v) for k, v in g.items()}
    if isinstance(g, (list, tuple)):
        return [_round_geo(v) for v in g]
    return round(g, 3) if isinstance(g, float) else g


def _stack(counts, labels, colors):
    tot = sum(counts) or 1
    seg = ""
    for c, lab, col in zip(counts, labels, colors):
        if c:
            share = "<1%" if c / tot < .01 else f"{c / tot:.0%}"
            big = c / tot >= .1
            ink = " ".join(["lab", "dark" if col in (*CLASS_COLORS[:2],) else "lite"]) if big else ""
            seg += (f'<i class="{ink}" style="flex:{c} 1 0;background:{col}" '
                    f'data-tip="{esc(lab)}: {c:,} points ({share})">{share if big else ""}</i>')
    aria = "; ".join(f"{lab} {c:,}" for c, lab in zip(counts, labels))
    return f'<div class="stack" role="img" aria-label="{esc(aria)}">{seg}</div>'


def _table(tid, caption, first, protos, rows):
    head = "".join(f'<th scope="col" aria-sort="none"><button type="button" class="sort">{esc(x)}</button></th>'
                   for x in [first, *[lab for _, lab in protos]])
    return (f'<div class="tbl" id="{tid}"><div class="scroll" tabindex="0" role="region" aria-label="{esc(caption)}">'
            f'<table class="sortable"><caption>{caption}</caption><thead><tr>{head}</tr></thead>'
            f"<tbody>{rows}</tbody></table></div></div>")


def write(paths: Paths) -> object:
    mfile = paths.outputs / "metrics_summary.json"
    if not mfile.exists():
        print("[dashboard] no metrics yet - skipped")
        return None
    s = json.loads(mfile.read_text())
    if s["task"] != "classification":
        print("[dashboard] this page is built around salinity classes; regression run - skipped")
        return None
    specs = json.loads(paths.specs.read_text()) if paths.specs.exists() else {}
    pm, best = s["primary_metric"], s["best_model"]
    metric, best_name = METRIC_NAMES.get(pm, pm), MODEL_NAMES.get(best, best)
    res = pd.DataFrame(s["results"])
    y = s.get("years") or {}
    ref_year, img_year = y.get("salinity_reference_year", "?"), y.get("primary_s2_year", "?")
    sens = s.get("sensitivity_recent_year")
    dist = s["target_distribution"]
    protos = [(p, lab) for p, lab in PROTOS if p in set(res.protocol)]
    labels = dict(protos)
    pts, change, names, point_proto = _points(s, paths)
    label_scale = (specs.get("salinity", {}).get("band_specs", {}).get("bands") or [{}])[0].get("nominal_scale_m", "?")

    def row(model, proto, fs=FULL):
        r = res[(res.feature_set == fs) & (res.model == model) & (res.protocol == proto)]
        return r.iloc[0] if len(r) else None

    def score(proto, model=best):
        r, c = row(model, proto), row(BASELINE, proto)
        if r is None or c is None:
            return None
        v, lo, hi, ch = (float(x) for x in (r[pm], r[f"{pm}_ci_low"], r[f"{pm}_ci_high"], c[pm]))
        return {"value": v, "lo": lo, "hi": hi, "chance": ch, "delta": v - ch, "status": _status(v, lo, ch)}

    scores = {p: score(p) for p, _ in protos}
    honest = [p for p, _ in protos if p != "random_split" and scores[p]]
    wins = [p for p in honest if scores[p]["status"] == "good"]
    codes = sorted({int(k) for d in dist.values() for k in d} | {v for v in pts["pred"] if v is not None})
    classes = [{"code": c, **config.SALINITY_CLASSES[c], "color": CLASS_COLORS[min(c, 3)]}
               for c in range(max(codes) + 1)]
    counts = {b: [int(dist[b].get(str(c["code"]), 0)) for c in classes] for b in names}
    class_labels = [f"Class {c['code']}, {c['name']}" for c in classes]
    n = sum(s["n_points_per_basin"].values())
    role = {config.TRAIN_BASIN: "The model was trained here.", "khorezm": "The model never saw this basin in training.",
            config.CONTROL_BASIN: "Used as a comparison area. The model never saw it in training."}
    how = {"block_cv": "Tested on 5 km blocks held out from training.",
           "transfer_syrdarya_to_khorezm": "Trained in Syrdarya, tested here.",
           "control_samarkand": "Trained in Syrdarya, tested here."}

    data = {"terms": config.GLOSSARY, "classes": classes, "points": pts, "change": change, "refYear": ref_year,
            "imgYear": img_year, "blocks": sum(s["blocks_per_basin"].values()),
            "basins": {b: {"name": b.capitalize(), "box": config.BASINS[b], "blocks": s["blocks_per_basin"][b],
                           "role": role.get(b, ""), "test": how.get(point_proto.get(b), ""),
                           "metric": scores.get(point_proto.get(b))} for b in names}}
    country, regions = boundaries.load(paths)
    data["country"], data["regions"] = _round_geo(country), _round_geo(regions)
    w, so, e, no = config.UZBEKISTAN_BBOX
    data["view"] = [[so, w], [no, e]]

    # ---------------------------------------------------------------- explore
    basin_btns = "".join(f'<button type="button" class="btn" data-basin="{b}" aria-pressed="false">{b.capitalize()}</button>' for b in names)
    layers = [("ref", "Reference class"), ("pred", "Predicted class"), ("err", "Errors")]
    if change:
        layers.append(("chg", f"{change['from']} → {change['to']} change"))
    layer_btns = "".join(f'<button type="button" class="btn" data-layer="{k}" aria-pressed="false">{esc(v)}</button>' for k, v in layers)
    index_sel = ("" if not change else '<div class="group" id="index-group" hidden><label for="index">Measured change in</label>'
                 '<select id="index">' + "".join(f'<option value="{k}">{esc(v["name"])}</option>' for k, v in change["indices"].items())
                 + "</select></div>")
    class_cards = "".join(
        f'<div class="card cls"><span class="sw" style="background:{c["color"]}"></span><div><b>Class {c["code"]}: {esc(c["name"])}</b>'
        f'{esc(c["ec"])} dS/m<p>{esc(c["plain"])}</p></div></div>' for c in classes)
    key = "".join(f'<span class="key"><span class="sw" style="background:{c["color"]}"></span>{esc(lab)}</span>'
                  for c, lab in zip(classes, class_labels))
    basin_bars = "".join(f'<div class="barrow"><span>{b.capitalize()}<small>{sum(counts[b]):,} points</small></span>'
                         f'{_stack(counts[b], class_labels, CLASS_COLORS)}</div>' for b in names)
    basin_rows = "".join(
        f'<tr><th scope="row">{b.capitalize()}</th>' + "".join(f"<td>{c:,}</td>" for c in counts[b])
        + f"<td>{1 - counts[b][0] / sum(counts[b]):.0%}</td></tr>" for b in names)
    basin_table = (
        '<div class="tbl"><div class="scroll" tabindex="0" role="region" aria-label="Points per basin and class"><table class="wraphead">'
        '<caption>Sample points in each reference class</caption><thead><tr><th scope="col">Basin</th>'
        + "".join(f'<th scope="col">Class {c["code"]}: {esc(c["name"].lower())}</th>' for c in classes)
        + f'<th scope="col">Class 1 or higher</th></tr></thead><tbody>{basin_rows}</tbody></table></div></div>')
    rare = sum(sum(c[2:]) for c in counts.values())
    tr, ct = config.TRAIN_BASIN, config.CONTROL_BASIN
    control_note = ""
    if tr in counts and ct in counts:
        sh = {b: 1 - counts[b][0] / sum(counts[b]) for b in (tr, ct)}
        control_note = (f"In the reference map, {sh[ct]:.0%} of {ct.capitalize()} points are class 1 or higher, compared with "
                        f"{sh[tr]:.0%} in {tr.capitalize()}. " + ("So Samarkand is not a low-salinity area here, "
                        "and it works only as a weak negative control." if sh[ct] >= sh[tr] else ""))

    change_html = ""
    if sens or change:
        ry = sens["recent_year"] if sens else change["to"]
        steps = (f'<ol class="time"><li class="alt"><b>{ref_year}</b><span>Reference salinity map. This is the only salinity '
                 f'data in the project.</span></li><li><b>{img_year}</b><span>Satellite images behind every main result: the '
                 f'predicted map, all scores and all hypotheses.</span></li><li><b>{ry}</b><span>Newer images of the same points. '
                 "Used only for the comparison in this section.</span></li></ol>")
        left = ""
        if sens:
            d = sens["paired_diff_primary_minus_recent"]
            same = d["ci_low"] <= 0 <= d["ci_high"]
            left = (f'<div class="card"><h3>Does newer imagery improve the model?</h3><p><b>{"No clear difference." if same else ("Newer imagery scored lower." if d["diff"] > 0 else "Newer imagery scored higher.")}</b> '
                    f'We retrained and tested the model on the same {sens["n_points"]:,} {config.TRAIN_BASIN.capitalize()} points with {ry} images.</p><dl class="rows">'
                    f'<div><dt>{metric} with {img_year} images</dt><dd>{_f(sens["primary_year_metric"])}</dd></div>'
                    f'<div><dt>{metric} with {ry} images</dt><dd>{_f(sens["recent_year_metric"])}</dd></div>'
                    f'<div><dt>Difference ({img_year} − {ry})</dt><dd>{_f(d["diff"])}</dd></div>'
                    f'<div><dt>95% confidence interval</dt><dd>{_f(d["ci_low"])} to {_f(d["ci_high"])}</dd></div></dl>'
                    f'<p class="muted" style="margin-top:12px">Both runs are scored against the {ref_year} reference map, so this tests the model, not the soil.</p></div>')
        right = ""
        if change:
            cnt = specs.get("s2", {}).get("counts", {})
            def images(yr):
                v = [cnt[k]["n_with_cs_plus"] for k in cnt if k.split("|")[0] in names and k.split("|")[1] == str(yr)]
                return f"{min(v)}–{max(v)}" if v else None
            a, b = images(change["from"]), images(change["to"])
            caveat = (f" The {change['from']} images are also far fewer: {a} per basin and season, against {b} in {change['to']}." if a and b else "")
            rows_ = "".join(f'<tr><th scope="row">{esc(v["name"])}</th>' + "".join(f'<td>{_signed(v["basins"][k]["median"])}</td>' for k in names)
                            + "</tr>" for v in change["indices"].values())
            right = (f'<div class="card"><h3>What changed in the images?</h3><div class="tbl"><div class="scroll" tabindex="0" role="region" aria-label="Median change per basin">'
                     f'<table><caption>Median change per point, {change["from"]} → {change["to"]}</caption><thead><tr><th scope="col">Signal</th>'
                     + "".join(f'<th scope="col">{k.capitalize()}</th>' for k in names) + f"</tr></thead><tbody>{rows_}</tbody></table></div></div>"
                     f'<p class="muted" style="margin-top:12px">Crops, soil moisture and image dates can all cause these changes.{caveat}</p>'
                     '<button type="button" class="btn" data-layer="chg" onclick="document.getElementById(\'map\').scrollIntoView()">Show change on the map</button></div>')
        change_html = (f'<section id="change"><h2>What changed between {img_year} and {ry}?</h2><p class="lede">The satellite signal changed, but this project '
                       f'cannot say whether salinity did. No {ry} salinity map or field samples were available to check against.</p>{steps}<div class="two">{left}{right}</div></section>')

    # ------------------------------------------------------------------ audit
    def pill(m):
        icon = {"good": "▲", "warn": "≈", "bad": "▼"}[m["status"]]
        return f'<span class="pill {m["status"]}">{icon} {_signed(m["delta"])} vs. chance</span>'

    def reading(m):
        if m["status"] == "good":
            return "The whole confidence interval is above chance."
        if m["status"] == "warn":
            return "The confidence interval includes chance, so skill is not shown."
        return "Below chance." + (" The confidence interval still reaches chance." if m["hi"] >= m["chance"] else " The whole confidence interval is below chance.")

    kpis = "".join(
        f'<div class="card kpi"><div class="lab">{esc(labels[p])}</div><div class="val">{_f(scores[p]["value"])}</div>{pill(scores[p])}'
        f'<div class="muted">95% CI {_f(scores[p]["lo"])}–{_f(scores[p]["hi"])}. Chance is {_f(scores[p]["chance"])}. {reading(scores[p])}</div></div>' for p in honest)
    top = max(max(m["hi"], m["chance"]) for m in scores.values() if m) * 1.08
    pos = lambda v: f"{100 * v / top:.2f}%"  # noqa: E731
    dots = ""
    for p, lab in protos:
        m = scores[p]
        if m:
            t = f"{lab}: {_f(m['value'])}, 95% CI {_f(m['lo'])}–{_f(m['hi'])}, chance {_f(m['chance'])}"
            dots += (f'<span>{esc(lab)}</span><div class="trk" role="img" aria-label="{esc(t)}" data-tip="{esc(t)}"><span class="wh" style="left:{pos(m["lo"])};width:{pos(m["hi"] - m["lo"])}"></span>'
                     f'<span class="ch" style="left:{pos(m["chance"])}"></span><span class="pt" style="left:{pos(m["value"])}"></span></div><span class="val">{_f(m["value"])}</span>')
    ticks = "".join(f'<span style="left:{pos(i / 10)}">{i / 10:.1f}</span>' for i in range(int(top * 10) + 1))
    imp = (s.get("explainability") or {}).get("top10") or {}
    imp_html = ""
    if imp:
        mx = max(imp.values())
        season = {"bare": "spring", "peak": "summer"}
        bars = "".join(f'<span>{esc(k.split("_", 1)[1])}, {season.get(k.split("_", 1)[0], "")}</span><span><i style="width:{100 * v / mx:.1f}%"></i></span><span>{v:.3f}</span>' for k, v in imp.items())
        imp_html = (f'<div class="card"><h3>What the model relies on most</h3><p class="muted">Mean absolute {_term("SHAP")} value, top {len(imp)} features. '
                    f'The model is weak, so this shows how it decides, not what causes salinity.</p><div class="imp">{bars}</div></div>')

    hyp_cards = ""
    badge = {"supported": ("good", "✔ Supported"), "partially supported": ("warn", "◐ Partially supported")}
    for k, h in s["hypotheses"].items():
        ev = h["evidence"]
        ci = lambda d: f"{_f(d['diff'])} [95% CI {_f(d['ci_low'])} to {_f(d['ci_high'])}]"  # noqa: E731
        if k == "H1":
            detail = f"Full − Visible+NIR: {ci(ev)}"
        elif k == "H2":
            detail = f"Full − spring only: {ci(ev['Full_vs_bare'])}<br>Full − summer only: {ci(ev['Full_vs_peak'])}"
        else:
            detail = (f"Random split {_f(ev['random_split']['value'])}<br>Block CV {_f(ev['block_cv']['value'])}<br>"
                      + "<br>".join(f"{_human(a).replace('→', ' → ')} {_f(v['value'])}" for a, v in ev["transfers"].items()))
        cls, text = badge.get(h["verdict"], ("bad", "✖ Not supported"))
        hyp_cards += (f'<div class="card"><span class="pill {cls}">{text}</span><h3>{k}: {esc(_human(h["statement"]))}</h3>'
                      f'<p>{detail}</p><div class="muted">Rule: {esc(_human(h["rule"]))}</div></div>')

    def cells(model, fs, ci=True):
        out = ""
        for p, _ in protos:
            r, c = row(model, p, fs), row(BASELINE, p, fs)
            if r is None:
                out += '<td data-v="">–</td>'
                continue
            side = "" if model == BASELINE or c is None or r[pm] == c[pm] else (" class='above'" if r[pm] > c[pm] else " class='below'")
            rng = f"<span class='ci'>[{_f(r[f'{pm}_ci_low'], 2)}–{_f(r[f'{pm}_ci_high'], 2)}]</span>" if ci else ""
            out += f'<td data-v="{r[pm]}"{side}>{_f(r[pm])}{rng}</td>'
        return out
    order = [m for m in dict.fromkeys(res.model) if m != BASELINE] + [BASELINE]
    model_rows = "".join(
        f'<tr class="{"base" if m == BASELINE else "best" if m == best else ""}"><th scope="row" data-v="{esc(MODEL_NAMES.get(m, m))}">{esc(MODEL_NAMES.get(m, m))}'
        + (' <span class="pill pick">★ Best valid model</span>' if m == best else "") + f"</th>{cells(m, FULL)}</tr>" for m in order)
    abl_rows = "".join(f'<tr><th scope="row" data-v="{esc(fs)}">{esc(fs)}</th>{cells(best, fs, False)}</tr>' for fs in config.feature_sets())
    abl_rows += f'<tr class="base"><th scope="row" data-v="">{MODEL_NAMES[BASELINE]}</th>{cells(BASELINE, FULL, False)}</tr>'
    figs = "".join(
        f'<figure><button type="button" class="open" data-title="Figure {int(f[:2])}" aria-label="Enlarge figure {int(f[:2])}: {esc(c)}">'
        f'<img loading="lazy" src="figures/{f}.png" alt="{esc(c)}"></button><figcaption><b>Figure {int(f[:2])}.</b> {esc(c)}</figcaption></figure>'
        for f, c in FIGS if (paths.figures / f"{f}.png").exists()) or '<div class="fallback"><b>No figures yet</b><span>They appear here after the analysis has been run.</span></div>'
    notes = "".join(f"<li>{_sampling_note(f)}</li>" for f in s.get("fallbacks", [])) or "<li>Sampling ran as planned, with no exceptions.</li>"
    gloss = "".join(f"<div><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>" for k, v in config.GLOSSARY.items())
    downloads = " ".join(f'<a class="btn" href="{f}" download>{esc(lab)}</a>' for f, lab, _ in DOWNLOADS if (paths.outputs / f).exists())
    has_map = (paths.outputs / "soilwatch_map.html").exists()
    full_map = '<a id="fullmap" href="soilwatch_map.html" target="_blank" rel="noopener noreferrer">Open the full-screen map ↗</a>' if has_map else ""
    verdict = ("clearly beats random guessing in none of" if not wins else f"clearly beats random guessing in {len(wins)} of")

    def links(tab, items):
        return "".join(f'<a href="#{i}" data-tab="{tab}">{t}</a>' for i, t in items)
    nav = (links("tab-explore", [("map", "Map"), ("live", "Latest satellite"), ("classes", "Classes"), ("basins", "Basins")] + ([("change", "Change over time")] if change_html else []))
           + links("tab-audit", [("results", "Results"), ("hyp", "Hypotheses"), ("tables", "Tables"), ("figures", "Figures"), ("limits", "Limitations"), ("methods", "Terms and data")]))
    tb = lambda k: _term(k)  # noqa: E731
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SoilWatch UZ: soil salinity in Uzbekistan</title><link rel="icon" href="data:,">
<script>(function(){{var t=null;try{{t=localStorage.getItem('soilwatch-theme')}}catch(e){{}}
if(t!=='dark'&&t!=='light')t=matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light';document.documentElement.setAttribute('data-theme',t)}})()</script>
<style>@@LEAFLET_CSS@@</style><style>@@APP_CSS@@</style></head><body>
<a class="skip" href="#main">Skip to content</a>
<header class="hero"><div class="wrap"><h1>SoilWatch UZ</h1>
<p>Exploring soil salinity in Uzbekistan’s irrigated farmland, and testing whether satellite images can map it.</p>
<dl class="meta"><div><dt>Sample points</dt><dd>{n:,}</dd></div><div><dt>Basins</dt><dd>{', '.join(b.capitalize() for b in names)}</dd></div>
<div><dt>Salinity reference</dt><dd>{ref_year} global map, {label_scale} m</dd></div><div><dt>Satellite images</dt><dd>Sentinel-2, {img_year}, {config.EXPORT_SCALE_M} m</dd></div></dl></div></header>
<nav class="nav" aria-label="Main navigation"><div class="wrap"><div class="tabs" role="tablist" aria-label="Views">
<button type="button" role="tab" id="tab-explore" aria-controls="explore" aria-selected="true">Explore salinity</button>
<button type="button" role="tab" id="tab-audit" aria-controls="audit" aria-selected="false">Model audit</button></div>
<div class="links">{nav}</div><button type="button" class="btn" id="theme"><span aria-hidden="true">☾</span> <span class="tx">Dark</span></button></div></nav>
<main id="main" tabindex="-1" class="wrap">
<noscript><p class="banner">The map, filters and sorting need JavaScript. All text, tables and figures are below.</p></noscript>
<div id="explore" role="tabpanel" aria-labelledby="tab-explore">
<div class="banner" role="note"><span class="ic" aria-hidden="true">⚠</span><p><b>Do not use the predictions as a salinity map.</b> The model {verdict} {len(honest)} tests on places it had not seen. The reference map is itself a model, not field measurements. <a href="#results">See the evidence</a></p></div>
<section id="map" style="margin-top:22px"><h2>Salinity map</h2>
<div class="toolbar"><fieldset class="group"><legend>Basin</legend><div class="seg"><button type="button" class="btn" data-basin="all" aria-pressed="true">All</button>{basin_btns}</div></fieldset>
<fieldset class="group"><legend>Map layer</legend><div class="seg">{layer_btns}</div></fieldset>{index_sel}
<div class="group"><label for="base">Background</label><select id="base"><option value="sat">Satellite</option><option value="plain">Plain</option></select></div>
<button type="button" class="btn" id="csv">Download summary (CSV)</button></div>
<div class="explore"><div><div class="mapbox"><div class="map" id="mapview" role="region" aria-label="Map of sample points in Uzbekistan"></div>
<div class="mapnote" id="mapnote" hidden></div><div class="maphint" id="maphint"></div></div>
<div class="maplegend" id="maplegend"></div><p class="muted" id="mapstatus" role="status" hidden>The background map could not load. Points and borders are still shown.</p>
<p class="muted" style="margin-top:8px">Select a point for details. {full_map}</p></div>
<div class="card side" id="side" aria-live="polite"></div></div></section>
<section id="live"><h2>Latest satellite conditions</h2><p class="lede"><b>This is not salinity.</b> It shows how the fields look from space now, compared with the same dates a year earlier. Weather, irrigation and crop choice can all change these numbers. The study results on this page do not use them.</p>
<div class="card" id="livebox"><p class="muted" style="margin:0">These numbers load on the project website. They are not included in a saved copy of this page.</p></div></section>
<section id="classes"><h2>What the salinity classes mean</h2><p class="lede">Salinity is measured by {_term('ECe', 'electrical conductivity (ECe)')}: saltier soil conducts electricity better. The ranges come from Table 1 of <a href="https://doi.org/10.1016/j.rse.2019.111260" target="_blank" rel="noopener noreferrer">Ivushkin et al. (2019)</a>, with map codes matched to its classes in order.</p>
<div class="classes">{class_cards}</div></section>
<section id="basins"><h2>How the basins compare</h2><p class="lede">Classes from the {ref_year} reference map at the sampled cropland points. {control_note}</p>
<div class="two"><div class="card"><h3>Share of points in each class</h3>{basin_bars}<div class="maplegend">{key}</div></div><div class="card">{basin_table}</div></div></section>
{change_html}</div>
<div id="audit" role="tabpanel" aria-labelledby="tab-audit">
<section id="results"><h2>How well does the model work?</h2><p class="lede">Not well enough to use. The best model, a {best_name.lower() if best != 'XGBoost' else best_name}, {verdict} {len(honest)} tests on unseen places. Scores are {tb('macro F1')}, from 0 to 1, where higher is better.</p>
<div class="kpis">{kpis}</div>
<div class="two" style="margin-top:16px"><div class="card"><h3>Score compared with random guessing</h3><div class="maplegend" style="margin:0 0 8px"><span class="key"><span class="sw dot" style="background:var(--mark)"></span>{esc(best_name)}, with 95% CI</span><span class="key"><span class="sw" style="background:var(--text);width:3px;height:16px;border-radius:0"></span>Random guessing</span></div>
<div class="dp">{dots}<span></span><div class="ax">{ticks}</div><span></span></div><p class="muted" style="margin-top:8px">The random split is leaky: nearby points land in both training and test data. It is shown only for comparison.</p></div>{imp_html}</div></section>
<section id="hyp"><h2>Hypotheses</h2><p class="lede">Each verdict follows a rule fixed in the analysis code before any result existed. Terms: {tb('SWIR')}, {tb('NDSI_SWIR')}, {tb('bare-soil window')}, {tb('peak-canopy window')}, {tb('spatial block CV')}.</p><div class="hyps">{hyp_cards}</div></section>
<section id="tables"><h2>Model and feature comparison</h2><p class="lede">Select a column heading to sort. The baseline row stays at the bottom.</p>
<div class="card"><div class="bar-tools"><h3>All models</h3><button type="button" class="btn" data-highlight="t-models" aria-pressed="false">Highlight above ▲ and below ▼ chance</button></div>
{_table('t-models', f'{metric} with 95% confidence interval, all features. The best valid model has the highest spatial block CV score; the baseline cannot win.', 'Model', protos, model_rows)}</div>
<div class="card" style="margin-top:16px"><div class="bar-tools"><h3>Feature ablation: {esc(best_name)}</h3><button type="button" class="btn" data-highlight="t-abl" aria-pressed="false">Highlight above ▲ and below ▼ chance</button></div>
{_table('t-abl', f'{metric} when the model gets only some of the features', 'Feature set', protos, abl_rows)}</div>
<p class="muted" style="margin-top:10px">Highlighting compares the scores only. A score slightly above chance can still be luck: check the confidence interval.</p></section>
<section id="figures"><h2>Figures</h2><p class="lede">Select a figure to enlarge it.</p><div class="figs">{figs}</div></section>
<section id="limits"><h2>Limitations</h2><div class="card"><ul class="clean">
<li><b>No field measurements.</b> The labels come from a global model (Ivushkin et al., 2019), so scores measure agreement with that map, not with real soil.</li>
<li><b>Different detail.</b> One {label_scale} m label covers many {config.EXPORT_SCALE_M} m satellite pixels, so the labels cannot show differences within a field.</li>
<li><b>Different years.</b> The labels are from {ref_year} and the main images from {img_year}.</li>
<li><b>Cropland mask.</b> It comes from ESA WorldCover 2021 and is applied to other years.</li>
<li><b>Rare classes.</b> Only {rare} of {n:,} points are class 2 or higher, too few to learn from. The <a href="#basins">basin table</a> has the counts.</li>
<li><b>Three areas.</b> The results describe these three study boxes, not all of Uzbekistan.</li></ul>
<h3 id="sampling" style="margin-top:20px">Sampling notes</h3><ul class="clean">{notes}</ul></div></section>
<section id="methods"><h2>Terms and data</h2><div class="card"><dl class="gloss">{gloss}</dl></div>
<h3 style="margin:22px 0 10px">Downloads</h3><div class="seg">{downloads}</div></section></div>
</main>
<footer><div class="wrap">Results from the {esc(s['mode'])} run of {s['generated'][:10]}. Page built {dt.date.today().isoformat()}. RSEF 2027, Earth and Environmental Sciences.<br>
Data: Copernicus Sentinel-2 (ESA), Cloud Score+ (Google), ESA WorldCover v200, Ivushkin et al. (2019), USDOS LSIB, FAO GAUL 2025. Map library: Leaflet.</div></footer>
<dialog class="box" id="lightbox" aria-labelledby="lb-title"><div class="lb-top"><b id="lb-title"></b><button type="button" class="btn" id="lb-prev">← Previous</button><button type="button" class="btn" id="lb-next">Next →</button>
<button type="button" class="btn" id="lb-zoom" aria-pressed="false">Zoom</button><button type="button" class="btn" id="lb-close">Close</button></div><div class="lb-view" tabindex="0" role="region" aria-label="Figure"></div><div class="lb-cap"></div></dialog>
<div id="tip" role="tooltip" hidden></div>
<script type="application/json" id="sw-data">@@DATA@@</script><script>@@LEAFLET_JS@@</script><script>@@APP_JS@@</script></body></html>"""
    fill = {"LEAFLET_CSS": (ASSETS / "leaflet.css").read_text(), "APP_CSS": (ASSETS / "app.css").read_text(),
            "LEAFLET_JS": (ASSETS / "leaflet.js").read_text().replace("//# sourceMappingURL=leaflet.js.map", ""),
            "APP_JS": (ASSETS / "app.js").read_text(),
            "DATA": json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")}
    page = re.sub(r"@@([A-Z_]+)@@", lambda m: fill[m[1]], page)
    out = paths.outputs / "dashboard.html"
    out.write_text(page, encoding="utf-8")
    print(f"[dashboard] {out}")
    return out


def write_standalone(paths: Paths, dest=None):
    """One self-contained HTML file to share: figures and downloads become data URIs.
    Only the basemap tiles still load online."""
    page = (paths.outputs / "dashboard.html").read_text(encoding="utf-8")
    uri = lambda p, mime: f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()  # noqa: E731
    for f, _ in FIGS:
        png = paths.figures / f"{f}.png"
        if png.exists():
            page = page.replace(f'src="figures/{f}.png"', f'src="{uri(png, "image/png")}"')
    for f, _, mime in DOWNLOADS:
        if (paths.outputs / f).exists():
            page = page.replace(f'href="{f}" download', f'href="{uri(paths.outputs / f, mime)}" download="{f}"')
    page = re.sub(r'<a id="fullmap".*?</a>', "", page)     # the separate map file does not travel along
    out = Path(dest) if dest else paths.outputs / "SoilWatchUZ_dashboard.html"
    out.write_text(page, encoding="utf-8")
    print(f"[dashboard] standalone -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out
