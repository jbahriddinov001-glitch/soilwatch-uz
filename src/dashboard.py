"""outputs/dashboard.html - one page that brings the whole project together.

Every number is read from outputs/metrics_summary.json (and the preflight
specs); nothing is typed in by hand. The "honest reading" lines are fixed
comparisons against the chance baseline, not interpretation.
"""
from __future__ import annotations

import datetime as dt
import html
import json

import pandas as pd

from . import config
from .config import Paths

FULL = "Dual-Window + SWIR (Full)"
BASELINE = "ChanceBaseline"
PROTOS = [("random_split", "Random 80/20 (leaky)"), ("block_cv", "Spatial block CV"),
          ("transfer_syrdarya_to_khorezm", "Syrdarya → Khorezm"),
          ("transfer_khorezm_to_syrdarya", "Khorezm → Syrdarya"),
          ("control_samarkand", "Samarkand control")]
FIGS = [("01_study_areas_and_composites", "Study areas in Uzbekistan and the Sentinel-2 composites used as input."),
        ("02_leakage_vs_blockcv_vs_transfer", "H3: how the score changes with the validation protocol. Dashed line = random guessing."),
        ("03_ablation_matrix", "H1 and H2: which feature sets help, for the best model."),
        ("04_confusion_matrices", "Which classes get confused, inside Syrdarya and when transferred to Khorezm."),
        ("05_shap_importance", "Which bands and indices the tree model relies on most."),
        ("06_error_analysis", "Spectral values of correct vs wrong predictions.")]

CSS = """
:root{color-scheme:light;--bg:#f5f7fa;--card:#ffffff;--text:#191919;--text2:#5f6368;--line:#e6e8eb;
 --accent:#257de0;--good-bg:#e3f4e6;--good:#0a6b1d;--warn-bg:#fff3d6;--warn:#8a5a00;--bad-bg:#fde4e4;--bad:#a31b1c;
 --hero1:#0e3d7e;--hero2:#257de0}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#111418;--card:#1b1f24;--text:#efefef;--text2:#a5abb2;
 --line:#2c3238;--accent:#338ced;--good-bg:#12321a;--good:#7fd48d;--warn-bg:#3a2d0c;--warn:#f2c25c;--bad-bg:#3d1515;--bad:#f08a8a;
 --hero1:#0b2c5c;--hero2:#1757ac}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
 font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.hero{background:linear-gradient(120deg,var(--hero1),var(--hero2));color:#fff;padding:42px 0 36px}
.wrap{max-width:1180px;margin:0 auto;padding:0 24px}
.hero h1{margin:0;font-size:38px;letter-spacing:.3px}.hero p{margin:6px 0 0;opacity:.9;font-size:17px;max-width:800px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}
.chip{background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.25);border-radius:999px;padding:3px 12px;font-size:13px}
nav{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line)}
nav .wrap{display:flex;gap:22px;overflow:auto}nav a{color:var(--text2);text-decoration:none;padding:12px 0;font-size:14px;white-space:nowrap}
nav a:hover{color:var(--accent)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin-top:24px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 20px;box-shadow:0 1px 3px rgba(0,0,0,.05)}
.kpi b{display:block;font-size:30px;font-weight:700;font-variant-numeric:tabular-nums;line-height:1.15}
.kpi span{color:var(--text2);font-size:13px}.kpi small{display:block;color:var(--text2);font-size:12px;margin-top:4px}
section{margin:34px 0;scroll-margin-top:56px}h2{font-size:22px;margin:0 0 14px}h3{margin:0 0 6px;font-size:16px}
.callout{border-left:5px solid var(--warn);background:var(--warn-bg);border-radius:10px;padding:14px 18px}
.callout ul{margin:6px 0 0;padding-left:20px}
.hyps{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}
.badge{display:inline-block;font-size:12px;font-weight:700;border-radius:999px;padding:2px 10px;margin-bottom:8px}
.b-good{background:var(--good-bg);color:var(--good)}.b-warn{background:var(--warn-bg);color:var(--warn)}.b-bad{background:var(--bad-bg);color:var(--bad)}
.muted{color:var(--text2);font-size:13px}
.map{width:100%;height:680px;border:0;border-radius:14px;box-shadow:0 2px 10px rgba(0,0,0,.12)}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}
th,td{padding:9px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--text2);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.4px}
tr.base td{color:var(--text2);font-style:italic}tr.best td:first-child{font-weight:700}
td .ci{color:var(--text2);font-size:12px;margin-left:4px}.scroll{overflow:auto}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:16px}
.figs figure{margin:0}.figs img{width:100%;border-radius:10px;border:1px solid var(--line);background:#fff;cursor:zoom-in}
.figs figcaption{font-size:13px;color:var(--text2);margin-top:6px}
ul.clean{margin:0;padding-left:20px}footer{color:var(--text2);font-size:13px;padding:30px 0 50px}
a{color:var(--accent)}
"""


def _badge(v):
    if v == "supported":
        return '<span class="badge b-good">✔ Supported</span>'
    if v.startswith("partially"):
        return '<span class="badge b-warn">◐ Partially supported</span>'
    return '<span class="badge b-bad">✖ Not supported</span>'


def _f(x, nd=3):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "–"


def write(paths: Paths) -> object:
    mfile = paths.outputs / "metrics_summary.json"
    if not mfile.exists():
        print("[dashboard] no metrics yet - skipped")
        return None
    s = json.loads(mfile.read_text())
    specs = json.loads(paths.specs.read_text()) if paths.specs.exists() else {}
    pm = s["primary_metric"]
    res = pd.DataFrame(s["results"])
    full = res[res.feature_set == FULL]
    best = s["best_model"]
    y = s.get("years") or {}

    def row(model, proto, fs=FULL):
        r = res[(res.feature_set == fs) & (res.model == model) & (res.protocol == proto)]
        return r.iloc[0] if len(r) else None

    b_blk, c_blk = row(best, "block_cv"), row(BASELINE, "block_cv")
    b_s2k, c_s2k = row(best, "transfer_syrdarya_to_khorezm"), row(BASELINE, "transfer_syrdarya_to_khorezm")
    b_k2s, c_k2s = row(best, "transfer_khorezm_to_syrdarya"), row(BASELINE, "transfer_khorezm_to_syrdarya")
    n = sum(s["n_points_per_basin"].values())
    nblocks = sum(s["blocks_per_basin"].values())
    sens = s.get("sensitivity_recent_year")

    # --- fixed comparisons against chance (facts, not interpretation) ----------
    facts = []
    if b_blk is not None and c_blk is not None:
        beats = b_blk[f"{pm}_ci_low"] > c_blk[pm]
        facts.append(f"Inside Syrdarya (spatial block CV) the best model scores {_f(b_blk[pm])} "
                     f"[95% CI {_f(b_blk[pm + '_ci_low'])}–{_f(b_blk[pm + '_ci_high'])}] vs "
                     f"{_f(c_blk[pm])} for random guessing: "
                     + ("the whole CI is above chance." if beats else
                        "<b>the CI includes the chance level</b>, so skill is not clearly shown."))
    for b, c, name in ((b_s2k, c_s2k, "Syrdarya → Khorezm"), (b_k2s, c_k2s, "Khorezm → Syrdarya")):
        if b is not None and c is not None:
            facts.append(f"Transfer {name}: {_f(b[pm])} vs {_f(c[pm])} for random guessing — "
                         + ("above" if b[pm] > c[pm] else "<b>below</b>") + " chance.")
    ref = (s.get("target_distribution") or {})
    if ref.get("samarkand") and ref.get(config.TRAIN_BASIN):
        def share(d):
            tot = sum(d.values())
            return sum(v for k, v in d.items() if str(k) != "0") / tot if tot else 0
        facts.append(f"Points above class 0 in the reference map: Samarkand {share(ref['samarkand']):.0%}, "
                     f"Syrdarya {share(ref[config.TRAIN_BASIN]):.0%}. The reference map does not mark "
                     "Samarkand as a low-salinity area, so it is a weak negative control.")

    kpis = [
        (f"{n:,}", "real sample points", f"{len(s['n_points_per_basin'])} basins · {nblocks} spatial blocks"),
        (_f(b_blk[pm]) if b_blk is not None else "–", f"block-CV macro F1 ({best})",
         f"chance level {_f(c_blk[pm])}" if c_blk is not None else ""),
        (_f(b_s2k[pm]) if b_s2k is not None else "–", "transfer Syrdarya → Khorezm",
         f"chance level {_f(c_s2k[pm])}" if c_s2k is not None else ""),
        (_f(b_k2s[pm]) if b_k2s is not None else "–", "transfer Khorezm → Syrdarya",
         f"chance level {_f(c_k2s[pm])}" if c_k2s is not None else ""),
        (f"{y.get('salinity_reference_year', '?')} → {y.get('primary_s2_year', '?')}",
         "label year → imagery year", f"gap {y.get('temporal_gap_years', '?')} years"),
    ]
    if sens:
        d = sens["paired_diff_primary_minus_recent"]
        kpis.append((f"{_f(d['diff'])}", f"change with {sens['recent_year']} imagery",
                     f"95% CI {_f(d['ci_low'])} to {_f(d['ci_high'])}"))

    hyp_cards = ""
    for k, h in s["hypotheses"].items():
        ev = h["evidence"]
        if k == "H1":
            detail = f"Full − Visible+NIR: {_f(ev['diff'])} [95% CI {_f(ev['ci_low'])}, {_f(ev['ci_high'])}]"
        elif k == "H2":
            detail = (f"Full − bare-only: {_f(ev['Full_vs_bare']['diff'])} [{_f(ev['Full_vs_bare']['ci_low'])}, "
                      f"{_f(ev['Full_vs_bare']['ci_high'])}] · Full − peak-only: {_f(ev['Full_vs_peak']['diff'])} "
                      f"[{_f(ev['Full_vs_peak']['ci_low'])}, {_f(ev['Full_vs_peak']['ci_high'])}]")
        else:
            t = ev["transfers"]
            detail = (f"random {_f(ev['random_split']['value'])} · block CV {_f(ev['block_cv']['value'])} · "
                      + " · ".join(f"{a} {_f(v['value'])}" for a, v in t.items()))
        hyp_cards += (f'<div class="card">{_badge(h["verdict"])}<h3>{k}: {html.escape(h["statement"])}</h3>'
                      f'<div class="muted">{detail}<br>Rule: {html.escape(h["rule"])}</div></div>')

    head = "".join(f"<th>{lab}</th>" for _, lab in PROTOS)
    rows = ""
    for m in list(dict.fromkeys(full.model)):
        cls = "base" if m == BASELINE else ("best" if m == best else "")
        name = "Random guessing (baseline)" if m == BASELINE else m + (" ★" if m == best else "")
        cells = ""
        for p, _ in PROTOS:
            r = row(m, p)
            cells += ("<td>–</td>" if r is None else
                      f"<td>{_f(r[pm])}<span class='ci'>[{_f(r[pm + '_ci_low'], 2)}–{_f(r[pm + '_ci_high'], 2)}]</span></td>")
        rows += f'<tr class="{cls}"><td>{name}</td>{cells}</tr>'
    abl = ""
    for fs in config.feature_sets():
        cells = "".join(f"<td>{_f(row(best, p, fs)[pm]) if row(best, p, fs) is not None else '–'}</td>"
                        for p, _ in PROTOS[:4])
        abl += f"<tr><td>{fs}</td>{cells}</tr>"
    figs = "".join(
        f'<figure><a href="figures/{f}.png" target="_blank"><img loading="lazy" src="figures/{f}.png" '
        f'alt="{html.escape(c)}"></a><figcaption><b>Figure {f[:2]}.</b> {html.escape(c)}</figcaption></figure>'
        for f, c in FIGS if (paths.figures / f"{f}.png").exists())
    fallbacks = "".join(f"<li>[{html.escape(f['stage'])}] {html.escape(f['message'])}</li>"
                        for f in s.get("fallbacks", [])) or "<li>none</li>"
    sal = specs.get("salinity", {})

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>SaltWatch UZ — results dashboard</title>
<style>{CSS}</style></head><body>
<div class="hero"><div class="wrap"><h1>SaltWatch UZ</h1>
<p>Can two-season Sentinel-2 imagery map soil salinity in Uzbekistan's irrigated farmland — and does a model trained in one basin work in another?</p>
<div class="chips"><span class="chip">RSEF 2027 · Earth &amp; Environmental Sciences</span>
<span class="chip">{s['mode']} run · {s['generated'][:10]}</span>
<span class="chip">Labels: global salinity map {y.get('salinity_reference_year', '?')}, {sal.get('band_specs', {}).get('bands', [{}])[0].get('nominal_scale_m', '?')} m</span>
<span class="chip">Imagery: Sentinel-2 {y.get('primary_s2_year', '?')}, 20 m</span>
<span class="chip">Task: {s['task']} · metric: {pm}</span></div></div></div>
<nav><div class="wrap"><a href="#results">Results</a><a href="#hyp">Hypotheses</a><a href="#map">Map</a>
<a href="#tables">Tables</a><a href="#figures">Figures</a><a href="#limits">Limitations</a></div></nav>
<div class="wrap">
<div class="kpis" id="results">{''.join(f'<div class="card kpi"><b>{a}</b><span>{b}</span><small>{c}</small></div>' for a, b, c in kpis)}</div>
<section><div class="callout"><b>Read this first — comparisons with random guessing</b><ul>{''.join(f'<li>{x}</li>' for x in facts)}</ul></div></section>
<section id="hyp"><h2>Hypotheses</h2><p class="muted">Verdicts come from rules fixed in <code>src/train_eval.py</code> before any result existed.</p>
<div class="hyps">{hyp_cards}</div></section>
<section id="map"><h2>Interactive map</h2><p class="muted">Satellite view of Uzbekistan with every sample point. Use the layer box (top right) to switch between reference class, predicted class and errors. <a href="saltwatch_map.html" target="_blank">Open full screen ↗</a></p>
<iframe class="map" src="saltwatch_map.html" title="SaltWatch UZ interactive map"></iframe></section>
<section id="tables"><h2>All models, all protocols (Full feature set)</h2>
<div class="card scroll"><table><thead><tr><th>Model</th>{head}</tr></thead><tbody>{rows}</tbody></table>
<p class="muted">{pm} with [95% cluster-bootstrap CI]. ★ = best model by block-CV score (the baseline is never eligible).</p></div>
<h2 style="margin-top:26px">Feature ablation — {best}</h2>
<div class="card scroll"><table><thead><tr><th>Feature set</th>{''.join(f'<th>{lab}</th>' for _, lab in PROTOS[:4])}</tr></thead><tbody>{abl}</tbody></table></div></section>
<section id="figures"><h2>Figures</h2><div class="figs">{figs}</div></section>
<section id="limits"><h2>Limitations &amp; logged fallbacks</h2><div class="card"><ul class="clean">
<li>Labels are a 250 m global <i>model</i> (Ivushkin et al., 2019), not field EC measurements; features are 20 m pixels.</li>
<li>The label year ({y.get('salinity_reference_year', '?')}) is before every usable Sentinel-2 year ({y.get('primary_s2_year', '?')}).</li>
<li>Cropland mask is ESA WorldCover 2021, applied to other years.</li>
<li>Rare classes: {html.escape(json.dumps(s.get('target_distribution')))}</li></ul>
<h3 style="margin-top:14px">Fallbacks logged by the pipeline</h3><ul class="clean muted">{fallbacks}</ul></div></section>
<footer>Generated {dt.datetime.now().isoformat(timespec='minutes')} by <code>src/dashboard.py</code> from
<code>outputs/metrics_summary.json</code>. Full numbers, citations and limitations: <code>reports/RESULTS_FACT_SHEET.md</code>.
Data: Copernicus Sentinel-2 (ESA) · Cloud Score+ (Google) · ESA WorldCover v200 · Ivushkin et al. (2019) · USDOS LSIB · FAO GAUL 2025.</footer>
</div></body></html>"""
    out = paths.outputs / "dashboard.html"
    out.write_text(page)
    print(f"[dashboard] {out}")
    return out


def write_standalone(paths: Paths, dest=None):
    """One self-contained HTML file to share: figures inlined as data URIs, the map
    inlined via iframe srcdoc. Only the basemap tiles and Leaflet still load online."""
    import base64
    import re
    page = (paths.outputs / "dashboard.html").read_text()
    for f, _ in FIGS:
        png = paths.figures / f"{f}.png"
        if png.exists():
            uri = "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode()
            page = page.replace(f'src="figures/{f}.png"', f'src="{uri}"')
            page = page.replace(f'href="figures/{f}.png" target="_blank"', 'href="#figures"')
    mp = paths.outputs / "saltwatch_map.html"
    if mp.exists():
        srcdoc = html.escape(mp.read_text(), quote=True)
        page = page.replace('<iframe class="map" src="saltwatch_map.html"',
                            f'<iframe class="map" srcdoc="{srcdoc}"')
        page = re.sub(r' <a href="saltwatch_map.html" target="_blank">Open full screen ↗</a>', "", page)
    out = dest or (paths.outputs / "SaltWatchUZ_dashboard.html")
    out.write_text(page)
    print(f"[dashboard] standalone -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out
