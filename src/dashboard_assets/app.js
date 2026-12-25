(function () {
'use strict';
var D = JSON.parse(document.getElementById('sw-data').textContent);
var $ = function (s, r) { return (r || document).querySelector(s); };
var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
var root = document.documentElement;
function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
function css(n) { return getComputedStyle(root).getPropertyValue(n).trim(); }
function pct(x) { return x > 0 && x < 0.01 ? '<1%' : Math.round(x * 100) + '%'; }
function num(n) { return n.toLocaleString('en-US'); }
function signed(x) { return (x < 0 ? '−' : '+') + Math.abs(x).toFixed(3); }

/* ---- theme ---- */
var themeBtn = $('#theme'), themeHooks = [];
function setTheme(t, save) {
  root.setAttribute('data-theme', t);
  if (save) try { localStorage.setItem('soilwatch-theme', t); } catch (e) { /* storage blocked */ }
  var next = t === 'dark' ? 'light' : 'dark';
  themeBtn.setAttribute('aria-label', 'Switch to ' + next + ' theme');
  themeBtn.firstElementChild.textContent = t === 'dark' ? '☀' : '☾';
  themeBtn.lastElementChild.textContent = next === 'dark' ? 'Dark' : 'Light';
  themeHooks.forEach(function (f) { f(); });
}
themeBtn.addEventListener('click', function () { setTheme(root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark', true); });
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', function (e) {
  var saved = null; try { saved = localStorage.getItem('soilwatch-theme'); } catch (x) { /* ignore */ }
  if (!saved) setTheme(e.matches ? 'dark' : 'light');
});
setTheme(root.getAttribute('data-theme') || 'light');

/* ---- tooltips: [data-term] looks up the glossary, [data-tip] is literal text ---- */
var tip = $('#tip'), tipFor = null;
function showTip(t) {
  tipFor = t; tip.textContent = t.dataset.tip || D.terms[t.dataset.term]; tip.hidden = false;
  var r = t.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.max(12, Math.min(r.left + r.width / 2 - w / 2, root.clientWidth - w - 12)) + 'px';
  tip.style.top = (r.top - h - 8 > 4 ? r.top - h - 8 : r.bottom + 8) + 'px';
  t.setAttribute('aria-describedby', 'tip');
}
function hideTip() { if (tipFor) tipFor.removeAttribute('aria-describedby'); tipFor = null; tip.hidden = true; }
var TIPS = '[data-tip],[data-term]';
document.addEventListener('pointerover', function (e) { var t = e.target.closest && e.target.closest(TIPS); if (t) showTip(t); else if (tipFor && tipFor !== document.activeElement) hideTip(); });
document.addEventListener('focusin', function (e) { var t = e.target.closest(TIPS); if (t) showTip(t); else hideTip(); });
document.addEventListener('focusout', hideTip);
document.addEventListener('click', function (e) { var t = e.target.closest('[data-term]'); if (t) showTip(t); });
document.addEventListener('keydown', function (e) { if (e.key === 'Escape') hideTip(); });
addEventListener('scroll', hideTip, { passive: true });

/* ---- tabs, deep links, scrollspy ---- */
var tabs = $$('[role=tab]'), nav = $('.nav'), mapApi = null;
function panelOf(tab) { return document.getElementById(tab.getAttribute('aria-controls')); }
function selectTab(tab) {
  tabs.forEach(function (t) {
    var on = t === tab;
    t.setAttribute('aria-selected', on); t.tabIndex = on ? 0 : -1; panelOf(t).hidden = !on;
    $$('.links a[data-tab="' + t.id + '"]').forEach(function (a) { a.hidden = !on; });
  });
  if (mapApi) mapApi.resize();
  $$('.tbl').forEach(fade); spy();
}
tabs.forEach(function (t, i) {
  t.addEventListener('click', function () { selectTab(t); history.replaceState(null, '', '#' + t.getAttribute('aria-controls')); scrollTo(0, Math.min(scrollY, nav.offsetTop)); });
  t.addEventListener('keydown', function (e) {
    var j = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
    if (j === undefined) return;
    e.preventDefault(); var n = tabs[(j + tabs.length) % tabs.length]; selectTab(n); n.focus();
  });
});
function goHash() {
  var id = decodeURIComponent(location.hash.slice(1)), target = id && document.getElementById(id);
  if (!target) return false;
  var tab = tabs.filter(function (t) { return panelOf(t).contains(target); })[0];
  if (!tab) return false;
  selectTab(tab); if (target !== panelOf(tab)) target.scrollIntoView(); return true;
}
addEventListener('hashchange', goHash);
document.addEventListener('click', function (e) {  // same-hash clicks do not fire hashchange
  var a = e.target.closest('a[href^="#"]'); if (a && a.getAttribute('href') === location.hash) goHash();
});
function spy() {
  nav.classList.toggle('stuck', nav.getBoundingClientRect().top <= 0 && scrollY > 0);
  var links = $$('.links a').filter(function (a) { return !a.hidden; }), cur = links[0];
  links.forEach(function (a) { if ($(a.getAttribute('href')).getBoundingClientRect().top <= nav.offsetHeight + 60) cur = a; });
  if (innerHeight + scrollY >= root.scrollHeight - 4 && scrollY > 0) cur = links[links.length - 1];
  $$('.links a').forEach(function (a) { var on = a === cur; a.classList.toggle('on', on); if (on) a.setAttribute('aria-current', 'location'); else a.removeAttribute('aria-current'); });
}
addEventListener('scroll', spy, { passive: true });

/* ---- tables ---- */
function fade(t) {
  var s = $('.scroll', t);
  t.classList.toggle('fl', s.scrollLeft > 2);
  t.classList.toggle('fr', s.scrollLeft + s.clientWidth < s.scrollWidth - 2);
}
$$('.tbl').forEach(function (t) { $('.scroll', t).addEventListener('scroll', function () { fade(t); }, { passive: true }); });
addEventListener('resize', function () { $$('.tbl').forEach(fade); spy(); });
$$('table.sortable').forEach(function (table) {
  $$('thead th', table).forEach(function (th, col) {
    $('button.sort', th).addEventListener('click', function () {
      var dir = th.getAttribute('aria-sort') === 'descending' ? 'ascending' : th.getAttribute('aria-sort') === 'ascending' ? 'descending' : (col ? 'descending' : 'ascending');
      $$('thead th', table).forEach(function (o) { o.setAttribute('aria-sort', o === th ? dir : 'none'); });
      var body = table.tBodies[0], k = dir === 'ascending' ? 1 : -1;
      $$('tr:not(.base)', body).sort(function (a, b) {
        var x = a.cells[col].dataset.v, y = b.cells[col].dataset.v;
        return k * (col ? (x === '' ? -1 : +x) - (y === '' ? -1 : +y) : x.localeCompare(y));
      }).concat($$('tr.base', body)).forEach(function (r) { body.appendChild(r); });
    });
  });
});
$$('[data-highlight]').forEach(function (b) {
  b.addEventListener('click', function () {
    var on = b.getAttribute('aria-pressed') !== 'true'; b.setAttribute('aria-pressed', on);
    document.getElementById(b.dataset.highlight).classList.toggle('hl', on);
  });
});

/* ---- figures and lightbox ---- */
var box = $('#lightbox'), figs = $$('.figs .open'), at = 0, view = $('.lb-view', box);
function missing(name) { var f = el('div', 'fallback'); f.appendChild(el('b', '', 'Figure unavailable')); f.appendChild(el('span', '', name + ' could not be loaded. The numbers behind it are in the tables on this page.')); return f; }
figs.forEach(function (b, i) {
  var img = $('img', b);
  function broken() { b.dataset.broken = '1'; b.hidden = true; if (!b.nextElementSibling.matches('.fallback')) b.after(missing(b.dataset.title)); }
  img.addEventListener('error', broken); if (img.complete && img.getAttribute('src') && !img.naturalWidth && img.loading !== 'lazy') broken();
  b.addEventListener('click', function () { show(i); box.showModal(); });
});
function zoom(on) { view.classList.toggle('zoom', on); $('#lb-zoom').setAttribute('aria-pressed', on); }
function show(i) {
  at = (i + figs.length) % figs.length; zoom(false);
  var b = figs[at], src = $('img', b); view.textContent = '';
  if (b.dataset.broken) view.appendChild(missing(b.dataset.title));
  else { var im = el('img'); im.alt = src.alt; im.onerror = function () { view.textContent = ''; view.appendChild(missing(b.dataset.title)); }; im.src = src.src; view.appendChild(im); }
  $('#lb-title').textContent = b.dataset.title + ' (' + (at + 1) + ' of ' + figs.length + ')'; $('.lb-cap', box).textContent = src.alt;
}
if (figs.length) {
  $('#lb-prev').addEventListener('click', function () { show(at - 1); });
  $('#lb-next').addEventListener('click', function () { show(at + 1); });
  $('#lb-close').addEventListener('click', function () { box.close(); });
  $('#lb-zoom').addEventListener('click', function () { zoom(!view.classList.contains('zoom')); });
  view.addEventListener('click', function (e) { if (e.target.tagName === 'IMG') zoom(!view.classList.contains('zoom')); });
  box.addEventListener('click', function (e) { if (e.target === box) box.close(); });
  box.addEventListener('keydown', function (e) {
    if (view.classList.contains('zoom') && document.activeElement === view) return;  // arrows pan
    if (e.key === 'ArrowRight') show(at + 1); if (e.key === 'ArrowLeft') show(at - 1);
  });
  box.addEventListener('close', function () { figs[at].focus(); });
}

/* ---- explore: state shared by map, side panel and CSV ---- */
var state = { basin: 'all', layer: 'ref', index: (D.change ? Object.keys(D.change.indices)[0] : null), base: 'sat' };
var names = Object.keys(D.basins), P = D.points, N = P.lat.length;
var CLS = D.classes.map(function (c) { return c.color; });
var ERRN = ['Correct', 'Over-predicted (higher class)', 'Under-predicted (lower class)'];
function err(i) { return P.pred[i] === P.ref[i] ? 0 : P.pred[i] > P.ref[i] ? 1 : 2; }
function errCol() { return ['#9c9c9c', '#ec4647', '#257de0']; }
function bin(v) { var z = v / D.change.indices[state.index].sd; return z < -1.5 ? 0 : z < -0.5 ? 1 : z <= 0.5 ? 2 : z <= 1.5 ? 3 : 4; }
function binCol() { return ['--dn2', '--dn1', '--mid', '--up1', '--up2'].map(css); }
function legendItems() {
  if (state.layer === 'err') return ERRN.map(function (n, i) { return [n, errCol()[i]]; });
  if (state.layer === 'chg') return D.change.bins.map(function (n, i) { return [n, binCol()[i]]; });
  return D.classes.map(function (c) { return ['Class ' + c.code + ': ' + c.name, c.color]; });
}
function agg(basin) {
  var a = { n: 0, ref: CLS.map(function () { return 0; }), pred: CLS.map(function () { return 0; }), err: [0, 0, 0], bins: [0, 0, 0, 0, 0], nchg: 0 };
  var b = names.indexOf(basin), ch = state.index && P.change[state.index];
  for (var i = 0; i < N; i++) if (b < 0 || P.basin[i] === b) {
    a.n++; a.ref[P.ref[i]]++; if (P.pred[i] !== null) { a.pred[P.pred[i]]++; a.err[err(i)]++; }
    if (ch && ch[i] !== null) { a.nchg++; a.bins[bin(ch[i])]++; }
  }
  return a;
}
function stack(counts, labels, cols) {
  var tot = counts.reduce(function (x, y) { return x + y; }, 0), s = el('div', 'stack');
  s.setAttribute('role', 'img');
  s.setAttribute('aria-label', labels.map(function (l, i) { return l + ' ' + num(counts[i]) + ' (' + pct(counts[i] / tot) + ')'; }).join('; '));
  counts.forEach(function (c, i) {
    if (!c) return; var x = el('i'), sh = c / tot; x.style.flex = c + ' 1 0'; x.style.background = cols[i];
    if (sh >= 0.16) { x.textContent = pct(sh); x.className = 'lab ' + ink(cols[i]); }
    x.dataset.tip = labels[i] + ': ' + num(c) + ' points (' + pct(sh) + ')'; s.appendChild(x);
  });
  return s;
}
function ink(hex) {
  var c = [1, 3, 5].map(function (k) { var v = parseInt(hex.substr(k, 2), 16) / 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); });
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] > 0.18 ? 'dark' : 'lite';
}
function rows(list) {
  var d = el('dl', 'rows');
  list.forEach(function (r) { var w = el('div'); w.appendChild(el('dt', '', r[0])); var v = el('dd'); if (r[1].nodeType) v.appendChild(r[1]); else v.textContent = r[1]; w.appendChild(v); d.appendChild(w); });
  return d;
}
function side() {
  var s = $('#side'), a = agg(state.basin), b = D.basins[state.basin], names4 = D.classes.map(function (c) { return 'Class ' + c.code + ', ' + c.name; });
  s.textContent = '';
  s.appendChild(el('h3', '', b ? b.name : 'All three basins'));
  s.appendChild(el('p', 'muted', num(a.n) + ' sample points in ' + (b ? b.blocks : D.blocks) + ' spatial blocks. ' + (b ? b.role : 'Choose a basin to zoom in and see its details.')));
  if (state.layer === 'chg') {
    var ix = D.change.indices[state.index];
    s.appendChild(el('h4', '', ix.name + ': ' + D.change.from + ' → ' + D.change.to));
    s.appendChild(stack(a.bins, D.change.bins, binCol()));
    s.appendChild(rows(D.change.bins.map(function (n, i) { return [n, num(a.bins[i]) + ' (' + pct(a.bins[i] / (a.nchg || 1)) + ')']; }))).style.marginTop = '10px';
    s.appendChild(el('p', 'muted', 'This is change in what the satellite measured. It is not measured change in salinity: there is no ' + D.change.to + ' salinity map to compare with.')).style.marginTop = '12px';
    return;
  }
  s.appendChild(el('h4', '', 'Reference map, ' + D.refYear)); s.appendChild(stack(a.ref, names4, CLS));
  s.appendChild(el('h4', '', 'Model prediction from ' + D.imgYear + ' imagery')); s.appendChild(stack(a.pred, names4, CLS));
  s.appendChild(el('h4', '', 'Does the model match the reference?'));
  if (b) {
    var m = b.metric, list = [['Points where they agree', pct(a.err[0] / a.n)], ['Always guessing the most common class', pct(Math.max.apply(null, a.ref) / a.n)]];
    if (m) list.push(['Macro F1', m.value.toFixed(3)], ['Random guessing', m.chance.toFixed(3)], ['Difference', el('span', 'pill ' + m.status, signed(m.delta) + ' vs. chance')]);
    s.appendChild(rows(list)); s.appendChild(el('p', 'muted', b.test)).style.marginTop = '10px';
  } else {
    s.appendChild(rows(names.map(function (k) { var m = D.basins[k].metric; return [D.basins[k].name + ' macro F1', m ? el('span', 'pill ' + m.status, m.value.toFixed(3) + ' (' + signed(m.delta) + ')') : '–']; })));
    s.appendChild(el('p', 'muted', 'Brackets show the difference from random guessing. Each basin is tested in a different way, so the scores are not pooled.')).style.marginTop = '10px';
  }
}
function legend() {
  var l = $('#maplegend'); l.textContent = '';
  legendItems().forEach(function (x) { var k = el('span', 'key'), s = el('span', 'sw dot'); s.style.background = x[1]; k.appendChild(s); k.appendChild(document.createTextNode(x[0])); l.appendChild(k); });
  var n = $('#mapnote'), t = { pred: 'Model output. Not reliable enough to use as a salinity map.', chg: 'Change in satellite signal, not in measured salinity.' }[state.layer];
  n.hidden = !t; n.textContent = t || '';
}
function render() {
  $$('[data-basin]').forEach(function (b) { b.setAttribute('aria-pressed', b.dataset.basin === state.basin); });
  $$('[data-layer]').forEach(function (b) { b.setAttribute('aria-pressed', b.dataset.layer === state.layer); });
  var g = $('#index-group'); if (g) g.hidden = state.layer !== 'chg';
  side(); legend(); if (mapApi) mapApi.paint();
}
function setBasin(b) { state.basin = b; render(); if (mapApi) mapApi.fit(); }
$$('[data-basin]').forEach(function (b) { b.addEventListener('click', function () { setBasin(b.dataset.basin); }); });
$$('[data-layer]').forEach(function (b) { b.addEventListener('click', function () { state.layer = b.dataset.layer; render(); }); });
var ixSel = $('#index'); if (ixSel) ixSel.addEventListener('change', function () { state.index = ixSel.value; render(); });
$('#base').addEventListener('change', function (e) { state.base = e.target.value; if (mapApi) mapApi.base(); });
themeHooks.push(function () { render(); if (mapApi) mapApi.base(); });

$('#csv').addEventListener('click', function () {
  var out = [['basin', 'measure', 'category', 'value']];
  (state.basin === 'all' ? names : [state.basin]).forEach(function (k) {
    var a = agg(k), b = D.basins[k], add = function (m, c, v) { out.push([b.name, m, c, v]); };
    add('sample points', '', a.n); add('spatial blocks', '', b.blocks);
    D.classes.forEach(function (c, i) { add('reference class count ' + D.refYear, c.code + ' ' + c.name + ' (' + c.ec + ' dS/m)', a.ref[i]); });
    D.classes.forEach(function (c, i) { add('predicted class count', c.code + ' ' + c.name, a.pred[i]); });
    ERRN.forEach(function (n, i) { add('prediction result count', n, a.err[i]); });
    if (b.metric) { add('macro F1', b.test, b.metric.value); add('macro F1, 95% CI low', b.test, b.metric.lo); add('macro F1, 95% CI high', b.test, b.metric.hi); add('macro F1 of random guessing', b.test, b.metric.chance); }
    if (D.change) Object.keys(D.change.indices).forEach(function (ix) {
      var v = D.change.indices[ix]; D.change.bins.forEach(function (n, i) { add(v.name + ' change ' + D.change.from + ' to ' + D.change.to + ' (satellite signal), points', n, v.basins[k].bins[i]); });
      add(v.name + ' median change', '', v.basins[k].median);
    });
  });
  var text = out.map(function (r) { return r.map(function (c) { return '"' + String(c).replace(/"/g, '""') + '"'; }).join(','); }).join('\r\n');
  var a = el('a'); a.href = URL.createObjectURL(new Blob(['\ufeff' + text], { type: 'text/csv' })); a.download = 'soilwatch_summary_' + state.basin + '.csv';
  document.body.appendChild(a); a.click(); a.remove(); setTimeout(function () { URL.revokeObjectURL(a.href); }, 1000);
});

/* ---- map ---- */
function makeMap() {
  var box = $('#mapview'), hint = $('#maphint');
  var full = L.latLngBounds([D.view[0], D.view[1]]), touch = matchMedia('(pointer: coarse)').matches;
  var m = L.map(box, { scrollWheelZoom: false, dragging: !touch, zoomControl: false, preferCanvas: true, minZoom: 4, maxZoom: 17, zoomSnap: 0.25, maxBounds: full.pad(0.4) });
  m.setView(full.getCenter(), 6);                                    // layers need a view before they are added
  L.control.zoom({ position: 'topright' }).addTo(m); L.control.scale({ imperial: false }).addTo(m);
  m.attributionControl.setPrefix(false);
  var url = 'https://server.arcgisonline.com/ArcGIS/rest/services/', tiles = null, tileOk = false;
  function base() {
    if (tiles) tiles.remove();
    var dark = root.getAttribute('data-theme') === 'dark', sat = state.base === 'sat';
    tiles = L.tileLayer(url + (sat ? 'World_Imagery' : 'Canvas/World_' + (dark ? 'Dark' : 'Light') + '_Gray_Base') + '/MapServer/tile/{z}/{y}/{x}',
      { maxNativeZoom: sat ? 17 : 16, maxZoom: 17, attribution: sat ? 'Imagery © Esri, Maxar, Earthstar Geographics' : 'Tiles © Esri, HERE, Garmin, OpenStreetMap contributors' }).addTo(m);
    var status = $('#mapstatus'); tileOk = false;
    tiles.on('tileload', function () { tileOk = true; status.hidden = true; });
    tiles.on('tileerror', function () { if (!tileOk) status.hidden = false; });
    if (outline) outline.setStyle({ color: sat || dark ? '#fff' : '#333' });
  }
  var outline = null;
  if (D.regions) L.geoJSON(D.regions, { interactive: false, style: { color: '#9aa7b5', weight: 1, opacity: 0.7, fill: false } }).addTo(m);
  if (D.country) outline = L.geoJSON(D.country, { interactive: false, style: { color: '#fff', weight: 2.2, fill: false } }).addTo(m);
  names.forEach(function (k) {
    var b = D.basins[k], bb = L.latLngBounds([b.box[1], b.box[0]], [b.box[3], b.box[2]]);
    L.rectangle(bb, { color: '#ffb84d', weight: 2.5, fill: false, interactive: false }).addTo(m);
    var mk = L.marker([b.box[3], b.box[0]], { keyboard: true, title: 'Zoom to ' + b.name, alt: 'Zoom to ' + b.name, icon: L.divIcon({ className: '', iconSize: [90, 24], iconAnchor: [0, 28], html: '<span class="bl"></span>' }) }).addTo(m);
    mk.getElement().firstChild.textContent = b.name; mk.on('click', function () { setBasin(k); });
  });
  var order = []; for (var i = 0; i < N; i++) order.push(i);
  order.sort(function (a, b) { return P.ref[a] - P.ref[b]; });       // rare high classes on top
  var R = L.canvas({ padding: 0.5 }), marks = [];
  order.forEach(function (i) { marks[i] = L.circleMarker([P.lat[i], P.lon[i]], { renderer: R, radius: 4, weight: 1, color: '#fff', fillOpacity: 0.95 }).bindPopup(function () { return popup(i); }).addTo(m); });
  function popup(i) {
    var d = el('div'), c = function (v) { return v === null ? '–' : v + ', ' + D.classes[v].name; };
    d.appendChild(el('b', '', D.basins[names[P.basin[i]]].name));
    var l = [['Reference', c(P.ref[i])], ['Predicted', c(P.pred[i])]]; if (P.pred[i] !== null) l.push(['Result', ERRN[err(i)]]);
    if (D.change) Object.keys(D.change.indices).forEach(function (k) { var v = P.change[k][i]; if (v !== null) l.push([D.change.indices[k].name + ' change', signed(v)]); });
    l.push(['Location', P.lat[i].toFixed(4) + '°N, ' + P.lon[i].toFixed(4) + '°E']); d.appendChild(rows(l)); return d;
  }
  function paint() {
    var ec = errCol(), bc = binCol();
    for (var i = 0; i < N; i++) {
      var ch = state.layer === 'chg' ? P.change[state.index][i] : 0;
      marks[i].setStyle({ fillColor: state.layer === 'ref' ? CLS[P.ref[i]] : P.pred[i] === null && state.layer !== 'chg' ? '#666' : state.layer === 'pred' ? CLS[P.pred[i]] : state.layer === 'err' ? ec[err(i)] : ch === null ? '#666' : bc[bin(ch)] });
    }
  }
  function fit() {
    var b = D.basins[state.basin];
    m.fitBounds(b ? [[b.box[1], b.box[0]], [b.box[3], b.box[2]]] : full, { padding: b ? [26, 26] : [4, 4], animate: !matchMedia('(prefers-reduced-motion: reduce)').matches });
  }
  function active(on) { m.scrollWheelZoom[on ? 'enable' : 'disable'](); if (touch) m.dragging[on ? 'enable' : 'disable'](); hint.hidden = on; }
  hint.textContent = touch ? 'Tap the map to move it' : 'Click the map to zoom with the scroll wheel';
  box.addEventListener('focusin', function () { active(true); }); m.on('click popupopen', function () { active(true); });
  box.addEventListener('mousedown', function () { active(true); });
  box.addEventListener('mouseleave', function () { if (!touch) active(false); });
  document.addEventListener('pointerdown', function (e) { if (!box.contains(e.target)) active(false); });
  box.addEventListener('focusout', function (e) { if (!box.contains(e.relatedTarget)) active(false); });
  base(); fit(); active(false);
  return { paint: paint, fit: fit, base: base, resize: function () { if (box.offsetWidth) { m.invalidateSize(); } } };
}
try { mapApi = makeMap(); } catch (e) {
  console.error('SoilWatch map:', e);
  var mv = $('#mapview'); mv.className = 'map fallback'; mv.textContent = ''; $('#maphint').hidden = true;
  mv.appendChild(el('b', '', 'The map could not start')); mv.appendChild(el('span', '', 'The basin buttons, statistics and CSV download still work.'));
}
/* ---- latest satellite conditions: live.json is refreshed by a GitHub Actions job in the website repo ---- */
var LIVE = [['NDVI', 'Greenness (NDVI)'], ['SI1', 'Soil brightness (SI1)'], ['NDSI_SWIR', 'SWIR index (NDSI_SWIR)']];
function day(iso, back) {
  var d = new Date(iso.slice(0, 10) + 'T00:00:00Z'); if (back) d.setUTCDate(d.getUTCDate() - back);
  return d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
}
function liveTable(d) {
  var box = $('#livebox'), t = el('table'), h = el('tr'), body = el('tbody'), head = el('thead'), scroll = el('div', 'scroll'), wrap = el('div', 'tbl');
  var w = d.windows, span = function (x) { return day(x[0]) + ' to ' + day(x[1], 1); };
  var cap = el('p', 'muted', 'Middle (median) value across cropland, ' + span(w.now) + '. In brackets: change from ' + span(w.before) + '.');
  ['Basin'].concat(LIVE.map(function (i) { return i[1]; }), ['Latest clear image', 'Cropland seen']).forEach(function (x) { var c = el('th', '', x); c.scope = 'col'; h.appendChild(c); });
  Object.keys(d.basins).forEach(function (b) {
    var r = d.basins[b], tr = el('tr'), th = el('th', '', b.charAt(0).toUpperCase() + b.slice(1)); th.scope = 'row'; tr.appendChild(th);
    LIVE.forEach(function (i) {
      var v = r.values && r.values[i[0]], c = el('td', '', v ? v.now.toFixed(3).replace('-', '−') : 'Too cloudy');
      if (v) c.appendChild(el('span', 'ci', '(' + signed(v.now - v.before) + ')'));
      tr.appendChild(c);
    });
    tr.appendChild(el('td', '', r.latest_clear ? day(r.latest_clear) : 'None')); tr.appendChild(el('td', '', pct(r.share)));
    body.appendChild(tr);
  });
  head.appendChild(h); t.appendChild(head); t.appendChild(body); scroll.appendChild(t); wrap.appendChild(scroll);
  var when = new Date(d.checked).toLocaleString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit', timeZone: 'Asia/Tashkent' });
  var old = (Date.now() - new Date(d.checked)) / 864e5, note = el('p', 'muted', 'Last checked ' + when + ' (Tashkent time). Checked about every 2 hours, but new images arrive only every few days. Cropland seen: fields with at least one view free of cloud and snow in both years.');
  note.style.margin = '10px 0 0'; box.textContent = '';
  if (old > 2) { var a = el('p', 'pill warn', 'These numbers are ' + Math.floor(old) + ' days old'); a.style.margin = '0 0 10px'; box.appendChild(a); }
  t.setAttribute('aria-label', 'Latest satellite conditions by basin');
  scroll.addEventListener('scroll', function () { fade(wrap); }, { passive: true });
  box.appendChild(cap); box.appendChild(wrap); box.appendChild(note); fade(wrap);
}
if (/^https?:$/.test(location.protocol)) fetch('live.json', { cache: 'no-cache' }).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); }).then(liveTable)
  .catch(function (e) { console.error('SoilWatch live:', e); $('#livebox').firstElementChild.textContent = 'The latest satellite numbers could not load. Everything else on this page still works.'; });
render();
if (!goHash()) selectTab(tabs[0]);
if (mapApi) mapApi.fit();
})();
