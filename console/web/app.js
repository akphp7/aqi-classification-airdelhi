import { NAMES, LIMITS, CATS, color, category, el, svg, text, line } from "./scale.js";
import { renderResearch } from "./research.js";

const $ = s => document.querySelector(s);
const INK = "#15191e", SOFT = "#59626d", LINE = "#dde1e5";
const KM_LAT = 111, KM_LON = 111 * Math.cos(28.6 * Math.PI / 180);

const [meta, buf] = await Promise.all([
  fetch("api/meta").then(r => r.json()), fetch("api/month").then(r => r.arrayBuffer())]);
const N = meta.cells.length, T = meta.hours, data = new Int16Array(buf);
const at = (k, t, c) => data[(k * T + t) * N + c];              // layers: see server.py
const [READ, EST, LOW, HIGH, CLASS, CHANCE] = [0, 1, 2, 3, 4, 4]; // chance of category k is layer CHANCE + k
const value = (t, c) => at(0, t, c) >= 0 ? at(0, t, c) : at(1, t, c);
const km = (a, b) => Math.hypot((a[0] - b[0]) * KM_LAT, (a[1] - b[1]) * KM_LON);
const classOf = (t, c) => at(READ, t, c) >= 0 ? category(at(READ, t, c)) : at(CLASS, t, c);  // measured, else predicted
const chance = (t, c, k) => k < 1 ? 0 : Math.max(0, at(CHANCE + k, t, c));
const sureOf = (t, c) => chance(t, c, at(CLASS, t, c));
const ALERT = Math.round(meta.alert_level * 100);
const alerted = (t, c) => at(READ, t, c) < 0 && chance(t, c, 5) >= ALERT;               // no sensor, probably Severe
const tests = meta.results.hidden.tests;
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

// Every cell is named after its closest known area, with distance and direction when it isn't in it.
const place = meta.cells.map(c => {
  const [name, la, lo] = meta.areas.reduce((a, b) => km(c, b.slice(1)) < km(c, a.slice(1)) ? b : a), d = km(c, [la, lo]);
  const way = ["east", "north-east", "north", "north-west", "west", "south-west", "south", "south-east"][(Math.round(Math.atan2((c[0] - la) * KM_LAT, (c[1] - lo) * KM_LON) / (Math.PI / 4)) + 8) % 8];
  return { name, full: d <= 1.2 ? name : `${d.toFixed(d < 10 ? 1 : 0)} km ${way} of ${name}`, far: d > 2 };
});

const cityMean = Array.from({ length: T }, (_, t) => {
  let s = 0, n = 0; for (let c = 0; c < N; c++) { const v = value(t, c); if (v >= 0) { s += v; n++; } }
  return n ? s / n : null;
});

// ---------------------------------------------------------------- state
const cp = meta.areas.find(a => a[0] === "Connaught Place").slice(1), home = meta.cells.reduce((b, c, i) => km(c, cp) < km(meta.cells[b], cp) ? i : b, 0);
const q = new URLSearchParams(location.hash.slice(1));
const state = {
  view: ["explore", "predict", "outage", "network", "research"].includes(q.get("view")) ? q.get("view") : "explore",
  t: Math.min(T - 1, Math.max(0, +(q.get("t") ?? 5 * 24 + 15) || 0)),
  cell: Math.min(N - 1, Math.max(0, +(q.get("cell") ?? home) || 0)),
  shade: "category", edits: {}, mode: "area", radius: 3, share: 50, seed: 1, center: [28.632, 77.27], sensors: 10, playing: false,
};
let saveTimer;
const save = () => { clearTimeout(saveTimer); saveTimer = setTimeout(() => history.replaceState(null, "", `#view=${state.view}&t=${state.t}&cell=${state.cell}`), 250); };

// ------------------------------------------------------------------ map
const square = ([la, lo]) => [[lo - .0051, la - .0045], [lo + .0051, la - .0045], [lo + .0051, la + .0045], [lo - .0051, la + .0045], [lo - .0051, la - .0045]];
const fc = features => ({ type: "FeatureCollection", features });
const map = new maplibregl.Map({
  container: "map", fadeDuration: 0, bounds: [[77.095, 28.472], [77.335, 28.705]], fitBoundsOptions: { padding: innerWidth > 1180 ? { top: 26, bottom: 26, left: 345, right: 236 } : innerWidth > 760 ? { top: 70, bottom: 26, left: 20, right: 236 } : 20 }, minZoom: 9, maxZoom: 14, dragRotate: false, pitchWithRotate: false, attributionControl: false,
  style: {
    version: 8,
    sources: {
      cells: { type: "geojson", data: fc(meta.cells.map((c, id) => ({ type: "Feature", id, properties: {}, geometry: { type: "Polygon", coordinates: [square(c)] } }))) },
      points: { type: "geojson", data: fc(meta.cells.map(([la, lo], id) => ({ type: "Feature", id, properties: {}, geometry: { type: "Point", coordinates: [lo, la] } }))) },
      links: { type: "geojson", data: fc([]) }, circle: { type: "geojson", data: fc([]) },
    },
    layers: [
      { id: "ground", type: "background", paint: { "background-color": "#eceff1" } },
      { id: "fill", type: "fill", source: "cells", paint: { "fill-color": ["to-color", ["coalesce", ["feature-state", "color"], "#fff"]], "fill-opacity": ["case", ["boolean", ["feature-state", "on"], false], .77, 0], "fill-antialias": false } },
      { id: "empty", type: "line", source: "cells", paint: { "line-color": "#9aa4ae", "line-width": ["case", ["boolean", ["feature-state", "none"], false], .7, 0] } },
      { id: "alert", type: "line", source: "cells", paint: { "line-color": "#2a0f24", "line-width": ["case", ["boolean", ["feature-state", "alert"], false], 1.6, 0], "line-dasharray": [2, 1.2] } },
      { id: "circle", type: "line", source: "circle", paint: { "line-color": INK, "line-width": 2 } },
      { id: "links", type: "line", source: "links", paint: { "line-color": INK, "line-width": 1.4 } },
      { id: "dots", type: "circle", source: "points", paint: {
        "circle-radius": ["interpolate", ["linear"], ["zoom"], 9, 2.2, 11, 4.6, 13, 10], "circle-color": ["to-color", ["coalesce", ["feature-state", "color"], "#fff"]],
        "circle-stroke-color": "#fff", "circle-stroke-width": ["interpolate", ["linear"], ["zoom"], 9, 1, 11, 1.9, 13, 3],
        "circle-opacity": ["case", ["boolean", ["feature-state", "dot"], false], 1, 0], "circle-stroke-opacity": ["case", ["boolean", ["feature-state", "dot"], false], 1, 0] } },
      { id: "picked", type: "line", source: "cells", paint: { "line-color": INK, "line-width": ["case", ["boolean", ["feature-state", "picked"], false], 3, 0] } },
    ],
  },
});
map.addControl(new maplibregl.AttributionControl({ compact: true }), "bottom-right");
map.touchZoomRotate.disableRotation();
map.on("error", () => {});                                      // tiles may be offline; the data still draws
await new Promise(r => map.isStyleLoaded() ? r() : map.once("styledata", r));

// Streets come from OpenFreeMap (no key needed): ground and roads go under the
// colours, place names over them. If it can't be reached, the map stays plain.
async function addStreets() {
  const style = await (await fetch("https://tiles.openfreemap.org/styles/positron")).json();
  map.setGlyphs(style.glyphs);
  map.addSource("openmaptiles", style.sources.openmaptiles);
  for (const layer of style.layers) {
    if (layer.source !== "openmaptiles" || /shield|airport|ice|glacier/.test(layer.id)) continue;
    const name = layer.type === "symbol";
    if (name) {
      layer.layout = { ...layer.layout }; delete layer.layout["icon-image"];
      layer.paint = { ...layer.paint, "text-color": "#2b323a", "text-halo-color": "rgba(255,255,255,.88)", "text-halo-width": 1.5, "text-halo-blur": .3 };
    }
    map.addLayer(layer, name ? "circle" : "fill");
  }
}
addStreets().catch(() => {});

let markers = [];
const pin = (cell, node, offset) => { const [la, lo] = meta.cells[cell]; markers.push(new maplibregl.Marker({ element: node, offset }).setLngLat([lo, la]).addTo(map)); };
const node = (cls, html) => Object.assign(document.createElement("div"), { className: cls, innerHTML: html });
const clearPins = () => { markers.forEach(m => m.remove()); markers = []; };
const setSource = (id, features) => map.getSource(id)?.setData(fc(features));

function paint(result, part = 0) {
  const { t, view, shade } = state, kept = result && new Set(result.kept), out = view === "outage";
  for (let c = 0; c < N; c++) {
    let v = value(t, c); const k = v < 0 ? -1 : classOf(t, c);
    if (part && v >= 0 && t + 1 < T) { const n = value(t + 1, c); if (n >= 0) v += (n - v) * part; }
    const s = { color: k < 0 ? "#fff" : shade === "category" ? CATS[k] : color(v), on: v >= 0 && !out, none: v < 0 && !out, picked: !out && c === state.cell,
      alert: !out && alerted(t, c), dot: out ? !!kept?.has(c) : at(READ, t, c) >= 0 };
    map.setFeatureState({ source: "cells", id: c }, s); map.setFeatureState({ source: "points", id: c }, s);
  }
}

function neighbours(t, cell, n = 3) {
  const used = [10, 11, 12].map(k => at(k, t, cell));  // the sensors the model used
  if (n === 3 && used[0] >= 0) return used.map(c => ({ c, v: at(0, t, c), d: km(meta.cells[c], meta.cells[cell]) }));
  const out = [];
  for (let c = 0; c < N; c++) if (c !== cell && at(0, t, c) >= 0) out.push({ c, v: at(0, t, c), d: km(meta.cells[c], meta.cells[cell]) });
  return out.sort((a, b) => a.d - b.d).slice(0, n);
}

const hover = $("#hover");
map.on("mousemove", e => {
  const f = map.queryRenderedFeatures(e.point, { layers: ["fill"] })[0], v = f ? value(state.t, f.id) : -1;
  hover.hidden = !f || state.view === "outage" || (state.view === "network" && !net); if (hover.hidden) return;
  hover.style.transform = `translate(${Math.min(e.point.x + 14, map.getContainer().clientWidth - 230)}px,${e.point.y + 16}px)`;
  if (state.view === "network") { const k = net.category[f.id]; hover.innerHTML = `<b>${k < 0 ? "Too far to classify" : NAMES[k]}</b> ${k < 0 ? "" : net.kept.includes(f.id) ? "measured" : "predicted"}<br>${place[f.id].full}`; return; }
  hover.innerHTML = `<b>${v < 0 ? "Too far to classify" : NAMES[classOf(state.t, f.id)]}</b> ${v < 0 ? "" : at(READ, state.t, f.id) >= 0 ? `measured, ${v}` : `predicted, ${sure(sureOf(state.t, f.id))}`}<br>${place[f.id].full}`;
});
map.on("mouseout", () => { hover.hidden = true; });
map.on("movestart", e => { if (e.originalEvent) $("#intro").hidden = true; });

map.on("click", e => {
  $("#intro").hidden = true;
  if (state.view === "network") return;
  if (state.view === "outage") {
    if (state.mode !== "area") return;
    state.center = [e.lngLat.lat, e.lngLat.lng]; return render();
  }
  const f = map.queryRenderedFeatures(e.point, { layers: ["fill"] })[0];
  if (f) { state.cell = f.id; state.edits = {}; render(); }
});

// -------------------------------------------------------------- explore
const sure = p => p >= 99 ? "almost certain" : `${p}% sure`;

function rangeBar(lo, hi, v, measured) {
  const W = 330, x = a => Math.min(a, 500) / 500 * W, stops = [0, ...LIMITS, 500], mids = [15, 45, 75, 105, 185, 340];
  return svg(W, 56, [
    ...mids.map((m, i) => el("rect", { x: x(stops[i]) + (i ? 1 : 0), y: 22, width: x(stops[i + 1]) - x(stops[i]) - 1, height: 9, fill: color(m) })),
    lo >= 0 ? line(x(lo), 14, x(hi), 14, INK, 2) + line(x(lo), 7, x(lo), 21, INK, 2) + line(x(hi), 7, x(hi), 21, INK, 2) : "",
    el("circle", { cx: x(v), cy: 14, r: 4.5, fill: measured ? "#fff" : INK, stroke: INK, "stroke-width": 2 }),
    ...[0, 120, 250, 500].map(a => text(x(a), 48, a === 500 ? "500+" : a, { "text-anchor": a === 0 ? "start" : a === 500 ? "end" : "middle" })),
  ], `PM2.5 ${v}, likely between ${lo} and ${hi}`);
}

function dayChart(cell) {
  const W = 330, H = 150, d0 = Math.floor(state.t / 24) * 24, hrs = [...Array(24).keys()];
  const top = Math.max(100, ...hrs.map(h => Math.max(at(3, d0 + h, cell), at(0, d0 + h, cell)))) * 1.05;
  const step = [50, 100, 200, 400].find(s => top / s <= 3.6) ?? 400;
  const x = h => 34 + h * (W - 40) / 23, y = v => H - 24 - v / top * (H - 34);
  const runs = []; let run = null;
  hrs.forEach(h => { if (at(1, d0 + h, cell) >= 0) { run ? run.push(h) : runs.push(run = [h]); } else run = null; });
  const path = (a, k) => a.map(h => `${x(h).toFixed(1)},${y(at(k, d0 + h, cell)).toFixed(1)}`);
  return svg(W, H, [
    ...Array.from({ length: Math.floor(top / step) + 1 }, (_, i) => i * step).map(v => line(34, y(v), W, y(v), LINE) + text(28, y(v) + 4.5, v, { "text-anchor": "end" })),
    ...runs.map(a => el("polygon", { points: [...path(a, 3), ...path(a, 2).reverse()].join(" "), fill: "#d3d9de" }) + el("polyline", { points: path(a, 1).join(" "), fill: "none", stroke: INK, "stroke-width": 1.8, "stroke-linejoin": "round" })),
    line(x(state.t % 24), 4, x(state.t % 24), H - 24, SOFT, 1, { "stroke-dasharray": "2 3" }),
    ...hrs.filter(h => at(0, d0 + h, cell) >= 0).map(h => el("circle", { cx: x(h), cy: y(at(0, d0 + h, cell)), r: 4.4, fill: color(at(0, d0 + h, cell)), stroke: INK, "stroke-width": 1.4 })),
    ...[0, 6, 12, 18, 23].map(h => text(x(h), H - 5, `${String(h).padStart(2, 0)}:00`, { "text-anchor": h === 23 ? "end" : h ? "middle" : "start" })),
  ], "Estimates and readings for this cell over the day");
}

const chanceBars = (p, k) => `<table class="chances">${[1, 2, 3, 4, 5].map(i => `<tr${i === k ? ' class="top"' : ""}><td>${NAMES[i]}</td><td><i style="width:${Math.max(p[i], .6)}%;background:${CATS[i]}"></i></td><td>${Math.round(p[i])}%</td></tr>`).join("")}</table>`;
const verdict = (k, small) => `<p class="verdict"><i style="background:${CATS[k]}"></i><b>${NAMES[k]}</b></p><p class="sub">${small}</p>`;

function linkUp(cell, near) {
  const [la, lo] = meta.cells[cell];
  setSource("links", near.map(n => ({ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: [[lo, la], [...meta.cells[n.c]].reverse()] } })));
  clearPins(); if (state.playing) return;
  let last = -1e9;                                              // keep the tags from covering each other
  near.map(n => ({ ...n, ll: [...meta.cells[n.c]].reverse() })).map(n => ({ ...n, y: map.project(n.ll).y })).sort((a, b) => a.y - b.y).forEach(n => {
    const y = last = Math.max(n.y - 6, last + 25); pin(n.c, node("chip", n.v), [n.ll[0] >= lo ? 26 : -26, y - n.y]);
  });
}

function explore() {
  const { t, cell } = state, r = at(READ, t, cell), e = at(EST, t, cell), near = neighbours(t, cell);
  setSource("circle", []); linkUp(cell, e >= 0 ? near : []);
  const head = `<h2 class="place">${place[cell].full}</h2>`, day = `<section><h2>PM2.5 here today</h2>${dayChart(cell)}<p class="fine">Line: estimate, made without this square's own sensor. Dots: what the sensor read.</p></section>`;
  if (r < 0 && e < 0) {
    $("#panel").innerHTML = head + `<p class="score" style="margin-top:12px">${!near.length ? "No sensors were reporting in this hour." : near[0].d > meta.max_km ? `Not classified. The nearest working sensor is ${near[0].d.toFixed(1)} km away, too far to trust.` : "Not classified. Too few sensors were reporting in this hour."}</p>${day}`;
    return;
  }
  const measured = r >= 0, k = classOf(t, cell), guess = at(CLASS, t, cell), p = [0, 1, 2, 3, 4, 5].map(i => chance(t, cell, i));
  const usual = e >= 0 ? category(e) : -1, severe = alerted(t, cell);
  $("#panel").innerHTML = head + verdict(k, measured ? `Measured: ${r} µg/m³ of PM2.5` : `Predicted, ${sure(p[guess])}`) + (severe ? `<p class="alarm">Severe alert: ${p[5]}% chance, and no sensor here</p>` : "") + (e < 0 ? "" : `
    <section><h2>${measured ? `Without its sensor, it would be classed as ${NAMES[guess]}` : "Chance of each category"}</h2>${chanceBars(p, guess)}
      ${measured && guess !== k ? `<p class="fine">That would have been wrong here.</p>` : ""}</section>
    <section><h2>PM2.5 estimate: ${e} µg/m³</h2>${rangeBar(at(LOW, t, cell), at(HIGH, t, cell), measured ? r : e, measured)}
      <p class="fine">Likely ${at(LOW, t, cell)} to ${at(HIGH, t, cell)}.${usual !== guess ? ` Going by this number alone, it would be ${NAMES[usual]}. The two methods disagree here.` : ""}</p></section>
    <section><button class="solid" data-go="predict">Change the inputs</button></section>`) + day + (e < 0 ? "" : `
    <section><h2>Nearest sensors</h2><table class="near">${near.map(n => `<tr><td><i style="background:${CATS[category(n.v)]}"></i>${place[n.c].name}<small>${n.d.toFixed(1)} km away</small></td><td>${n.v}</td></tr>`).join("")}</table></section>`);
}

// ------------------------------------------------------------- predict
// One row of inputs in, one category out. Sliders change the row.
function predictShell() {
  const { t, cell } = state, id = `predict${t}-${cell}`;
  if ($("#panel").dataset.kind === id) return;
  $("#panel").dataset.kind = id;
  const slide = (key, name, note, v, min, max, unit) => `<label for="s-${key}">${name}${note ? `<small>${note}</small>` : ""}<output id="o-${key}"></output></label><input type="range" id="s-${key}" data-key="${key}" data-unit="${unit}" min="${min}" max="${max}" value="${v}">`;
  $("#panel").innerHTML = `<h2 class="place">${place[cell].full}</h2><p class="where">Change the inputs and the classifier answers again. Click the map for another square.</p><div id="answer"></div><div id="inputs"></div><div id="detail"></div>`;
  ask(first => {
    const base = Object.fromEntries(first.row), near = first.sensors.map(s => slide(`c${s.cell}`, place[s.cell].name, `${s.km} km away`, s.pm2_5, 0, 600, " µg/m³")).join("");
    $("#inputs").innerHTML = `<section><h2>Inputs you can change</h2><div class="sliders">${near}
      ${slide("hour_of_day", "Hour of day", "", t % 24, 0, 23, ":00")}${slide("temperature", "Temperature", "at the sensors", Math.round(base["Temperature nearby"]), 5, 45, " °C")}${slide("humidity", "Humidity", "at the sensors", Math.round(base["Humidity nearby"]), 5, 95, "%")}</div>
      <button class="quiet" id="undo">Put back the real values</button></section>`;
    const sync = i => { $(`#o-${i.dataset.key}`).textContent = i.dataset.key === "hour_of_day" ? `${String(i.value).padStart(2, 0)}:00` : i.value + i.dataset.unit; };
    document.querySelectorAll("#inputs input").forEach(i => { sync(i); i.oninput = () => { sync(i); state.edits[i.dataset.key] = +i.value; ask(); }; });
    $("#undo").onclick = () => { state.edits = {}; delete $("#panel").dataset.kind; predictShell(); };
  });
}
let turn = 0;
async function ask(then) {
  const { t, cell, edits } = state, id = ++turn, body = { hour: t, cell, readings: {} };
  for (const [k, v] of Object.entries(edits)) /^c\d/.test(k) ? body.readings[k.slice(1)] = v : body[k] = v;
  const res = await fetch("api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).catch(() => null);
  if (id !== turn || state.view !== "predict") return;
  if (!res?.ok) { $("#answer").innerHTML = `<p class="score" style="margin-top:14px">${res?.status === 422 ? (await res.json()).detail : "The server didn't answer. Check that it is still running."}</p>`; $("#inputs").innerHTML = $("#detail").innerHTML = ""; linkUp(cell, []); return; }
  const r = await res.json(), real = at(READ, t, cell), changed = Object.keys(edits).length > 0;
  linkUp(cell, r.sensors.map(s => ({ c: s.cell, v: s.pm2_5 })));
  const push = Object.entries(r.reasons).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])), most = Math.max(.01, ...push.map(x => Math.abs(x[1])));
  $("#answer").innerHTML = verdict(r.category, sure(Math.round(r.chances[r.category] * 100))) + (r.severe_alert ? `<p class="alarm">Severe alert: ${Math.round(r.chances[5] * 100)}% chance</p>` : "") + `
    <section>${chanceBars(r.chances.map(x => x * 100), r.category)}</section>
    <section><h2>The usual method says ${NAMES[r.usual.category]}</h2><p class="fine" style="margin-top:0">It predicts PM2.5 first (${r.usual.pm2_5}, likely ${r.usual.low} to ${r.usual.high}), then converts it. ${r.usual.category === r.category ? "Both methods agree." : "The two methods disagree here."}${real >= 0 && !changed ? ` This square has a sensor, which read ${real}: ${NAMES[category(real)]}.` : ""}</p></section>`;
  $("#detail").innerHTML = `<section><h2>What pushed it to ${NAMES[r.category]}</h2><table class="push">${push.map(([n, v]) => `<tr><td>${n}</td><td><i class="${v < 0 ? "neg" : ""}" style="width:${Math.abs(v) / most * 50}%"></i></td></tr>`).join("")}</table><p class="fine">Right of the line pushes towards ${NAMES[r.category]}, left pushes away.</p></section>
    <section><details${$("#detail details")?.open ? " open" : ""}><summary>The whole row: all 19 inputs</summary><table class="near">${r.row.map(([n, v]) => `<tr><td>${n}</td><td>${v ?? "none"}</td></tr>`).join("")}</table></details></section>`;
  then?.(r);
}

// Squares without a sensor that are probably Severe, then the worst areas by PM2.5. One row per area.
function byArea(score, keep) {
  const best = new Map();
  for (let c = 0; c < N; c++) { const k = place[c]; if (k.far || value(state.t, c) < 0 || !keep(c)) continue; const v = score(c); if (v > (best.get(k.name)?.v ?? -1)) best.set(k.name, { c, v }); }
  return [...best].sort((a, b) => b[1].v - a[1].v);
}
function worst() {
  const { t } = state, row = unit => ([name, { c, v }]) => `<button data-cell="${c}" ${c === state.cell ? 'aria-current="true"' : ""}><i style="background:${CATS[classOf(t, c)]}"></i><span>${name}</span><b>${v}${unit}</b></button>`;
  let n = 0; for (let c = 0; c < N; c++) n += alerted(t, c);
  const all = byArea(c => value(t, c), () => true), al = byArea(c => chance(t, c, 5), c => alerted(t, c));
  $("#worst").innerHTML = all.length < 4 ? "" : `<h2>Severe alerts <small>no sensor there</small></h2>${n ? al.slice(0, 3).map(row("%")).join("") + `<p>${n} ${n === 1 ? "square" : "squares"} in all, with a dashed outline</p>` : "<p>None this hour</p>"}<h2>Highest PM2.5</h2>${all.slice(0, 4).map(row("")).join("")}`;
}
function visit(c) {
  play(false); $("#intro").hidden = true; state.cell = c; state.edits = {}; if (state.view !== "explore") go("explore"); else render();
  const p = map.project([...meta.cells[c]].reverse()), b = map.getContainer();
  if (p.x < 60 || p.y < 60 || p.x > b.clientWidth - 260 || p.y > b.clientHeight - 60) map.easeTo({ center: [...meta.cells[c]].reverse(), duration: calm ? 0 : 500 });
}
$("#areas").innerHTML = meta.areas.map(a => `<option value="${a[0]}">`).join("");
$("#find input").onchange = e => {
  const s = e.target.value.trim().toLowerCase(), a = s && (meta.areas.find(a => a[0].toLowerCase() === s) ?? meta.areas.find(a => a[0].toLowerCase().includes(s)));
  if (!a) { e.target.setCustomValidity(s ? "No area with that name on this map" : ""); e.target.reportValidity(); return; }
  e.target.setCustomValidity(""); e.target.value = ""; e.target.blur();
  visit(meta.cells.reduce((b, c, i) => km(c, a.slice(1)) < km(meta.cells[b], a.slice(1)) ? i : b, 0));
};
$("#find input").oninput = e => e.target.setCustomValidity("");

// --------------------------------------------------------------- outage
const ring = ([la, lo], r) => Array.from({ length: 73 }, (_, i) => [lo + r / KM_LON * Math.cos(i * Math.PI / 36), la + r / KM_LAT * Math.sin(i * Math.PI / 36)]);
let asked = 0;

function outageShell() {
  if ($("#panel").dataset.kind === "outage" + state.mode) return;
  $("#panel").dataset.kind = "outage" + state.mode;
  $("#panel").innerHTML = `<h2 style="font-size:20px">Switch off real sensors</h2>
    <p class="where">Their readings are hidden, each square is classified from the sensors left on, then compared with the truth.</p>
    <div class="choice"><button data-mode="area" aria-pressed="${state.mode === "area"}">One area</button><button data-mode="random" aria-pressed="${state.mode === "random"}">At random</button></div>
    ${state.mode === "area"
      ? `<label for="amount">Outage radius <output id="amountText"></output></label><input type="range" id="amount" min="1.5" max="6" step=".5" value="${state.radius}"><p class="fine" style="margin-top:2px">Click the map to move the outage.</p>`
      : `<label for="amount">Sensors switched off <output id="amountText"></output></label><input type="range" id="amount" min="10" max="90" step="10" value="${state.share}"><button class="quiet" id="again">Pick a different set</button>`}
    <div id="verdict"></div>`;
  $("#amount").oninput = e => { state[state.mode === "area" ? "radius" : "share"] = +e.target.value; render(); };
  if ($("#again")) $("#again").onclick = () => { state.seed++; render(); };
}

// The whole-month result for this kind of outage, so one hour isn't mistaken for the norm.
function month() {
  const kind = state.mode, want = kind === "area" ? state.radius : state.share / 100;
  const r = tests.filter(x => x.kind === kind).reduce((a, b) => Math.abs(b.value - want) < Math.abs(a.value - want) ? b : a);
  return { r, name: kind === "area" ? `every sensor within ${r.value} km off` : `${Math.round(r.value * 100)}% of sensors off` };
}

function scatter(h) {
  const W = 330, H = 236, top = Math.max(150, ...h.flatMap(d => [d.actual, d.estimate])) * 1.06, x = v => 36 + v / top * (W - 40), y = v => H - 34 - v / top * (H - 42);
  const step = [50, 100, 200, 400].find(s => top / s <= 4) ?? 400, ticks = Array.from({ length: Math.floor(top / step) + 1 }, (_, i) => i * step);
  return svg(W, H, [
    ...ticks.map(v => line(36, y(v), W, y(v), LINE) + text(30, y(v) + 4.5, v, { "text-anchor": "end" }) + text(x(v), H - 18, v, { "text-anchor": "middle" })),
    line(x(0), y(0), x(top), y(top), SOFT, 1, { "stroke-dasharray": "2 3" }),
    ...h.map(d => el("circle", { cx: x(d.actual), cy: y(d.estimate), r: 4.6, fill: color(d.actual), stroke: INK, "stroke-width": 1 })),
    text(W, H - 2, "measured", { "text-anchor": "end" }), text(36, 6, "estimated"),
  ], "Estimated against measured PM2.5 for each hidden sensor");
}

async function outage() {
  outageShell();
  const { mode, radius, share, center, seed, t } = state, id = ++asked;
  $("#amountText").textContent = mode === "area" ? `${radius} km` : `${share}%`;
  setSource("links", []);
  setSource("circle", mode === "area" ? [{ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: ring(center, radius) } }] : []);
  const res = await fetch("api/outage", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ hour: t, mode, lat: center[0], lon: center[1], radius_km: radius, share: share / 100, seed }) }).catch(() => null);
  if (id !== asked || state.view !== "outage") return;
  clearPins();
  if (!res?.ok) {
    const why = res?.status === 422 ? (await res.json()).detail : "The server didn't answer. Check that it is still running.";
    const kept = []; for (let c = 0; c < N; c++) if (at(0, t, c) >= 0) kept.push(c);
    paint({ kept }); $("#verdict").innerHTML = `<section><p class="score">${why}</p></section>`; return;
  }
  const r = await res.json(), n = r.hidden.length, m = month(), pc = x => `${Math.round(x * 100)}%`;
  paint(r);
  r.hidden.forEach((h, i) => pin(h.cell, node("split", `<svg style="animation-delay:${Math.min(i * 14, 420)}ms" viewBox="0 0 22 22"><path d="M11 1a10 10 0 0 0 0 20z" fill="${CATS[h.truth]}"/><path d="M11 1a10 10 0 0 1 0 20z" fill="${CATS[h.direct]}"/><circle cx="11" cy="11" r="10" fill="none" stroke="#fff" stroke-width="2"/></svg>`)));
  const line3 = (name, v, avg, main) => `<tr${main ? ' class="top"' : ""}><td>${name}</td><td><i style="width:${v / n * 100}%"></i></td><td>${v} of ${n}</td><td>${pc(avg)}</td></tr>`;
  const s = r.severe;
  $("#verdict").innerHTML = `
    <section><p class="score">${r.right.direct} of ${n} hidden ${n === 1 ? "sensor" : "sensors"} classified correctly.</p></section>
    <section><h2>Two methods, same hidden sensors</h2><table class="versus"><tr><th></th><th></th><th>Now</th><th>January</th></tr>
      ${line3("Category directly", r.right.direct, m.r.direct.accuracy, true)}${line3("PM2.5 first", r.right.usual, m.r.usual.accuracy)}</table>
      <p class="fine">January is the whole month with ${m.name}.</p></section>
    <section><h2>Severe alert</h2><p class="fine" style="margin-top:0">${s.total ? `${s.total} of the hidden sensors read Severe. The alert caught ${s.alert}.` : "None of the hidden sensors read Severe."}${s.false_alerts ? ` The alert also flagged ${s.false_alerts} that ${s.false_alerts === 1 ? "was" : "were"} not.` : ""} Over January it catches ${pc(m.r.alert.caught)} of them, and ${pc(m.r.alert.right)} of its alerts are right.</p></section>
    <section><h2>PM2.5 at every hidden sensor</h2>${scatter(r.hidden)}<p class="fine">On the dotted line, the estimate matches the sensor.</p></section>`;
}

// --------------------------------------------------------- how many sensors
const NET = meta.results.network, CHEAP = 30, REFERENCE = 9500;  // US dollars per unit, from the AirDelhi paper
const usd = v => `$${v.toLocaleString("en-US")}`, whole = v => Math.round(v * 100);
var net;                                                       // this hour's result for the chosen network

function sizeChart(n) {
  const W = 330, H = 214, x = v => 34 + (v - 5) / 45 * (W - 52), y = v => H - 40 - (v - .3) / .7 * (H - 56), S = NET.sizes, now = S.find(s => s.n === n);
  const curve = (k, c, w) => el("polyline", { points: S.map(s => `${x(s.n).toFixed(1)},${y(s[k]).toFixed(1)}`).join(" "), fill: "none", stroke: c, "stroke-width": w, "stroke-linejoin": "round" });
  const mark = (k, c) => el("circle", { cx: x(n), cy: y(now[k]), r: 5.5, fill: c, stroke: "#fff", "stroke-width": 1.5 });
  return svg(W, H, [
    ...[.4, .6, .8, 1].map(v => line(34, y(v), W, y(v), LINE) + text(28, y(v) + 4.5, whole(v), { "text-anchor": "end" })),
    ...[5, 10, 20, 30, 40, 50].map(v => text(x(v), H - 22, v, { "text-anchor": "middle" })), text(W, H - 3, "sensors", { "text-anchor": "end" }),
    line(x(n), y(1), x(n), y(.3), SOFT, 1, { "stroke-dasharray": "2 3" }), curve("map_covered", "#a3acb5", 2), curve("right", INK, 2.4), mark("map_covered", "#8b959f"), mark("right", INK),
    text(W, y(S.at(-1).right) - 9, "% right", { "text-anchor": "end", style: "font-weight:600", class: "halo" }), text(W, y(S.at(-1).map_covered) + 20, "% of map covered", { "text-anchor": "end", class: "halo" }),
  ], "Share right and share of the map covered, by number of sensors");
}

function networkShell() {
  if ($("#panel").dataset.kind === "network") return;
  $("#panel").dataset.kind = "network";
  const i = NET.sizes.findIndex(s => s.n === state.sensors), at10 = NET.sizes.find(s => s.n === 10), at50 = NET.sizes.at(-1);
  $("#panel").innerHTML = `<h2 style="font-size:20px">How many sensors are enough?</h2>
    <p class="where">Keep a few real sensors, classify the rest of the map from them, then check against the sensors left out.</p>
    <label for="size" style="margin-top:16px">Sensors <output id="sizeText"></output></label><input type="range" id="size" min="0" max="${NET.sizes.length - 1}" step="1" value="${i}">
    <div id="tradeoff"></div>
    <section><h2>On the map now</h2><p class="fine" id="netNow" style="margin-top:0"></p><button class="quiet" id="reshuffle">Pick a different set</button></section>
    <section><h2>What this shows</h2><p class="fine" style="margin-top:0">Going from 10 to 50 sensors adds ${whole(at50.right) - whole(at10.right)} points of accuracy and ${whole(at50.map_covered) - whole(at10.map_covered)} points of map coverage. More sensors mostly buy coverage.</p></section>
    <section><h2>What the prices leave out</h2><p class="fine" style="margin-top:0">They are <a class="link" href="https://papers.neurips.cc/paper_files/paper/2023/file/ee799aff607fcf39c01df6391e96f92c-Paper-Datasets_and_Benchmarks.pdf" target="_blank" rel="noopener">the AirDelhi paper's</a> unit prices: the low-cost sensor and a TSI DustTrak. Installation, calibration, repairs and data are extra, and an official station is a different product. </p></section>
    <section><h2>Can a $30 sensor be trusted?</h2><p class="fine" style="margin-top:0">In the paper, its hourly PM2.5 differed from the DustTrak by 6.16% on average over 10 days. This app checks predictions against the low-cost sensors, not against official stations.</p></section>`;
  $("#size").oninput = e => { state.sensors = NET.sizes[+e.target.value].n; render(); };
  $("#reshuffle").onclick = () => { state.seed++; render(); };
}

async function network() {
  networkShell();
  const { t, sensors: n, seed } = state, id = ++asked, s = NET.sizes.find(x => x.n === n);
  $("#sizeText").textContent = n; $("#size").setAttribute("aria-valuetext", `${n} sensors`);
  $("#tradeoff").innerHTML = `<section><p class="score">${whole(s.right)}% right with ${n} sensors, covering ${whole(s.map_covered)}% of the map.</p><table class="cost"><tr><td>Low-cost sensors</td><td>${n} × ${usd(CHEAP)}</td><td>${usd(n * CHEAP)}</td></tr><tr><td>Reference instruments</td><td>${n} × ${usd(REFERENCE)}</td><td>${usd(n * REFERENCE)}</td></tr></table>${sizeChart(n)}<p class="fine">Average over ${NET.hours} January hours with at least ${NET.busy} squares reporting. "Right" counts only squares within ${meta.max_km} km of a sensor.</p></section>`;
  setSource("links", []); setSource("circle", []); clearPins();
  const res = await fetch("api/network", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ hour: t, sensors: n, seed }) }).catch(() => null);
  if (id !== asked || state.view !== "network") return;
  net = res?.ok ? await res.json() : null;
  const kept = new Set(net?.kept);
  for (let c = 0; c < N; c++) {
    const k = net ? net.category[c] : -1, f = { color: k < 0 ? "#fff" : CATS[k], on: k >= 0, none: !!net && k < 0, picked: false, alert: false, dot: kept.has(c) };
    map.setFeatureState({ source: "cells", id: c }, f); map.setFeatureState({ source: "points", id: c }, f);
  }
  $("#reshuffle").hidden = !net;
  $("#netNow").textContent = net ? `${net.right} of ${net.checked} left-out sensors classified correctly.${net.too_far ? ` ${net.too_far} more ${net.too_far === 1 ? "was" : "were"} too far to classify.` : ""} This is one hour; the figures above are averages.`
    : res?.status === 422 ? (await res.json()).detail : "The server didn't answer. Check that it is still running.";
}

// ------------------------------------------------------------- timeline
const cv = $("#timeline"), ctx = cv.getContext("2d"), PAD = 20;
const fmt = (t, o) => new Date(Date.UTC(2021, 0, 1, t)).toLocaleDateString("en-GB", { timeZone: "UTC", ...o });
const clock = t => `${String(t % 24).padStart(2, 0)}:00`;
const xOf = t => PAD + (t + .5) / T * (cv.clientWidth - 2 * PAD);
const tOf = px => Math.max(0, Math.min(T - 1, Math.floor((px - PAD) / (cv.clientWidth - 2 * PAD) * T)));

function timeline(part = 0) {
  const w = cv.clientWidth, h = cv.clientHeight, r = devicePixelRatio || 1;
  if (!w) return;
  if (cv.width !== Math.round(w * r)) { cv.width = Math.round(w * r); cv.height = Math.round(h * r); }
  ctx.setTransform(r, 0, 0, r, 0, 0); ctx.clearRect(0, 0, w, h);
  const base = h - 26, top = 24, max = Math.max(...cityMean.filter(Boolean)), bw = (w - 2 * PAD) / T, d = Math.floor(state.t / 24);
  ctx.fillStyle = "#eceff1"; ctx.fillRect(PAD + d * 24 * bw, 0, 24 * bw, h);
  cityMean.forEach((v, t) => { if (v == null) return; const y = v / max * (base - top); ctx.fillStyle = color(v); ctx.fillRect(PAD + t * bw, base - y, Math.max(1, bw - .35), y); });
  ctx.font = '500 13px "Anek Latin"'; ctx.textAlign = "center";
  const every = 24 * bw > 19 ? 1 : 5;
  for (let i = 0; i < 31; i++) { if (i !== d && ((i + 1) % every || Math.abs(i - d) * 24 * bw < 16)) continue; ctx.fillStyle = i === d ? INK : SOFT; ctx.font = `${i === d ? 700 : 400} 13px "Anek Latin"`; ctx.fillText(i + 1, PAD + (i + .5) * 24 * bw, h - 9); }
  const pk = cityMean.indexOf(max), px = PAD + (pk + .5) * bw;
  ctx.font = '600 13px "Anek Latin"'; ctx.fillStyle = INK; ctx.textAlign = px > w - 140 ? "right" : px < 90 ? "left" : "center";
  if (Math.abs(xOf(state.t) - px) > 90) ctx.fillText(`Worst hour: ${Math.round(max)}`, px, 17);
  const x = xOf(state.t + part);
  ctx.fillStyle = INK; ctx.fillRect(x - 1, 8, 2, base - 8); ctx.beginPath(); ctx.arc(x, 9, 5.5, 0, 7); ctx.fill();
}
const seek = t => { state.edits = {}; state.t = Math.max(0, Math.min(T - 1, t)); render(); };
cv.onpointerdown = e => { cv.setPointerCapture(e.pointerId); play(false); seek(tOf(e.offsetX)); };
cv.onpointermove = e => {
  const t = tOf(e.offsetX); if (e.buttons) seek(t);
  const tip = $("#tip"); tip.hidden = false; tip.style.left = `${Math.max(90, Math.min(cv.clientWidth - 90, xOf(t)))}px`;
  tip.textContent = `${fmt(t, { day: "numeric", month: "short" })}, ${clock(t)}: ${cityMean[t] == null ? "no data" : `city average ${Math.round(cityMean[t])}`}`;
};
cv.onpointerleave = () => { $("#tip").hidden = true; };
addEventListener("keydown", e => {
  if (e.target.matches("input") || state.view === "research") return;
  const step = { ArrowRight: 1, ArrowLeft: -1, ArrowUp: 24, ArrowDown: -24 }[e.key];
  if (step) { e.preventDefault(); play(false); seek(state.t + step); }
  if (e.key === " " && !e.target.matches("button")) { e.preventDefault(); play(!state.playing); }
});
let frame;
function play(on) {
  if (on === state.playing) return;
  state.playing = on; cancelAnimationFrame(frame);
  $("#play").setAttribute("aria-label", on ? "Pause" : "Play");
  $("#play path").setAttribute("d", on ? "M7 5h4v14H7zM13 5h4v14h-4z" : "M8 5v14l11-7z");
  if (!on) return render();
  $("#intro").hidden = true;
  const each = state.view === "outage" ? 900 : 300; let since = performance.now();
  const tick = now => {
    if (!state.playing) return;
    const part = (now - since) / each;
    if (part >= 1) { since = now; let t = state.t; do t = (t + 1) % T; while (cityMean[t] == null); seek(t); }
    else if (state.view === "explore" && state.shade === "pm" && !calm) { paint(null, part); timeline(part); }
    frame = requestAnimationFrame(tick);
  };
  frame = requestAnimationFrame(tick);
}
$("#play").onclick = () => play(!state.playing);

// --------------------------------------------------------------- render
function key() {
  const v = state.view, box = (fill, extra = "") => `<svg width="15" height="15"><rect x="1" y="1" width="13" height="13" fill="${fill}" ${extra}/></svg>`;
  const names = NAMES.map((n, i) => `<span><b>${n}</b>${["0–30", "31–60", "61–90", "91–120", "121–250", "250+"][i]}</span>`).join("");
  const plain = v === "outage" || v === "network", smooth = state.shade === "pm" && !plain;
  const bar = smooth ? `<i style="grid-column:1/-1;background:linear-gradient(90deg,${NAMES.flatMap((_, i) => { const L = [0, ...LIMITS, 500]; return [0, .5].map(f => `${color(L[i] + (L[i + 1] - L[i]) * f)} ${((i + f) / 6 * 100).toFixed(1)}%`); }).join(",")},${color(500)})"></i>` : CATS.map(c => `<i style="background:${c}"></i>`).join("");
  const dot = `<svg width="15" height="15"><rect x="1" y="1" width="13" height="13" fill="${CATS[3]}"/><circle cx="7.5" cy="7.5" r="3.8" fill="${CATS[3]}" stroke="#fff" stroke-width="1.8"/></svg>`;
  $("#key").innerHTML = (plain ? "" : `<div class="shade">Colour by <button data-shade="category" aria-pressed="${!smooth}">Category</button><button data-shade="pm" aria-pressed="${smooth}">PM2.5</button></div>`) + `<div class="bar">${bar}${names}</div>` + (v === "outage"
    ? `<div class="marks"><span><svg width="18" height="18" viewBox="0 0 22 22"><path d="M11 1a10 10 0 0 0 0 20z" fill="${CATS[4]}"/><path d="M11 1a10 10 0 0 1 0 20z" fill="${CATS[3]}"/></svg>Hidden: truth left, prediction right</span><span><svg width="15" height="15"><circle cx="7.5" cy="7.5" r="5" fill="${CATS[3]}"/></svg>Left on</span></div>`
    : `<div class="marks"><span>${dot}Sensor</span><span>${box(CATS[3])}Predicted</span>${v === "network" ? "" : `<span>${box(CATS[5], 'stroke="#2a0f24" stroke-width="1.6" stroke-dasharray="3 2"')}Severe alert</span>`}<span>${box("none", 'stroke="#9aa4ae"')}Too far</span></div>`);
}
let keyed;

function render() {
  const { t, view } = state;
  $("#time").textContent = clock(t);
  $("#date").textContent = fmt(t, { weekday: "short", day: "numeric", month: "long" });
  $("#city").textContent = cityMean[t] == null ? "No data" : `City average ${Math.round(cityMean[t])}`;
  cv.setAttribute("aria-valuenow", t); cv.setAttribute("aria-valuetext", `${$("#date").textContent}, ${clock(t)}`);
  if (keyed !== view + state.shade) { keyed = view + state.shade; key(); }
  timeline(); save();
  if (view === "explore") { delete $("#panel").dataset.kind; asked++; paint(); explore(); worst(); }
  if (view === "predict") { asked++; setSource("circle", []); paint(); predictShell(); }
  if (view === "outage") outage();
  if (view === "network") network();
}
function go(view) {
  play(false); $("#intro").hidden = true; hover.hidden = true; state.view = view; document.body.dataset.view = view;
  document.querySelectorAll("nav [data-go]").forEach(b => b.dataset.go === view ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current"));
  const r = $("#results"); r.hidden = view !== "research"; if (!r.hidden && !r.innerHTML) r.innerHTML = renderResearch(meta.results, { pm: at(EST, 135, home), usual: category(at(EST, 135, home)), direct: at(CLASS, 135, home), sure: sureOf(135, home) });
  $("#panel").scrollTop = 0; $("#panel").innerHTML = view === "research" ? "" : $("#panel").innerHTML; delete $("#panel").dataset.kind;
  render(); if (view !== "research") map.resize();
}
document.addEventListener("click", e => {
  const part = e.target.closest("[data-part]");
  if (part) { e.preventDefault(); $(`#r-${part.dataset.part}`).scrollIntoView({ behavior: calm ? "auto" : "smooth" }); }
  const g = e.target.closest("[data-go]"), m = e.target.closest("[data-mode]"), h = e.target.closest("[data-shade]"), w = e.target.closest("[data-cell]");
  if (w) visit(+w.dataset.cell);
  if (h) { state.shade = h.dataset.shade; keyed = null; render(); }
  if (e.target.closest("[data-close]")) $("#intro").hidden = true;
  if (g) go(g.dataset.go);
  if (m && m.dataset.mode !== state.mode) { state.mode = m.dataset.mode; render(); }
});
new ResizeObserver(() => { cv.width = 0; timeline(); }).observe(cv);
$("#results").addEventListener("scroll", () => {              // mark the part being read
  const top = $("#results").getBoundingClientRect().top + 140, links = [...document.querySelectorAll(".contents a")];
  const here = links.filter(l => $(`#r-${l.dataset.part}`).getBoundingClientRect().top <= top).at(-1) ?? links[0];
  links.forEach(l => l.classList.toggle("here", l === here));
}, { passive: true });
await document.fonts.load('600 16px "Anek Latin"');
go(state.view);
if (!location.hash.includes("view=") || q.get("view") === null) {
  let n = 0; for (let c = 0; c < N; c++) n += at(0, state.t, c) >= 0;
  $("#intro").innerHTML = `<button data-close aria-label="Close">×</button><p>${n} of these ${N} squares have a sensor right now. A classifier decides the rest.</p><p class="fine">It goes straight to the air quality category, without predicting PM2.5 first. Switch off some real sensors and see if it gets them right.</p><div><button class="solid" data-go="outage">Switch off sensors</button><button class="link" id="watch">Play the month</button></div>`;
  $("#intro").hidden = state.view !== "explore"; $("#watch").onclick = () => play(true);
}
window.ready = true;
$("#loading").remove();
