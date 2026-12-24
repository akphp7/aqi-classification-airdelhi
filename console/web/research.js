import { el, svg, text, line, NAMES, CATS } from "./scale.js";
const INK = "#15191e", GREY = "#a3acb5", LINE = "#dde1e5", pct = v => Math.round(v * 100);

// Rows of dots on one scale. series: [{ get, name, main, hollow }]
function dots(rows, series, { min = 0, max = 100, ticks, label, left = 270, width = 976 }) {
  const R = 62, rh = 38, top = 34, H = top + rows.length * rh + 30, x = v => left + (v - min) / (max - min) * (width - left - R);
  return svg(width, H, [
    ...ticks.map(t => line(x(t), top - 6, x(t), H - 26, LINE) + text(x(t), H - 6, `${t}%`, { "text-anchor": "middle" })),
    ...rows.map((r, i) => {
      const y = top + i * rh + rh / 2, vs = series.map(s => s.get(r) * 100);
      return text(0, y + 5, r.name, { class: "strong" }) + line(x(Math.min(...vs)), y, x(Math.max(...vs)), y, "#c9d0d6", 2)
        + series.map((s, k) => el("circle", { cx: x(vs[k]), cy: y, r: s.main ? 8 : 6.5, fill: s.main ? INK : s.hollow ? "#fff" : GREY, stroke: s.hollow ? GREY : "#fff", "stroke-width": s.hollow ? 2.5 : 1.5 })).reverse().join("")
        + text(x(Math.max(...vs)) + 15, y + 5, `${vs[0].toFixed(0)}%`, { class: "strong" });
    }),
  ], label);
}
const legend = items => `<p class="dotkey">${items.map(([n, k]) => `<span><svg width="18" height="18"><circle cx="9" cy="9" r="${k === "main" ? 7.5 : 6}" fill="${k === "main" ? INK : k === "hollow" ? "#fff" : GREY}" stroke="${k === "hollow" ? GREY : "none"}" stroke-width="2.5"/></svg>${n}</span>`).join("")}</p>`;

function pair(title, r) {
  const W = 296, H = 214, names = { random_forest: "Random Forest", lightgbm: "LightGBM", xgboost: "XGBoost", mlp: "Neural network" }, x = v => 112 + v * (W - 118);
  return `<div><h3>${title}</h3>${svg(W, H, [
    ...[0, .5, 1].map(t => line(x(t), 26, x(t), H - 24, LINE) + text(x(t), H - 6, `${t * 100}%`, { "text-anchor": t === 1 ? "end" : "middle" })),
    ...Object.keys(names).map((m, i) => {
      const y = 48 + i * 38, d = r[m].direct.macro_f1, p = r[m].regression.macro_f1;
      return text(0, y + 5, names[m], { class: "strong" }) + line(x(p), y, x(d), y, "#c9d0d6", 2) + el("circle", { cx: x(p), cy: y, r: 6, fill: GREY }) + el("circle", { cx: x(d), cy: y, r: 7, fill: INK }) + text(x(d) + 13, y + 5, pct(d), { class: "strong" });
    }),
  ], title)}</div>`;
}

export function renderResearch({ hidden, models }) {
  const T = (kind, v) => hidden.tests.find(t => t.kind === kind && t.value === v), half = T("random", .5), area = T("area", 3);
  const lead = k => Object.values(models[k]).filter(m => m.direct).map(m => (m.direct.macro_f1 - m.regression.macro_f1) * 100);
  const span = (k, d = 0) => `${Math.min(...lead(k)).toFixed(d)} to ${Math.max(...lead(k)).toFixed(d)}`;
  const rows = hidden.tests.map(t => ({ ...t, name: t.kind === "area" ? `Every sensor within ${t.value} km off` : `${pct(t.value)}% of sensors off, at random` }));
  const rf = models.time.random_forest, off = models.official.random_forest, f = half.forest, fa = area.forest, g = r => (r.direct.macro_f1 - r.usual.macro_f1) * 100, avg = r => (r.direct.macro_f1 - r.averaging.macro_f1) * 100;
  const cal = hidden.calibration, C = { W: 976, H: 190, L: 270 }, cx = v => C.L + v * (C.W - C.L - 60);
  const rule = (a, b) => `<div class="flow"><b>${a}</b><span>${b}</span></div>`;
  return `<div class="page">
  <h2>Should a model predict the air quality category directly, or predict PM2.5 first and convert it?</h2>
  <p>Schools close and traffic is restricted because of the category, not the exact PM2.5 number. The usual approach predicts the number first and converts it. This project tests going straight to the category.</p>
  <div class="ways">${rule("Usual method", "inputs → PM2.5 number → category")}${rule("This project", "inputs → category")}</div>
  <p class="fine">If a sensor has already read PM2.5, no model is needed: the category is a lookup. The question only matters where there is no reading, and that is where this app uses the model.</p>

  <section><h2>In places it has never seen, going direct scores ${span("spatial")} points higher.</h2>
    <p>Four models were trained both ways on the same inputs: weather, time, place and earlier pollution. Scores are macro-F1, which counts every category equally.</p>
    ${legend([["Category directly", "main"], ["PM2.5 first", ""]])}
    <div class="trio">${pair("The dataset's own test file", models.official)}${pair("Places not in training", models.spatial)}${pair("Later dates not in training", models.time)}</div>
    <p style="margin-top:22px">On later dates the lead is only ${span("time", 1)} points, and no model is useful there. Random Forest is right ${pct(rf.direct.accuracy)}% of the time, while always answering Very Poor is right ${pct(models.time.always_very_poor.accuracy)}%. Weather and past pollution are not enough to say what the air is like now.</p></section>

  <section><h2>Adding the sensors that are working now makes it useful: ${pct(half.direct.accuracy)}% right in a month it never saw.</h2>
    <p>This is the classifier behind the map. Each square becomes one row of 19 inputs, including what nearby sensors read. It learned from November and December. Real sensors were then hidden in January, classified, and compared with what they had read.</p>
    ${legend([["Category directly", "main"], ["PM2.5 first", ""]])}
    <div class="wide">${dots(rows, [{ get: r => r.direct.accuracy, main: true }, { get: r => r.usual.accuracy }], { min: 74, max: 90, ticks: [74, 78, 82, 86, 90], label: "Share of hidden sensors classified correctly, by test and method" })}</div>
    <p class="fine">Share classified correctly. The scale starts at 74% so the small gaps can be seen.</p>
    <p style="margin-top:14px">With nearby readings as inputs, the two methods come out about the same on LightGBM. On Random Forest, going direct still leads by ${g(f).toFixed(1)} points of macro-F1 at random and ${g(fa).toFixed(1)} when a whole area goes dark.</p>
    <p style="margin-top:12px">Compared with simple averaging, the classifier scores ${avg(half).toFixed(1)} points higher on macro-F1 with half the sensors off, and ${avg(area).toFixed(1)} higher when a 3 km area goes dark. On plain accuracy the lead is about ${Math.round((half.direct.accuracy - half.averaging.accuracy) * 100)} points.</p></section>

  <section><h2>The Severe alert catches ${pct(area.alert.caught)}% of Severe squares when a whole area goes dark.</h2>
    <p>It flags a square when the chance of Severe passes ${pct(hidden.alert_level)}%, a level chosen on December data. ${pct(area.alert.right)}% of its alerts are right. Without the alert, the classifier catches ${pct(area.direct.severe_caught)}%.</p>
    <p style="margin-top:12px">This isn't unique to going direct. The usual method with an alert tuned the same way catches ${pct(area.alert.tuned_caught)}%, with ${pct(area.alert.tuned_right)}% of alerts right.</p></section>

  <section><h2>When it says 80% sure, it is right about 80% of the time.</h2>
    <div class="wide">${svg(C.W, C.H, [...[0, .25, .5, .75, 1].map(t => line(cx(t), 24, cx(t), 160, LINE) + text(cx(t), 182, `${t * 100}%`, { "text-anchor": "middle" })),
      ...cal.map((r, i) => { const y = 42 + i * 32; return text(0, y + 5, ["Under 50% sure", "50 to 70% sure", "70 to 90% sure", "Over 90% sure"][i], { class: "strong" }) + line(cx(0), y, cx(r.actual), y, INK, 9) + line(cx(r.stated), y - 10, cx(r.stated), y + 10, INK, 2.5) + text(cx(Math.max(r.actual, r.stated)) + 10, y + 5, `${pct(r.actual)}%`, { class: "strong" }); })], "How often the stated confidence was right")}</div>
    <p style="margin-top:14px">Bars show how often it was right. The upright mark shows how sure it said it was.</p></section>

  <section><h2>The first results were wrong. Here is why.</h2>
    <p>Adding past readings to each row also re-sorted the table by location. The train and test labels had been made before that step, so they ended up on the wrong rows. Test data leaked into training, and the test meant for later dates was really a test of other places.</p>
    <p style="margin-top:12px">The label now travels with its row. Random Forest's score on the test file went from 65% to ${pct(off.direct.macro_f1)}%, and its reported lead on later dates fell from 12.6 points to ${((rf.direct.macro_f1 - rf.regression.macro_f1) * 100).toFixed(1)}.</p></section>

  <section><h2>What it can't do</h2><ul>
    <li>Forecast. It classifies the hour the sensors are reporting.</li>
    <li>Classify further than 4 km from a working sensor. It leaves those squares empty.</li>
    <li>Predict Good. The data has only 4 Good readings in 92,685, too few to learn from.</li>
    <li>Speak for other cities or seasons. The data is one Delhi winter, from sensors on 13 buses.</li></ul></section>
  <section><p>Data: <a class="link" href="https://huggingface.co/datasets/sachin-iitd/DelhiPollDataset">AirDelhi</a> by Chauhan et al., IIT Delhi, NeurIPS 2023 (<a class="link" href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>), grouped here into January hours. Categories follow India's CPCB limits for PM2.5. M.Tech research project, NIT Rourkela.</p><p class="fine">Area names: <a class="link" href="https://www.geonames.org">GeoNames</a> (CC BY 4.0), checked against the Department of Posts pincode directory (Open Government Data, India). Each name appears in both.</p></section></div>`;
}
