import { el, svg, text, line, NAMES, CATS } from "./scale.js";
const INK = "#15191e", GREY = "#a3acb5", LINE = "#dde1e5", PALE = "#dfe4e8", pct = v => Math.round(v * 100);
const MODELS = [["random_forest", "Random Forest"], ["lightgbm", "LightGBM"], ["xgboost", "XGBoost"], ["mlp", "Neural network"]];

const legend = items => `<p class="dotkey">${items.map(([n, k]) => `<span><svg width="18" height="18"><circle cx="9" cy="9" r="${k ? 7.5 : 6}" fill="${k ? INK : GREY}"/></svg>${n}</span>`).join("")}</p>`;
const chip = k => `<b class="cat"><i style="background:${CATS[k]}"></i>${NAMES[k]}</b>`;

// Two dots a row: going direct (ink) and PM2.5 first (grey).
function dots(rows, { min, max, ticks, label, left = 250, W = 900, unit = "%", gap = false }) {
  const rh = 38, top = 14, H = top + rows.length * rh + 30, x = v => left + (v - min) / (max - min) * (W - left - (gap ? 150 : 56));
  return `<div class="wide">${svg(W, H, [
    ...ticks.map(t => line(x(t), top - 6, x(t), H - 26, LINE) + text(x(t), H - 6, `${t}${unit}`, { "text-anchor": "middle" })),
    ...rows.map((r, i) => {
      const y = top + i * rh + rh / 2, a = r.direct * 100, b = r.usual * 100;
      return text(0, y + 5, r.name, { class: "strong" }) + line(x(a), y, x(b), y, "#c9d0d6", 2) + el("circle", { cx: x(b), cy: y, r: 6.5, fill: GREY }) + el("circle", { cx: x(a), cy: y, r: 8, fill: INK, stroke: "#fff", "stroke-width": 1.5 })
        + text(x(Math.max(a, b)) + 15, y + 5, gap ? `${(a - b).toFixed(0)} points higher` : `${a.toFixed(0)}${unit}`, { class: "strong halo" });
    })], label)}</div>`;
}

// A small map of squares over four days, showing which part of the data each test holds back.
function heldBack(kind) {
  const S = 11, G = 2, days = 4, cols = 5, rows = 5, wide = cols * (S + G) + 9, mix = [3, 7, 11, 18, 22, 1, 9, 14, 20, 5, 12, 16, 24, 0, 8, 13, 17, 21, 2, 10], out = [];
  for (let d = 0; d < days; d++) for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const i = r * cols + c, held = kind === "mixed" ? mix.slice(d * 5, d * 5 + 5).includes(i) : kind === "places" ? c >= 3 && r <= 2 : d === 3;
    out.push(el("rect", { x: d * wide + c * (S + G), y: r * (S + G), width: S, height: S, fill: held ? INK : PALE }));
  }
  return svg(days * wide - 9, rows * (S + G) + 20, [...out, ...[1, 2, 3, 4].map(d => text((d - 1) * wide, rows * (S + G) + 16, `Week ${d}`))], "Which squares are held back for the test");
}

export function renderResearch({ hidden, models, checks, forecast }, example) {
  const W = checks.weights, test = (kind, v) => hidden.tests.find(t => t.kind === kind && t.value === v), half = test("random", .5), area = test("area", 3);
  const f1 = (p, m, k = "direct") => W[p][m][k].macro_f1, lead = p => MODELS.map(([m]) => (f1(p, m) - f1(p, m, "regression")) * 100), span = p => `${Math.min(...lead(p)).toFixed(0)} to ${Math.max(...lead(p)).toFixed(0)}`;
  const score = p => pct(f1(p, "random_forest")), late = models.time, day = forecast.find(f => f.ahead === 24), three = forecast.find(f => f.ahead === 3);
  const recall = k => checks.by_category[k].map((r, i) => r[i] / Math.max(1, r.reduce((a, b) => a + b, 0))), D = recall("direct"), R = recall("regression");
  const said = k => { const t = checks.by_category[k], n = t.flat().reduce((a, b) => a + b, 0); return t.reduce((s, r) => s + r[4], 0) / n; };
  const forestGap = half.forest && (half.forest.direct.macro_f1 - half.forest.usual.macro_f1) * 100, avg = r => (r.direct.macro_f1 - r.averaging.macro_f1) * 100;
  const compare = p => `<div><h3>${{ official: "The dataset's own test", spatial: "New places", time: "Later dates" }[p]}</h3>${dots(MODELS.map(([m, name]) => ({ name, direct: f1(p, m), usual: f1(p, m, "regression") })), p === "spatial" ? { min: 40, max: 70, ticks: [40, 50, 60, 70], left: 150, unit: "", gap: true, label: "Scores of both methods in new places" } : { min: 0, max: 100, ticks: [0, 50, 100], left: 126, W: 420, unit: "", label: `Scores of both methods: ${p}` })}</div>`;
  const cal = hidden.calibration, CX = v => 150 + v * 230;
  const parts = [["question", "The question"], "The research study", ["tests", "A fair test"], ["winner", "Which method wins"], ["why", "Why it wins"], ["mistake", "The mistake"], "The app built from it", ["map", "From research to the map"], ["limits", "What didn't work"]];
  return `<div class="page research">
  <nav class="contents" aria-label="On this page">${parts.map(p => typeof p === "string" ? `<b>${p}</b>` : (([id, n]) => `<a href="#${id}" data-part="${id}"${id === "question" ? ' class="here"' : ""}>${n}</a>`)(p)).join("")}</nav>
  <div>
  <section id="r-question"><h2>Should a model predict the air quality category directly, or predict PM2.5 first and convert it?</h2>
    <p>Schools close and traffic is restricted because the air is Severe, not because PM2.5 is 260. Yet the usual approach predicts the number first, then looks up its category. This project tests going straight to the category.</p>
    <div class="ways">
      <div class="way"><b>PM2.5 first</b><span>What is known about the square</span><em>→</em><span>${example.pm} µg/m³</span><em>→</em>${chip(example.usual)}</div>
      <div class="way mine"><b>Directly</b><span>What is known about the square</span><em>→</em>${chip(example.direct)}<small>${example.sure}% sure</small></div></div>
    <p class="fine">The same square, the same hour, two answers: Connaught Place, 6 January 2021, 15:00. It has no sensor, so nobody knows which is right. That is why the methods have to be tested where the answer is known.</p>
    <h3 style="margin-top:34px">What the project found</h3>
    <ol class="found">
      <li>In places it has never seen, going direct scores <b>${span("spatial")} points higher</b>, in all four models tested.</li>
      <li>The dataset's own test is too easy. The same model scores ${score("official")} there, ${score("spatial")} in new places and ${score("time")} on later dates.</li>
      <li>On later dates, neither method is good enough to use. Adding what nearby sensors read in the same hour fixes that: <b>${pct(half.direct.accuracy)}% right</b> in a month the model never saw.</li>
      <li>Once nearby sensors are added, the two methods mostly tie.</li></ol></section>

  <div class="group"><h2>The research study</h2><p>Four models on the AirDelhi dataset. They know the weather, the time, the place and earlier pollution, but not what nearby sensors are reading now.</p></div>

  <section id="r-tests"><h2>The usual test is too easy, so two harder ones were added.</h2>
    <p>A model is trained on part of the data and tested on the rest. What matters is how the rest is chosen. Dark squares are the readings held back for the test.</p>
    <div class="trio tests">
      <div>${heldBack("mixed")}<h3>The dataset's own test</h3><strong>${score("official")}</strong><p>Test readings are mixed in with training ones. 94% of the test places and 99% of the test hours are also in the training file, so the model has nearly seen the answers.</p></div>
      <div>${heldBack("places")}<h3>New places</h3><strong>${score("spatial")}</strong><p>Whole parts of the city are held back. The model has to work somewhere it has never been.</p></div>
      <div>${heldBack("dates")}<h3>Later dates</h3><strong>${score("time")}</strong><p>It learns from earlier weeks and is tested on the ones after. This is closest to real use, and the hardest.</p></div></div>
    <p class="fine">Scores for Random Forest, predicting the category directly. The score is macro-F1, out of 100. It counts every category equally, so a model can't do well by always answering Very Poor.</p></section>

  <section id="r-winner"><h2>In new places, going direct wins with all four models.</h2>
    <p>Each model was trained both ways on the same inputs: weather, time, place and earlier pollution. Both methods gave rare categories the same extra weight, so neither had a head start.</p>
    ${legend([["Category directly", 1], ["PM2.5 first", 0]])}
    <div style="margin-top:26px">${compare("spatial")}</div><p class="fine">Score: macro-F1, out of 100. This scale starts at 40.</p>
    <div class="pairs">${["official", "time"].map(compare).join("")}</div>
    <p style="margin-top:20px">On later dates the gap is too small to trust. Random Forest is right ${pct(late.random_forest.direct.accuracy)}% of the time there, while always answering Very Poor is right ${pct(late.always_very_poor.accuracy)}%.</p></section>

  <section id="r-why"><h2>Predicting a number first misses the less common categories.</h2>
    <p>A model that predicts a number plays safe and stays near the middle. In this data the middle is Very Poor. It gave that answer ${pct(said("regression"))}% of the time, while ${pct(checks.by_category.direct[4].reduce((a, b) => a + b, 0) / checks.by_category.direct.flat().reduce((a, b) => a + b, 0))}% of readings really were Very Poor. So it finds more of those and misses more of everything else.</p>
    ${legend([["Category directly", 1], ["PM2.5 first", 0]])}
    <div class="wide">${svg(900, 236, [0, 25, 50, 75, 100].map(t => line(190 + t * 6.4, 0, 190 + t * 6.4, 206, LINE) + text(190 + t * 6.4, 228, `${t}%`, { "text-anchor": "middle" })).join("") + [1, 2, 3, 4, 5].map((k, i) => { const y = 8 + i * 41; return el("rect", { x: 0, y: y + 5, width: 6, height: 19, fill: CATS[k] }) + text(16, y + 20, NAMES[k], { class: "strong" }) + el("rect", { x: 190, y, width: D[k] * 640, height: 13, fill: INK }) + el("rect", { x: 190, y: y + 15, width: R[k] * 640, height: 13, fill: GREY }) + text(198 + D[k] * 640, y + 11, `${pct(D[k])}%`, { class: "strong" }) + text(198 + R[k] * 640, y + 27, `${pct(R[k])}%`); }).join(""), "Share of each category found by both methods")}</div>
    <p class="fine">Share of each category that was found, in new places, with Random Forest. Good is left out: it has 4 readings in 92,685.</p></section>

  <section id="r-mistake"><h2>The first results were wrong. A reading of 609 was labelled Satisfactory.</h2>
    <p>One step added past pollution to each row, and it quietly re-sorted the table by place. The labels had been made before that step, so they ended up on the wrong rows. Nothing crashed.</p>
    <table class="rows"><tr><th>Real reading</th><th>Label before the fix</th><th>Label after</th></tr>
      ${[["23 December, 08:00", 609, 1, 5], ["19 January, 06:00", 448, 1, 5], ["4 January, 07:00", 111, 5, 3]].map(([when, v, was, now]) => `<tr><td><b>${v} µg/m³</b> <small>${when}</small></td><td>${chip(was)}</td><td>${chip(now)}</td></tr>`).join("")}</table>
    <p style="margin-top:18px">Now the label travels with its row. On the dataset's own test, Random Forest went from 65 to ${pct(models.official.random_forest.direct.macro_f1)}. The fix also removed a headline result: a 12.6 point lead on later dates became ${((late.random_forest.direct.macro_f1 - late.random_forest.regression.macro_f1) * 100).toFixed(1)}.</p></section>

  <div class="group"><h2>The app built from it</h2><p>One new classifier, made for the map. It uses the same method, going straight to the category, and also sees what nearby sensors read in the same hour.</p></div>

  <section id="r-map"><h2>Nearby sensors turn the method into something useful.</h2>
    <p>Weather and past pollution can't say what the air is like right now. Other sensors can. So the classifier behind the map was trained again with 19 inputs, including the three nearest readings. It learned from November and December, and January was kept for testing.</p>
    <p style="margin-top:12px">In the test, real sensors were hidden, their squares were classified from the ones left on, and the answers were compared with what they had read.</p>
    ${legend([["Category directly", 1], ["PM2.5 first", 0]])}
    ${dots(hidden.tests.map(t => ({ name: t.kind === "area" ? `Every sensor within ${t.value} km off` : `${pct(t.value)}% of sensors off, at random`, direct: t.direct.accuracy, usual: t.usual.accuracy })), { min: 74, max: 90, ticks: [74, 78, 82, 86, 90], label: "Share classified correctly, by test and method" })}
    <p class="fine">Share classified correctly. The scale starts at 74% so the small gaps can be seen.</p>
    <p style="margin-top:14px">The two methods mostly tie here, because a nearby reading already gives most of the answer. On Random Forest, going direct still leads by ${forestGap.toFixed(1)} points of macro-F1. Compared with simply averaging nearby sensors, the classifier scores ${avg(half).toFixed(1)} points higher with half the sensors off and ${avg(area).toFixed(1)} higher when a 3 km area goes dark. On plain accuracy that lead is about ${Math.round((half.direct.accuracy - half.averaging.accuracy) * 100)} points.</p>
    <div class="pairs">
      <div><h3>It knows how sure it is</h3><p>When it says about 80% sure, it is right about 80% of the time.</p>${svg(430, 166, [0, .5, 1].map(t => line(CX(t), 6, CX(t), 138, LINE) + text(CX(t), 160, `${t * 100}%`, { "text-anchor": "middle" })).join("") + cal.map((r, i) => { const y = 22 + i * 32; return text(0, y + 5, ["Under 50% sure", "50 to 70% sure", "70 to 90% sure", "Over 90% sure"][i]) + line(CX(0), y, CX(r.actual), y, INK, 9) + line(CX(r.stated), y - 10, CX(r.stated), y + 10, INK, 2.5) + text(CX(Math.max(r.actual, r.stated)) + 9, y + 5, `${pct(r.actual)}%`, { class: "strong" }); }).join(""), "How often the stated confidence was right")}<p class="fine">Bar: how often it was right. Mark: how sure it said it was.</p></div>
      <div><h3>It warns about Severe air</h3><p>The alert goes off when the chance of Severe passes ${pct(hidden.alert_level)}%, a level chosen on December data. When a 3 km area goes dark, it catches ${pct(area.alert.caught)}% of Severe squares, and ${pct(area.alert.right)}% of its alerts are right. Without it, the classifier catches ${pct(area.direct.severe_caught)}%.</p><p class="fine">The usual method with a similar alert catches ${pct(area.alert.tuned_caught)}%, with ${pct(area.alert.tuned_right)}% of alerts right.</p></div></div></section>

  <section id="r-limits"><h2>What was tried and left out, and what it can't do</h2>
    <table class="rows"><tr><th>Tried</th><th>Result</th></tr>
      <tr><td><b>Forecasting tomorrow</b></td><td>Right ${pct(day.forecast.accuracy)}% of the time. Always answering Very Poor gets ${pct(day.always_very_poor.accuracy)}%. Three hours ahead works better: ${pct(three.forecast.accuracy)}%, against ${pct(three.unchanged.accuracy)}% for assuming nothing changes.</td></tr>
      <tr><td><b>A square's own past readings</b></td><td>Adding its last 6 hours gained at most half a point, which could be chance.</td></tr></table>
    <ul style="margin-top:22px"><li>It leaves squares more than 4 km from a working sensor empty on the map.</li>
      <li>It never answers Good. The data has only 4 Good readings, too few to learn from.</li>
      <li>It is checked against low-cost sensors, not official stations.</li>
      <li>The data is one Delhi winter, from sensors on 13 buses. Other cities and seasons would need their own data.</li></ul></section>

  <section><p class="fine">Data: <a class="link" href="https://huggingface.co/datasets/sachin-iitd/DelhiPollDataset">AirDelhi</a> by Chauhan et al., IIT Delhi, NeurIPS 2023 (<a class="link" href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>), grouped here into January hours. Categories follow India's CPCB limits for PM2.5. Area names: <a class="link" href="https://www.geonames.org">GeoNames</a> (CC BY 4.0), checked against the Department of Posts pincode directory (Open Government Data, India). M.Tech research project, NIT Rourkela.</p></section></div></div>`;
}
