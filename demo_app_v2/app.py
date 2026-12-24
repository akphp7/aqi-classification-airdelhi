"""
Delhi Air Quality Console -- estimates PM2.5 and the CPCB air quality
category in 1 km cells where no sensor is reporting.

Run from the repository root:
    streamlit run demo_app_v2/app.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

APP = Path(__file__).resolve().parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import live_data
import ui
from virtual_sensing import (CATEGORIES, FEATURE_NAMES, FEATURES, MIN_SENSORS, VirtualSensor,
                             build_features, distances_km, to_category)

MAX_KM = 4.0  # further than this from any sensor, the console shows no estimate
CENTER, ZOOM = dict(lat=28.605, lon=77.225), 10.4
MODEL_NAMES = {"random_forest": "Random Forest", "lightgbm": "LightGBM", "xgboost": "XGBoost", "mlp": "Neural network"}
INPUT_NAMES = {
    "lat": "Latitude", "lon": "Longitude", "hour": "Hour of day", "day_of_week": "Day of week",
    "pressure": "Pressure", "temperature": "Temperature", "humidity": "Humidity",
    **{f"pm2_5_lag{d}d": f"PM2.5, {d} day{'s' * (d > 1)} earlier" for d in (1, 2, 3, 7)},
    **{f"pm10_lag{d}d": f"PM10, {d} day{'s' * (d > 1)} earlier" for d in (1, 2, 3, 7)},
}

st.set_page_config(page_title="Delhi Air Quality Console", layout="wide")
ui.apply_theme()
st.markdown(ui.CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ loading
@st.cache_data(show_spinner=False)
def load_data():
    r = pd.read_csv(APP / "data" / "january_readings.csv")
    r["timestamp"] = pd.to_datetime(r["timestamp"])
    cells = pd.read_csv(APP / "data" / "cells.csv")
    cells.index = [f"C{i:03d}" for i in range(1, len(cells) + 1)]
    key = {(a, b): i for i, a, b in zip(cells.index, cells["lat"], cells["lon"])}
    r["cell"] = [key[k] for k in zip(r["lat"], r["lon"])]
    return r, cells, ui.squares(cells)


@st.cache_data(show_spinner=False)
def load_results():
    read = lambda n: json.loads((APP / "data" / n).read_text())
    return read("hidden_sensor_results.json"), read("model_results.json")


@st.cache_resource(show_spinner="Loading the estimator")
def load_sensor():
    return VirtualSensor.load(APP / "models" / "virtual_sensor.joblib")


@st.cache_resource(show_spinner="Loading the model")
def load_model(name):
    return joblib.load(APP / "models" / f"{name}.joblib")


@st.cache_resource(show_spinner=False)
def load_explainer(name):
    import shap
    return shap.TreeExplainer(load_model(name)["model"])


readings, cells, geo = load_data()
hidden_res, model_res = load_results()
sensor = load_sensor()
half = next(r for r in hidden_res["by_hidden"] if r["hidden"] == 0.5)


@st.cache_data(ttl=120, show_spinner=False)
def streets_available():
    """If the tile server can't be reached, the map ignores clicks. Check
    first and use a plain background instead."""
    try:
        r = requests.get("https://tile.openstreetmap.org/10/731/427.png", timeout=2, headers={"User-Agent": "delhi-air-console/1.0 (student research demo)"})
        return r.ok
    except requests.RequestException:
        return False


@st.cache_data(show_spinner=False)
def hour_state(when):
    """Every cell at one hour: its reading if it has one, and the estimate
    made without that reading."""
    now = readings[readings["timestamp"] == when]
    out = cells[["lat", "lon"]].copy()
    obs = now.set_index("cell")
    out["reading"] = obs["pm2_5"]
    if len(now) <= MIN_SENSORS:
        for c in ("estimate", "low", "high", "confidence", "nearest"):
            out[c] = np.nan
    else:
        f = build_features(out, now, when)
        e = sensor.estimate(f)
        out["nearest"] = f["dist1"]
        ok = f["dist1"] <= MAX_KM
        for a, b in (("estimate", "pm2_5"), ("low", "low"), ("high", "high"), ("confidence", "confidence")):
            out[a] = e[b].where(ok)
    out["measured"] = out["reading"].notna()
    out["value"] = out["reading"].fillna(out["estimate"])
    out["category"] = [int(to_category(v)) if pd.notna(v) else -1 for v in out["value"]]
    return out


@st.cache_data(show_spinner=False)
def cell_day(cell, day):
    recs = []
    for h in range(24):
        when = day + pd.Timedelta(hours=h)
        r = hour_state(when).loc[cell]
        recs.append(dict(when=when, reading=r["reading"], estimate=r["estimate"], low=r["low"], high=r["high"]))
    return pd.DataFrame(recs)


def pick_hour(prefix, default_day=5, default_hour=16):
    days = [pd.Timestamp(d) for d in sorted(readings["timestamp"].dt.normalize().unique())]
    a, b = st.columns([1, 2.6], gap="large", vertical_alignment="bottom")
    day = a.selectbox("Date", days, index=default_day, key=f"{prefix}_day", format_func=lambda d: f"{d:%A}, {d.day} {d:%B %Y}")
    hour = b.select_slider("Hour", list(range(24)), value=default_hour, key=f"{prefix}_hour", format_func=lambda h: f"{h:02d}:00")
    return day, day + pd.Timedelta(hours=hour)


def clicked_cell(event):
    try:
        pts = event["selection"]["points"]
        c = pts[0].get("customdata") if pts else None
        return c[0] if isinstance(c, (list, tuple)) else c
    except (KeyError, TypeError, IndexError):
        return None


# ------------------------------------------------------------------- header
st.markdown(
    '<div class="top"><div><h1>Delhi Air Quality Console</h1>'
    "<p>Estimates PM2.5 in parts of Delhi where no sensor is reporting, using the bus-mounted sensors that are.</p></div></div>",
    unsafe_allow_html=True)

tab_map, tab_test, tab_explain, tab_results, tab_live = st.tabs(
    ["Map", "Hidden-sensor test", "Explain a prediction", "Model results", "Live (experimental)"])


# ---------------------------------------------------------------------- map
@st.fragment
def map_tab():
    day, when = pick_hour("map")
    state = hour_state(when)
    est_only = state[~state["measured"] & state["estimate"].notna()]
    shown = state[state["category"] >= 0]
    ui.kpis([
        ("Sensors reporting", f"{state['measured'].sum()}", f"of {len(state)} cells"),
        ("Cells estimated", f"{len(est_only)}", "no reading this hour"),
        ("Average PM2.5", f"{shown['value'].mean():.0f} µg/m³" if len(shown) else "–", "measured and estimated"),
        ("Cells in Severe", f"{(state['category'] == 5).sum()}", "PM2.5 above 250 µg/m³"),
        ("Accuracy when hidden", f"{half['model']['accuracy']:.0%}", "right category, January test"),
    ])
    left, right = st.columns([1.9, 1], gap="medium")
    with left:
        ui.legend([(ui.NEUTRAL, "No estimate")])
        text = []
        for i, r in state.iterrows():
            if r["category"] < 0:
                text.append(f"{i}<br>No sensor within {MAX_KM:.0f} km")
            else:
                kind = "Measured" if r["measured"] else "Estimated"
                text.append(f"{i}<br>{kind}: {r['value']:.0f} µg/m³<br>{CATEGORIES[int(r['category'])]}")
        z = [c if c >= 0 else 6 for c in state["category"]]
        sel = st.session_state.setdefault("cell", "")
        if sel not in state.index:
            near = distances_km([28.615], [77.21], state["lat"], state["lon"])[0]
            sel = state.index[np.argmin(np.where(~state["measured"] & (state["category"] >= 0), near, 1e9))]
        event_slot = st.session_state.get("map_chart")
        new = clicked_cell(event_slot) if event_slot else None
        if new and new != st.session_state.get("last_click"):
            sel = st.session_state["last_click"] = new
        st.session_state["cell"] = sel
        fig = go.Figure(ui.cell_layer(
            geo, state.index, z, ui.COLORS + [ui.NEUTRAL],
            ["#ffffff" if m else "rgba(0,0,0,0)" for m in state["measured"]],
            [1.6 if m else 0 for m in state["measured"]], text))
        s = state.loc[sel]
        lat, lon = s["lat"], s["lon"]
        fig.add_scattermap(lat=[lat - .0062, lat - .0062, lat + .0062, lat + .0062, lat - .0062],
                           lon=[lon - .007, lon + .007, lon + .007, lon - .007, lon - .007],
                           mode="lines", line=dict(color=ui.ACCENT, width=4), hoverinfo="skip", showlegend=False)
        # Shape layers don't send click events, so near-invisible markers on top do.
        fig.add_scattermap(lat=state["lat"], lon=state["lon"], mode="markers", customdata=list(state.index), text=text,
                           marker=dict(size=19, color="#ffffff", opacity=0.01), hovertemplate="%{text}<extra></extra>", showlegend=False,
                           selected=dict(marker=dict(opacity=0.01)), unselected=dict(marker=dict(opacity=0.01)))
        fig.data[0].hoverinfo, fig.data[0].hovertemplate = "skip", None
        ui.map_layout(fig, CENTER, ZOOM + .1, 730, streets_available())
        ui.chart(fig, key="map_chart", on_select="rerun", selection_mode="points",
                        config=dict(displayModeBar=False, scrollZoom=True))
        st.caption("White outline: a sensor measured this cell. No outline: estimated. Click a cell for details. "
                   "Every hour here is from January 2021, a month the estimator was not trained on.")

    with right:
        head = f'<div class="row" style="border:0"><span>Cell {sel}</span><span>{lat:.3f} N, {lon:.3f} E</span></div>'
        if s["category"] < 0:
            ui.panel(head + f'<div class="big">No estimate</div><p>The nearest reporting sensor is more than {MAX_KM:.0f} km away, '
                     "so a number here would not be reliable.</p>")
        else:
            pairs = [("Category", ui.tag(s["category"])), ("Source", "Sensor reading" if s["measured"] else "Estimated")]
            if pd.notna(s["estimate"]):
                if s["measured"]:
                    pairs.append(("Estimate if this sensor were hidden", f"{s['estimate']:.0f} µg/m³"))
                pairs.append(("Range of that estimate" if s["measured"] else "Likely range", f"{s['low']:.0f}–{s['high']:.0f} µg/m³"))
                if not s["measured"]:
                    pairs.append(("Confidence in category", "over 99%" if s["confidence"] > .99 else f"{s['confidence']:.0%}"))
                pairs.append(("Nearest other sensor", f"{s['nearest']:.1f} km"))
            ui.panel(head + f'<div class="big">{s["value"]:.0f} <span class="unit">µg/m³ PM2.5</span></div>' + ui.rows(pairs))

        if pd.notna(s["estimate"]):
            now = readings[readings["timestamp"] == when]
            f = build_features(cells.loc[[sel]], now, when)
            contrib = pd.Series(sensor.model.predict(f[FEATURES], pred_contrib=True)[0][:-1], index=FEATURES)
            contrib = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:4]
            idw = f["idw"].iloc[0]
            body = [("Average of nearby sensors", f"{idw:.0f} µg/m³"),
                    ("Model correction", f"{s['estimate'] / max(idw, 10) - 1:+.0%}")]
            body += [(f"&nbsp;&nbsp;{FEATURE_NAMES[k]}", f"{np.exp(v) - 1:+.1%}") for k, v in contrib.items()]
            ui.panel("<b>How this estimate was made</b>" + ui.rows(body))

        d = cell_day(sel, day)
        g = go.Figure()
        has = d["estimate"].notna()
        for n, (_, seg) in enumerate(d[has].groupby((~has).cumsum()[has])):
            g.add_scatter(x=[*seg["when"], *seg["when"][::-1]], y=[*seg["high"], *seg["low"][::-1]], fill="toself", mode="lines",
                          line=dict(width=0), fillcolor="rgba(76,155,232,.2)", name="Likely range", showlegend=n == 0, hoverinfo="skip")
        g.add_scatter(x=d["when"], y=d["estimate"], mode="lines", line=dict(color=ui.ACCENT, width=2), name="Estimate",
                      hovertemplate="%{y:.0f} µg/m³<extra>Estimate</extra>")
        g.add_scatter(x=d["when"], y=d["reading"], mode="markers", name="Sensor reading",
                      marker=dict(color="#ffffff", size=8, line=dict(color=ui.BG, width=1.5)),
                      hovertemplate="%{y:.0f} µg/m³<extra>Reading</extra>")
        g.add_vline(x=when, line=dict(color=ui.MUTED, width=1, dash="dot"))
        g.update_layout(height=235, yaxis=dict(title="PM2.5, µg/m³", rangemode="tozero"), xaxis=dict(tickformat="%H:%M"))
        st.markdown(f"**{sel} over the day**")
        ui.chart(g, key="day_chart", config=dict(displayModeBar=False))
        st.caption("Estimates never use the cell's own reading, so white dots near the line mean the estimate was right.")


# ------------------------------------------------------- hidden-sensor test
@st.cache_data(show_spinner=False)
def run_test(when, share, seed):
    now = readings[readings["timestamp"] == when].set_index("cell")
    n_hide = min(max(1, round(len(now) * share)), len(now) - MIN_SENSORS)
    if n_hide < 1:
        return None, None
    order = np.random.default_rng(seed).permutation(len(now))
    hide, keep = now.iloc[order[:n_hide]], now.iloc[order[n_hide:]]
    f = build_features(hide, keep, when)
    e = sensor.estimate(f)
    out = hide[["lat", "lon"]].assign(actual=hide["pm2_5"], estimate=e["pm2_5"], simple=f["idw"], nearest=f["dist1"])
    out["miss"] = np.minimum(abs(to_category(out["estimate"]) - to_category(out["actual"])), 2)
    return out, keep


@st.fragment
def test_tab():
    st.markdown("### Hide real sensors and see how close the estimates get")
    st.caption("The console switches off a share of the sensors that were reporting, estimates them from the rest, "
               "then compares with what they had measured.")
    _, t_when = pick_hour("test", default_day=3, default_hour=13)
    c1, c2, _ = st.columns([1.6, 1, 2], gap="large", vertical_alignment="bottom")
    share = c1.slider("Sensors to hide", 10, 90, 50, 10, format="%d%%") / 100
    st.session_state.setdefault("seed", 1)
    if c2.button("Hide a different set"):
        st.session_state["seed"] += 1
    test, keep = run_test(t_when, share, st.session_state["seed"])
    if test is None:
        st.info("Too few sensors were reporting in this hour to run the test. Pick another hour.")
    else:
        right_cat = (test["miss"] == 0).mean()
        ui.kpis([
            ("Sensors hidden", len(test), f"{len(keep)} left on"),
            ("Right category", f"{right_cat:.0%}", f"January average {half['model']['accuracy']:.0%} at half hidden"),
            ("Average error", f"{abs(test['estimate'] - test['actual']).mean():.0f} µg/m³", f"January average {half['model']['mae']:.0f} at half hidden"),
            ("Simple averaging", f"{abs(test['simple'] - test['actual']).mean():.0f} µg/m³", "same sensors, no model"),
        ])
        a, b = st.columns([1.25, 1], gap="medium")
        with a:
            miss_colors = ["#2f9e62", "#f3c431", "#e2463a", ui.NEUTRAL]
            st.markdown('<div class="legend">' + "".join(
                f'<span class="tag"><span class="sw" style="background:{c}"></span>{n}</span>' for c, n in
                zip(miss_colors, ["Right category", "One category off", "Two or more off", "Left on"])) + "</div>", unsafe_allow_html=True)
            ids = list(test.index) + list(keep.index)
            txt = [f"{i}<br>Measured {r.actual:.0f}, estimated {r.estimate:.0f} µg/m³" for i, r in test.iterrows()]
            txt += [f"{i}<br>Left on: {v:.0f} µg/m³" for i, v in keep["pm2_5"].items()]
            m = go.Figure(ui.cell_layer(geo, ids, list(test["miss"]) + [3] * len(keep), miss_colors, "rgba(0,0,0,0)", 0, txt))
            ui.map_layout(m, dict(lat=28.585, lon=77.225), ZOOM - .4, 430, streets_available())
            ui.chart(m, key="test_map", config=dict(displayModeBar=False, scrollZoom=True))
        with b:
            top = max(test["actual"].max(), test["estimate"].max()) * 1.08
            sc = go.Figure()
            sc.add_scatter(x=[0, top], y=[0, top], mode="lines", line=dict(color=ui.MUTED, dash="dot", width=1), name="Perfect estimate", hoverinfo="skip")
            sc.add_scatter(x=test["actual"], y=test["estimate"], mode="markers", name="Hidden sensor",
                           marker=dict(color=ui.ACCENT, size=9, line=dict(color=ui.BG, width=1)),
                           text=test.index, hovertemplate="%{text}<br>Measured %{x:.0f}<br>Estimated %{y:.0f}<extra></extra>")
            sc.update_layout(height=465, xaxis=dict(title="Measured PM2.5, µg/m³", range=[0, top]), yaxis=dict(title="Estimated PM2.5, µg/m³", range=[0, top]))
            ui.chart(sc, key="test_scatter", config=dict(displayModeBar=False))

    st.markdown("### Across all of January")
    bh = hidden_res["by_hidden"]
    p, q = st.columns(2, gap="medium")
    with p:
        st.markdown("**Average error as more sensors are hidden**")
        fg = go.Figure()
        for key, name, col, dash in (("model", "This console", ui.ACCENT, "solid"), ("idw", "Simple averaging", "#f08c2b", "solid"),
                                     ("nearest", "Copy nearest sensor", ui.MUTED, "dash"), ("network", "City average", ui.NEUTRAL, "dot")):
            fg.add_scatter(x=[r["hidden"] * 100 for r in bh], y=[r[key]["mae"] for r in bh], name=name, mode="lines+markers",
                           line=dict(color=col, width=2.5 if key == "model" else 2, dash=dash), hovertemplate="%{y:.1f} µg/m³<extra>" + name + "</extra>")
        fg.update_layout(height=320, xaxis=dict(title="Sensors hidden, %", tickvals=[20, 50, 80, 90]), yaxis=dict(title="Average error, µg/m³", rangemode="tozero"))
        ui.chart(fg, key="curve", config=dict(displayModeBar=False))
        st.caption(f"With half the sensors hidden, the console picks the right category {half['model']['accuracy']:.0%} of the time. "
                   f"Simple averaging gets {half['idw']['accuracy']:.0%}, so most of the value comes from nearby sensors and the model adds a smaller improvement.")
    with q:
        st.markdown("**Is the stated confidence honest?**")
        cal = hidden_res["calibration"]
        labels = ["under 50%", "50–70%", "70–90%", "over 90%"]
        cb = go.Figure()
        cb.add_bar(x=labels, y=[r["stated"] * 100 for r in cal], name="Stated confidence", marker_color=ui.NEUTRAL, hovertemplate="%{y:.0f}%<extra>Stated</extra>")
        cb.add_bar(x=labels, y=[r["actual"] * 100 for r in cal], name="Actually right", marker_color=ui.ACCENT, hovertemplate="%{y:.0f}%<extra>Right</extra>")
        cb.update_layout(height=320, barmode="group", bargap=.35, yaxis=dict(range=[0, 105], ticksuffix="%"), xaxis=dict(title="Confidence shown on the map"))
        ui.chart(cb, key="calibration", config=dict(displayModeBar=False))
        st.caption(f"The likely range is meant to contain the true value 80% of the time. In January it did {half['range_coverage']:.0%} of the time.")


# -------------------------------------------------------------- explanation
@st.fragment
def explain_tab():
    st.markdown("### Why did the classifier choose this category?")
    st.caption("These are the research project's own classifiers. They use weather, time, place and earlier PM levels, not nearby sensors. "
               "Readings come from the dataset's test file and were not used to train the models shown here.")
    ex = pd.read_csv(APP / "data" / "example_readings.csv")
    a, b = st.columns([1, 1.45], gap="large")
    with a:
        name = st.selectbox("Model", list(MODEL_NAMES), format_func=MODEL_NAMES.get, key="explain_model")
        want = st.selectbox("Readings to choose from", [-1] + sorted(ex["category"].unique()),
                            format_func=lambda c: "Any category" if c < 0 else f"Measured as {CATEGORIES[c]}")
        st.session_state.setdefault("draw", 7)
        if st.button("Pick another reading"):
            st.session_state["draw"] += 1
        pool = ex if want < 0 else ex[ex["category"] == want]
        row = pool.sample(1, random_state=st.session_state["draw"]).iloc[0]
        bundle = load_model(name)
        X = row[bundle["features"]].to_frame().T.astype(float).fillna(bundle["medians"])
        prob = np.zeros(6)
        prob[bundle["classes"]] = bundle["model"].predict_proba(X)[0]
        guess, truth = int(prob.argmax()), int(row["category"])
        ui.panel("<b>Reading</b>" + ui.rows([
            ("Time", pd.Timestamp(row["timestamp"]).strftime("%d %b %Y, %H:%M")), ("Place", f"{row['lat']:.3f} N, {row['lon']:.3f} E"),
            ("Measured PM2.5", f"{row['pm2_5']:.0f} µg/m³"), ("Measured category", ui.tag(truth)),
            ("Temperature at the sensor", f"{row['temperature']:.1f} °C"), ("Humidity", f"{row['humidity']:.0f}%"), ("Pressure", f"{row['pressure']:.0f} hPa")]))
        ui.panel("<b>Model's answer</b>" + ui.rows([
            ("Category", ui.tag(guess)), ("Probability", f"{prob[guess]:.0%}"),
            ("Result", "Correct" if guess == truth else f"{abs(guess - truth)} {'category' if abs(guess - truth) == 1 else 'categories'} off")]))
    with b:
        st.markdown("**Probability of each category**")
        pf = go.Figure(go.Bar(x=CATEGORIES, y=prob * 100, marker_color=ui.COLORS, text=[f"{v:.0%}" for v in prob], textposition="outside",
                              cliponaxis=False, hovertemplate="%{x}: %{y:.0f}%<extra></extra>"))
        pf.update_layout(height=230, margin=dict(t=14), yaxis=dict(range=[0, 112], ticksuffix="%", tickvals=[0, 50, 100]), bargap=.35)
        ui.chart(pf, key="probs", config=dict(displayModeBar=False))
        if name == "mlp":
            st.info("Feature explanations are available for the three tree-based models.")
        else:
            v = np.asarray(load_explainer(name).shap_values(X))
            v = v[0, :, bundle["classes"].index(guess)]
            sh = pd.Series(v, index=[INPUT_NAMES[c] for c in bundle["features"]])
            sh = sh.reindex(sh.abs().sort_values().index)[-8:]
            st.markdown(f"**What pushed it towards or away from {CATEGORIES[guess]}**")
            sf = go.Figure(go.Bar(x=sh.values, y=sh.index, orientation="h", marker_color=[ui.ACCENT if x > 0 else "#f08c2b" for x in sh],
                                  hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
            sf.update_layout(height=320, margin=dict(t=6), xaxis=dict(title="Away  ←  effect on the prediction (SHAP)  →  Towards"), bargap=.35)
            ui.chart(sf, key="shap", config=dict(displayModeBar=False))


# ------------------------------------------------------------------ results
@st.fragment
def results_tab():
    st.markdown("### Does predicting the category directly beat predicting PM2.5 first?")
    st.caption("Macro-F1 scores each category equally, so a model cannot look good just by guessing the most common one. Higher is better. Good is left out: it has only 4 readings in 92,685.")
    protos = [("official", "Dataset's own test file"), ("spatial", "Places not seen in training"), ("time", "Later dates not seen in training")]
    cols = st.columns(3, gap="medium")
    for col, (key, title) in zip(cols, protos):
        r = model_res[key]
        have = [m for m in MODEL_NAMES if m in r]
        bf = go.Figure()
        for field, label, color in (("direct", "Category directly", ui.ACCENT), ("regression", "PM2.5 first", ui.NEUTRAL)):
            vals = [r[m][field]["macro_f1"] * 100 for m in have]
            bf.add_bar(x=[MODEL_NAMES[m] for m in have], y=vals, name=label, marker_color=color, text=[f"{x:.0f}" for x in vals],
                       textposition="outside", cliponaxis=False, hovertemplate="%{x}: %{y:.1f}<extra>" + label + "</extra>")
        bf.update_layout(height=320, barmode="group", yaxis=dict(range=[0, 92], title="Macro-F1, %"), bargap=.3)
        with col:
            st.markdown(f"**{title}**")
            ui.chart(bf, key=f"f1_{key}", config=dict(displayModeBar=False))
    off, tim = model_res["official"]["random_forest"], model_res["time"]["random_forest"]
    gaps = lambda k: [100 * (v["direct"]["macro_f1"] - v["regression"]["macro_f1"]) for m, v in model_res[k].items() if m in MODEL_NAMES]
    gs, gt = gaps("spatial"), gaps("time")
    ui.note(
        f"<b>What this shows.</b> In places the model has not seen, predicting the category directly scores {min(gs):.0f} to {max(gs):.0f} points higher. "
        f"On later dates that lead shrinks to {min(gt):.1f} to {max(gt):.1f} points, and no model is useful there: Random Forest is right "
        f"{tim['direct']['accuracy']:.0%} of the time, while always answering Very Poor is right "
        f"{model_res['time']['always_very_poor']['accuracy']:.0%} of the time. That is why the map fills gaps between sensors and does not forecast.")
    a, b = st.columns([1.2, 1], gap="large")
    with a:
        st.markdown("### Where each model makes mistakes")
        have = [m for m in MODEL_NAMES if m in model_res["official"]]
        cm_name = st.selectbox("Model", have, format_func=MODEL_NAMES.get, key="cm_model")
        cm = np.array(model_res["official"][cm_name]["confusion"], float)
        keep_rows = cm.sum(1) >= 20
        share_cm = cm[keep_rows] / cm[keep_rows].sum(1, keepdims=True) * 100
        names = [c for c, k in zip(CATEGORIES, keep_rows) if k]
        hm = go.Figure(go.Heatmap(z=share_cm, x=CATEGORIES, y=names, zmin=0, zmax=100, showscale=False, xgap=2, ygap=2,
                                  colorscale=[[0, "#161b22"], [1, "#2f78bf"]], textfont=dict(color="#ffffff"),
                                  text=[[f"{v:.0f}%" for v in r] for r in share_cm], texttemplate="%{text}",
                                  hovertemplate="Measured %{y}, predicted %{x}: %{text}<extra></extra>"))
        hm.update_layout(height=360, yaxis=dict(autorange="reversed", title="Measured", showgrid=False), xaxis=dict(title="Predicted", showgrid=False))
        ui.chart(hm, key="cm", config=dict(displayModeBar=False))
        st.caption("Each row adds up to 100%. Good is left out because it has too few readings.")
    with b:
        st.markdown("### The bug behind the first set of results")
        st.markdown(
            "Building the earlier-PM features re-sorted the rows by location. The train/test labels had been made before that step, "
            "so they pointed at the wrong rows afterwards.\n\n"
            "Two things went wrong. The test file and training file were mixed together, and the split meant to test later dates was really testing other locations.\n\n"
            f"Here the split label travels with each row. On the test file, Random Forest's macro-F1 is **{off['direct']['macro_f1']*100:.0f}%** "
            "instead of the 65% first reported. On later dates, its lead for direct classification falls from the 12.6 points first reported "
            f"to {100 * (tim['direct']['macro_f1'] - tim['regression']['macro_f1']):.1f}.")


# --------------------------------------------------------------------- live
@st.fragment
def live_tab():
    st.markdown("### Current conditions in Delhi")
    st.caption("Live weather and air quality from Open-Meteo, passed to the research classifier. Experimental: the model learned from winter 2020–21 "
               "and is not reliable on new dates (see Model results).")
    # Fetched only on request, so a slow connection can never hold up the other tabs.
    if st.button("Get live data"):
        live_data.fetch_live_snapshot.clear()
        st.session_state["live_on"] = True
    if not st.session_state.get("live_on"):
        return
    try:
        snap = live_data.fetch_live_snapshot(**live_data.REGIONAL_POINT)
        live_cat = int(to_category(snap["current_pm2_5"]))
        bundle = load_model("random_forest")
        XL = live_data.build_live_feature_frame(snap, bundle["features"]).astype(float).fillna(bundle["medians"])
        P = np.zeros((len(XL), 6)); P[:, bundle["classes"]] = bundle["model"].predict_proba(XL)
        mean_p = P.mean(0); mg = int(mean_p.argmax())
        ui.kpis([("PM2.5 now", f"{snap['current_pm2_5']:.0f} µg/m³", CATEGORIES[live_cat]), ("PM10 now", f"{snap['current_pm10']:.0f} µg/m³", "Open-Meteo"),
                 ("Temperature", f"{snap['temperature']:.0f} °C", ""), ("Humidity", f"{snap['humidity']:.0f}%", ""), ("Pressure", f"{snap['pressure']:.0f} hPa", "")])
        a, b = st.columns([1.8, 1], gap="medium")
        with a:
            st.markdown("**Last four days**")
            lf = go.Figure()
            lf.add_scatter(x=snap["trend_times"], y=snap["trend_pm2_5"], mode="lines", name="PM2.5", line=dict(color=ui.ACCENT, width=2.5))
            lf.add_scatter(x=snap["trend_times"], y=snap["trend_pm10"], mode="lines", name="PM10", line=dict(color=ui.MUTED, width=2, dash="dot"))
            lf.update_layout(height=320, yaxis=dict(title="µg/m³", rangemode="tozero"), hovermode="x unified")
            ui.chart(lf, key="live_trend", config=dict(displayModeBar=False))
        with b:
            ui.panel("<b>Model against the live feed</b>" + ui.rows([
                ("Live feed says", ui.tag(live_cat)), ("Model says", ui.tag(mg)), ("Model's probability", f"{mean_p[mg]:.0%}"),
                ("Agreement", "Same category" if mg == live_cat else f"{abs(mg - live_cat)} off")]))
            st.caption(f"Average over {len(XL)} locations. The live feed has one value for the whole area, so this tab does not show street-level differences. "
                       f"Observed {snap['observation_time'].strftime('%d %b, %H:%M')} IST.")
    except live_data.LiveDataError:
        st.session_state["live_on"] = False
        st.warning("Live data isn't available right now. Check the internet connection, then press Get live data again.")

for tab, draw in ((tab_map, map_tab), (tab_test, test_tab), (tab_explain, explain_tab), (tab_results, results_tab), (tab_live, live_tab)):
    with tab:
        draw()

st.caption("Data: AirDelhi (NeurIPS 2023), 13 buses, November 2020 to January 2021. Categories follow India's CPCB PM2.5 limits. "
           "M.Tech research project, NIT Rourkela.")
