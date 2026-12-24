"""Look and feel: colours, CSS, chart theme and small HTML components."""

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from virtual_sensing import CATEGORIES

BG, SURFACE, BORDER = "#0e1217", "#161b22", "#2b333e"
TEXT, MUTED, ACCENT = "#e8ecf1", "#a7b1be", "#4c9be8"
NEUTRAL = "#6b7684"
COLORS = ["#2f9e62", "#a3c644", "#f3c431", "#f08c2b", "#e2463a", "#a81e62"]  # Good ... Severe
RANGES = ["0–30", "31–60", "61–90", "91–120", "121–250", "over 250"]
FONT = "'Source Sans Pro','Source Sans 3','Segoe UI',system-ui,sans-serif"

pio.templates["console"] = go.layout.Template(layout=dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family=FONT, color=TEXT, size=13),
    colorway=[ACCENT, "#f08c2b", "#a7b1be", "#6b7684"],
    xaxis=dict(showgrid=False, zerolinecolor=BORDER, linecolor=BORDER, tickfont=dict(color=MUTED, size=12), title=dict(font=dict(color=MUTED, size=13), standoff=8), automargin=True),
    yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER, tickfont=dict(color=MUTED, size=12), title=dict(font=dict(color=MUTED, size=13), standoff=8), automargin=True),
    legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title_text=""),
    margin=dict(t=36, b=8, l=8, r=8), hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font_color=TEXT),
))
pio.templates.default = "console"

CSS = f"""
<style>
[data-testid="stApp"], [data-testid="stHeader"] {{ background:{BG}; color:{TEXT}; }}
[data-testid="stMainBlockContainer"] {{ max-width:1560px; padding:2.6rem 2rem 2rem; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color:{MUTED} !important; opacity:1 !important; font-size:.9rem; }}
h2, h3 {{ letter-spacing:-.01em; }}
[data-testid="stMarkdownContainer"] h3 {{ font-size:1.15rem; padding:.2rem 0; }}
.top {{ display:flex; justify-content:space-between; align-items:flex-end; gap:2rem; flex-wrap:wrap; }}
.top h1 {{ font-size:1.65rem; font-weight:700; margin:0; padding:0; }}
.top p {{ color:{MUTED}; margin:.15rem 0 0; font-size:1rem; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(165px,1fr)); gap:.75rem; margin:.2rem 0 .8rem; }}
.kpi, .panel {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:8px; padding:.8rem 1rem; }}
.kpi .l {{ color:{MUTED}; font-size:.88rem; }}
.kpi .v {{ font-size:1.6rem; font-weight:650; line-height:1.25; font-variant-numeric:tabular-nums; }}
.kpi .n {{ color:{MUTED}; font-size:.84rem; }}
.panel {{ margin-bottom:.75rem; }}
.panel .big {{ font-size:2.1rem; font-weight:700; line-height:1.15; font-variant-numeric:tabular-nums; }}
.panel .unit {{ font-size:1rem; color:{MUTED}; font-weight:400; }}
.row {{ display:flex; justify-content:space-between; gap:1rem; padding:.28rem 0; border-top:1px solid {BORDER}; font-size:.95rem; }}
.row span:first-child {{ color:{MUTED}; }} .row span:last-child {{ font-variant-numeric:tabular-nums; text-align:right; }}
.tag {{ display:inline-flex; align-items:center; gap:.4rem; font-weight:600; }}
.sw {{ width:.8rem; height:.8rem; border-radius:2px; display:inline-block; flex:none; }}
.legend {{ display:flex; flex-wrap:wrap; gap:.3rem 1.1rem; color:{MUTED}; font-size:.9rem; margin:.1rem 0 .5rem; }}
.legend .tag {{ font-weight:400; }}
.note {{ border:1px solid {BORDER}; background:{SURFACE}; border-radius:8px; padding:.75rem 1rem; color:{TEXT}; margin:.3rem 0 1rem; }}
</style>
"""


def esc(x):
    return html.escape(str(x))


def tag(cat):
    return f'<span class="tag"><span class="sw" style="background:{COLORS[int(cat)]}"></span>{CATEGORIES[int(cat)]}</span>'


def kpis(items):
    cells = "".join(f'<div class="kpi"><div class="l">{esc(l)}</div><div class="v">{esc(v)}</div><div class="n">{esc(n)}</div></div>'
                    for l, v, n in items)
    st.markdown(f'<div class="kpis">{cells}</div>', unsafe_allow_html=True)


def rows(pairs):
    return "".join(f'<div class="row"><span>{a}</span><span>{b}</span></div>' for a, b in pairs)


def panel(body):
    st.markdown(f'<div class="panel">{body}</div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def legend(extra=()):
    items = [(c, f"{n} ({r})") for n, c, r in zip(CATEGORIES, COLORS, RANGES)] + list(extra)
    st.markdown('<div class="legend">' + "".join(
        f'<span class="tag"><span class="sw" style="background:{c}"></span>{n}</span>' for c, n in items) + "</div>",
        unsafe_allow_html=True)


# Raster tiles inside a self-contained style: if the tile server can't be
# reached, the cells still draw on a plain dark background.
def basemap(streets=True):
    style = {"version": 8, "sources": {}, "layers": [{"id": "bg", "type": "background", "paint": {"background-color": "#12171e"}}]}
    if streets:
        style["sources"]["osm"] = {
            "type": "raster", "tileSize": 256, "maxzoom": 19, "attribution": "© OpenStreetMap contributors",
            "tiles": ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"]}
        # Greyscale and inverted, so the light street map suits the dark page.
        style["layers"].append({"id": "osm", "type": "raster", "source": "osm", "paint": {
            "raster-saturation": -1, "raster-brightness-min": 0.62, "raster-brightness-max": 0.07}})
    return style


def squares(cells, half_lat=0.0043, half_lon=0.0049):
    feats = []
    for r in cells.itertuples():
        a, b, c, d = r.lon - half_lon, r.lon + half_lon, r.lat - half_lat, r.lat + half_lat
        feats.append({"type": "Feature", "id": r.Index, "properties": {},
                      "geometry": {"type": "Polygon", "coordinates": [[[a, c], [b, c], [b, d], [a, d], [a, c]]]}})
    return {"type": "FeatureCollection", "features": feats}


def cell_layer(geo, ids, z, colors, line_color, line_width, text, opacity=0.8):
    n = len(colors)
    scale = [[(i + e) / n, c] for i, c in enumerate(colors) for e in (0, 1)]
    return go.Choroplethmap(
        geojson=geo, locations=list(ids), z=list(z), zmin=-0.5, zmax=n - 0.5, colorscale=scale, showscale=False,
        marker=dict(opacity=opacity, line=dict(color=line_color, width=line_width)),
        text=list(text), hovertemplate="%{text}<extra></extra>",
        selected=dict(marker=dict(opacity=opacity)), unselected=dict(marker=dict(opacity=opacity)))


def map_layout(fig, center, zoom, height, streets):
    fig.update_layout(height=height, margin=dict(t=0, b=0, l=0, r=0), clickmode="event+select", dragmode="pan",
                      uirevision="keep", map=dict(style=basemap(streets), center=center, zoom=zoom, uirevision="keep"))
    return fig


THEME = {"base": "dark", "primaryColor": ACCENT, "backgroundColor": BG, "secondaryBackgroundColor": SURFACE, "textColor": TEXT}


def apply_theme():
    """Older Streamlit versions only read .streamlit/config.toml from the
    folder you launch from. Set the theme here too so it always applies."""
    if st.get_option("theme.base") == "dark" and st.get_option("theme.backgroundColor") == BG:
        return
    try:
        for k, v in THEME.items():
            st._config.set_option(f"theme.{k}", v)
    except Exception:  # private API: the CSS still keeps the page readable
        return
    st.rerun()


def chart(fig, **kw):
    return st.plotly_chart(fig, theme=None, **kw)
