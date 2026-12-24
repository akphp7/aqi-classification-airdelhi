// One colour scale for the whole product: PM2.5 only. Lightness falls as
// pollution rises, so order survives colour blindness and a bad projector.
export const LIMITS = [30, 60, 90, 120, 250];
export const NAMES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"];
export const STOPS = [[0, "#cfe3cc"], [30, "#b4d2a6"], [60, "#dcd07a"], [90, "#ecb455"], [120, "#e08a42"], [185, "#c65540"], [250, "#9c3140"], [350, "#661f3e"], [500, "#371530"]];

const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const table = Array.from({ length: 501 }, (_, v) => {
  let i = 1; while (i < STOPS.length - 1 && STOPS[i][0] < v) i++;
  const [a, ca] = STOPS[i - 1], [b, cb] = STOPS[i], t = Math.min(1, Math.max(0, (v - a) / (b - a)));
  const A = rgb(ca), B = rgb(cb);
  return `rgb(${A.map((x, k) => Math.round(x + (B[k] - x) * t)).join()})`;
});
export const color = v => table[Math.max(0, Math.min(500, Math.round(v)))];
export const category = v => { const i = LIMITS.findIndex(l => v <= l); return i < 0 ? 5 : i; };

// Tiny SVG helpers
export const el = (tag, at = {}, kids = "") => `<${tag}${Object.entries(at).map(([k, v]) => ` ${k}="${v}"`).join("")}>${Array.isArray(kids) ? kids.join("") : kids}</${tag}>`;
export const svg = (w, h, kids, label) => el("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": label }, kids);
export const text = (x, y, s, at = {}) => el("text", { x, y, ...at }, s);
export const line = (x1, y1, x2, y2, stroke = "#dde1e5", w = 1, at = {}) => el("line", { x1, y1, x2, y2, stroke, "stroke-width": w, ...at });

export const CATS = [15, 45, 75, 105, 185, 345].map(color);           // one flat colour per category
