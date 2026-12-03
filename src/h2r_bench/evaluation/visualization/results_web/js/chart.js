// Small line chart: one y-axis, hairline grid, 2px lines, 8px markers, legend for >= 2 series.
import { el } from "./dom.js";
import { number } from "./format.js";

const NS = "http://www.w3.org/2000/svg";
const svg = (tag, attrs = {}, text) => {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
};
function ticks(lo, hi, n = 5) {
  if (lo === hi) return [lo];
  const step = 10 ** Math.floor(Math.log10((hi - lo) / n));
  const nice = [1, 2, 5, 10].map((m) => m * step).find((s) => (hi - lo) / s <= n) || step * 10;
  const out = [];
  for (let v = Math.ceil(lo / nice) * nice; v <= hi + nice * 1e-9; v += nice) out.push(Number(v.toPrecision(12)));
  return out;
}
// series: [{label, cls, points: [{x, y, title, onClick, current}]}]
export function lineChart(series, { xLabel, yLabel, unit }) {
  const W = 720, H = 240, L = 56, R = 16, T = 12, B = 40;
  const points = series.flatMap((s) => s.points);
  const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const y0 = unit === "%" ? 0 : Math.min(0, ...ys), y1 = unit === "%" ? 100 : Math.max(...ys) || 1;
  const x = (v) => L + (x1 === x0 ? (W - L - R) / 2 : ((v - x0) / (x1 - x0)) * (W - L - R));
  const y = (v) => H - B - ((v - y0) / (y1 - y0 || 1)) * (H - T - B);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${yLabel} by ${xLabel}`, class: "chart" });
  for (const v of ticks(y0, y1, 4)) {
    root.append(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid" }));
    root.append(svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end", class: "tick" }, number(v, unit)));
  }
  for (const v of x1 === x0 ? [x0] : ticks(x0, x1, 6)) root.append(svg("text", { x: x(v), y: H - B + 18, "text-anchor": "middle", class: "tick" }, v.toLocaleString()));
  root.append(svg("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, class: "axis" }));
  root.append(svg("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle", class: "tick" }, xLabel));
  for (const s of series) {
    const sorted = [...s.points].sort((a, b) => a.x - b.x);
    const unique = new Set(sorted.map((p) => p.x)).size === sorted.length; // Repeated x: separate evaluations, not a path.
    if (unique && sorted.length > 1) root.append(svg("path", { d: sorted.map((p, i) => `${i ? "L" : "M"}${x(p.x)},${y(p.y)}`).join(" "), class: `line ${s.cls}` }));
    for (const p of sorted) {
      const g = svg("g", { tabindex: 0, role: "button", class: "point", "aria-label": p.title });
      g.append(svg("circle", { cx: x(p.x), cy: y(p.y), r: 12, class: "hit" }), svg("circle", { cx: x(p.x), cy: y(p.y), r: p.current ? 6 : 4, class: `dot ${s.cls}${p.current ? " current" : ""}` }), svg("title", {}, p.title));
      g.addEventListener("click", p.onClick);
      g.addEventListener("keydown", (e) => { if (e.key === "Enter") p.onClick(); });
      root.append(g);
    }
  }
  const legend = series.length > 1 ? el("div", { class: "legend" }, ...series.map((s) => el("span", {}, el("i", { class: `swatch ${s.cls}` }), s.label))) : null;
  return el("figure", { class: "chart-box" }, el("figcaption", { class: "muted", text: yLabel }), root, legend);
}
