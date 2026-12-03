// Metric-group tabs and the wide result table shared by sequence and method pages.
import { el } from "./dom.js";
import { metricText, metricTitle, value, names } from "./format.js";
import { href, go, route } from "./main.js";
import { versionSelect } from "./cells.js";

export function groupTabs(model, params) {
  const groups = Object.keys(model.index.metric_groups);
  const active = groups.includes(params.group) ? params.group
    : groups.find((g) => params.metric in model.index.metric_groups[g]) || groups[0];
  const nav = el("nav", { class: "tabs", "aria-label": "Metric groups" },
    ...groups.map((g) => el("button", { type: "button", class: g === active ? "active" : null, onclick: () => go(route().page, { group: g }), text: g })));
  return { nav, metrics: model.index.metric_groups[active] };
}
// Hide metrics that are not applicable to every shown result, e.g. articulation on rigid objects.
export function applicable(metrics, results) {
  return Object.entries(metrics).filter(([key]) => results.some((r) => r && !r.metrics?.[key]?.not_applicable));
}
// rows: {head: [cells...], result, metrics?} — result null renders "Not evaluated".
export function resultTable(model, metrics, headers, rows, { std, onPin, bar }) {
  const shown = applicable(metrics, rows.map((r) => r.summary || r.result));
  const table = el("table", { class: "results" });
  table.append(el("thead", {}, el("tr", {}, ...headers.map((h) => el("th", { text: h })), el("th", { text: "Version" }),
    ...shown.map(([, label]) => el("th", { class: "num", text: label })), el("th", { text: "" }))));
  const body = el("tbody");
  for (const row of rows) {
    const tr = el("tr", {}, ...row.head.map((cell) => el("td", {}, cell)));
    const source = row.summary || row.result;
    if (!source) {
      tr.append(el("td", { class: "missing", colspan: shown.length + 2, text: "Not evaluated" }));
      body.append(tr);
      continue;
    }
    tr.append(el("td", {}, row.result ? versionSelect(model, row.result, onPin) : row.version || ""));
    for (const [key, label] of shown) {
      const m = source.metrics?.[key];
      const td = el("td", { class: `num${value(m) === null ? " null" : ""}`, title: metricTitle(label, m), text: metricText(m, std) });
      if (bar && key === bar.metric && value(m) !== null) td.prepend(bar.render(value(m), row));
      tr.append(td);
    }
    tr.append(el("td", {}, row.result ? el("a", { href: href("result", { result: row.result.id }), text: "Episodes ›" }) : ""));
    body.append(tr);
  }
  table.append(body);
  return el("div", { class: "table-wrap" }, table);
}
export const seedText = (r) => `seed ${names(r.training_seed)}`;
