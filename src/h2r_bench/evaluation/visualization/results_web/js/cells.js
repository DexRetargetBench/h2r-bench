// Shared table pieces: metric chips, method labels, version selectors and aggregate sets.
import { el } from "./dom.js";
import { metricText, metricTitle, value, shade, names, date, progressText } from "./format.js";

// The conditions in view: the selected one, or all of them side by side.
export function selectedConditions(model, params) {
  return params.cond === "split" ? model.conditions : model.conditions.filter((c) => c.id === params.cond);
}
export function metricLabel(model, metric) {
  for (const metrics of Object.values(model.index.metric_groups)) if (metrics[metric]) return metrics[metric];
  return metric;
}
export function metricInfo(model, metric) {
  const sample = model.results.find((r) => r.metrics[metric])?.metrics[metric];
  return { unit: sample?.unit, direction: sample?.direction || "higher" };
}
export function methodLabel(column, extra) {
  return el("span", { class: "method" },
    el("i", { class: column.slot ? `swatch series-${column.slot}` : "swatch neutral", "aria-hidden": "true" }), column.label, extra || null);
}
export function chip(m, { scale, std, label, seedLabel, title }) {
  const s = shade(scale ? scale.t(value(m)) : null);
  const node = el("span", { class: `chip${value(m) === null ? " empty" : ""}`, style: s || undefined, title: [title, metricTitle(label, m)].filter(Boolean).join("\n") },
    metricText(m, std));
  if (seedLabel) node.append(el("small", { text: seedLabel }));
  return node;
}
export function resultTitle(model, r) {
  return [`${model.column(r.column).label} · training seed ${names(r.training_seed)}`, `${r.label} · ${model.condition(r.condition)?.label}`,
    `Checkpoint: ${progressText(r.checkpoint)}`, `Report: ${r.batch_id || "preview"} / ${r.report_name} · ${date(r.created_at)}`,
    `Success: ${r.n_success}/${r.n_expected} trajectories${model.isLatest(r) ? "" : " · pinned older version"}`].join("\n");
}
export function versionSelect(model, r, onChange) {
  const versions = model.versions(r.condition, r.dataset, r.case_id, r.column).filter((v) => v.training_seed === r.training_seed);
  if (versions.length < 2) return el("span", { class: "muted", text: `${date(r.created_at)} · ${progressText(r.checkpoint)}` });
  const select = el("select", { "aria-label": `Version for ${r.label}`, onchange: () => { model.pin(model.byId.get(select.value)); onChange(); } },
    ...versions.map((v, i) => el("option", { value: v.id, text: `${i === 0 ? "Latest · " : ""}${date(v.created_at)} · ${progressText(v.checkpoint)} · ${v.batch_id || "preview"}` })));
  select.value = r.id;
  return select;
}
// Shown results per training seed over the given sequences, for a pooled aggregate.
export function aggregateSets(model, condition, dataset, cases, column) {
  const seeds = new Map();
  for (const c of cases) for (const r of model.shown(condition, dataset.name, c.id, column)) {
    const key = String(r.training_seed);
    if (!seeds.has(key)) seeds.set(key, { seed: r.training_seed, ids: [] });
    seeds.get(key).ids.push(r.id);
  }
  return [...seeds.values()];
}
export function commonCases(model, condition, dataset, columns) {
  return dataset.cases.filter((c) => columns.every((col) => model.versions(condition, dataset.name, c.id, col.key).length));
}
