// One sequence: every method's result in full metric detail, per condition and training seed.
import { breakable, el } from "./dom.js";
import { value, short, names } from "./format.js";
import { href, rerender } from "./main.js";
import { methodLabel, metricInfo } from "./cells.js";
import { groupTabs, resultTable } from "./tables.js";
import { videoComparison } from "./video.js";

export function renderSequence(params, model, page) {
  const { dataset, case: caseId } = params;
  const conditions = params.cond === "split" ? model.conditions : model.conditions.filter((c) => c.id === params.cond);
  const any = model.results.find((r) => r.dataset === dataset && r.case_id === caseId);
  if (!any) return page.replaceChildren(el("p", { class: "empty", text: "This sequence has no results in the selected context." }));
  const { nav, metrics } = groupTabs(model, params);
  const info = metricInfo(model, params.metric);
  const parts = [
    el("p", { class: "crumbs" }, el("a", { href: href("matrix"), text: "Matrix" }), ` › ${dataset} › `),
    el("h1", {}, breakable(any.label)), el("p", { class: "muted", text: `case_id ${caseId}` }), nav,
  ];
  for (const cond of conditions) {
    const rows = [];
    const videoRows = [];
    const identities = new Map();
    for (const col of model.columns) {
      const shown = model.shown(cond.id, dataset, caseId, col.key);
      for (const r of shown) for (const id of r.task_ids) identities.set(id, [...(identities.get(id) || []), col.label]);
      if (!shown.length) rows.push({ head: [methodLabel(col), "—"], result: null });
      if (!shown.length) videoRows.push({ columnKey: col.key, result: null });
      for (const r of shown) videoRows.push({ columnKey: col.key, result: r });
      for (const r of shown) rows.push({ head: [methodLabel(col), names(r.training_seed)], result: r, column: col });
    }
    const max = Math.max(...rows.filter((r) => r.result).map((r) => value(r.result.metrics[params.metric]) ?? 0), 0);
    const bar = params.metric in metrics ? { metric: params.metric, render: (v, row) => {
      const width = info.unit === "%" ? v : max ? (v / max) * 100 : 0;
      return el("span", { class: "bar", "aria-hidden": "true" },
        el("i", { class: row.column?.slot ? `series-${row.column.slot}` : "neutral", style: { width: `${Math.max(0, Math.min(100, width))}%` } }));
    } } : null;
    parts.push(el("h2", { text: `Condition: ${cond.label}` }));
    if (identities.size > 1)
      parts.push(el("p", { class: "warn" }, "⚠ Methods were evaluated on different tasks: ",
        [...identities].map(([id, cols]) => `${short(id)} (${cols.join(", ")})`).join("; "), ". Compare with care."));
    parts.push(resultTable(model, metrics, ["Method", "Training seed"], rows, { std: params.std === "1", onPin: rerender, bar }));
    const videos = videoComparison(model, videoRows);
    if (videos) parts.push(videos);
  }
  page.replaceChildren(...parts);
}
