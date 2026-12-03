// One method: every dataset and sequence, with pooled dataset rows.
import { el } from "./dom.js";
import { names } from "./format.js";
import { href, rerender } from "./main.js";
import { methodLabel, aggregateSets } from "./cells.js";
import { groupTabs, resultTable } from "./tables.js";

export function renderMethod(params, model, page) {
  const column = model.column(params.column);
  const conditions = params.cond === "split" ? model.conditions : model.conditions.filter((c) => c.id === params.cond);
  const { nav, metrics } = groupTabs(model, params);
  const sample = model.results.find((r) => r.column === column.key);
  const parts = [
    el("p", { class: "crumbs" }, el("a", { href: href("matrix"), text: "Matrix" }), " › Method"),
    el("h1", {}, methodLabel(column)),
    el("p", { class: "muted", text: sample ? `Reported identity: ${sample.method}${sample.variant ? ` · variant ${sample.variant}` : ""}` : "No results in this context." }),
    nav,
  ];
  const std = params.std === "1";
  for (const cond of conditions) {
    parts.push(el("h2", { text: `Condition: ${cond.label}` }));
    for (const d of model.datasets([cond.id])) {
      const sets = aggregateSets(model, cond.id, d, d.cases, column.key);
      const evaluated = d.cases.filter((c) => model.versions(cond.id, d.name, c.id, column.key).length).length;
      parts.push(el("h3", { text: `${d.name} · ${evaluated}/${d.cases.length} sequences evaluated` }));
      const rows = [];
      for (const s of sets) {
        const a = model.aggregate(s.ids);
        const head = [el("strong", { text: "Pooled" }), names(s.seed)];
        if (a === undefined) rows.push({ head, summary: { metrics: {} }, version: "Loading…" });
        else if (a.error) rows.push({ head, summary: { metrics: {} }, version: a.error });
        else rows.push({ head, summary: a, version: `${s.ids.length}/${d.cases.length} sequences · ${a.n_success}/${a.n_expected} successful` });
      }
      for (const c of d.cases) {
        const shown = model.shown(cond.id, d.name, c.id, column.key);
        const label = el("a", { href: href("sequence", { dataset: d.name, case: c.id }), text: c.label });
        if (!shown.length) rows.push({ head: [label, "—"], result: null });
        for (const r of shown) rows.push({ head: [label, names(r.training_seed)], result: r });
      }
      parts.push(resultTable(model, metrics, ["Sequence", "Training seed"], rows, { std, onPin: rerender }));
    }
  }
  page.replaceChildren(...parts);
}
