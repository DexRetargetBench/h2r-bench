// Home page: sequences grouped by dataset × methods, one metric per cell.
import { breakable, el } from "./dom.js";
import { value, scale, shade, number, metricText, progressText } from "./format.js";
import { href, go, rerender } from "./main.js";
import { chip, methodLabel, metricInfo, metricLabel, resultTitle, commonCases } from "./cells.js";
import { videoButton } from "./video.js";

const collapsed = new Set();

export function renderMatrix(params, model, page) {
  const metric = params.metric;
  const hidden = new Set((params.hide || "").split("|").filter(Boolean));
  const columns = model.columns.filter((c) => !hidden.has(c.key));
  const conditions = params.cond === "split" ? model.conditions : model.conditions.filter((c) => c.id === params.cond);
  const datasets = model.datasets(conditions.map((c) => c.id));
  const common = params.common === "1";
  const std = params.std === "1";
  const label = metricLabel(model, metric);
  const info = metricInfo(model, metric);
  const values = [];
  for (const d of datasets) for (const c of d.cases) for (const cond of conditions) for (const col of columns)
    for (const r of model.shown(cond.id, d.name, c.id, col.key)) values.push(value(r.metrics[metric]));
  const sc = scale(values, info.unit, info.direction);

  const picker = el("details", { class: "picker" }, el("summary", { text: `Methods: ${columns.length}/${model.columns.length}` }),
    ...model.columns.map((col) => el("label", { class: "check" },
      el("input", { type: "checkbox", checked: !hidden.has(col.key), onchange: (e) => {
        const next = new Set(hidden);
        if (e.target.checked) next.delete(col.key); else next.add(col.key);
        go("matrix", { hide: [...next].join("|") || null });
      } }), methodLabel(col))));
  const commonToggle = el("label", { class: "check", title: "Pool only sequences that every visible method has evaluated in this condition. Off: each method pools all of its own evaluated sequences." },
    el("input", { type: "checkbox", checked: common, onchange: (e) => go("matrix", { common: e.target.checked ? "1" : null }) }),
    "Summary rows: sequences common to all visible methods");
  const legend = el("p", { class: "legend-text muted" },
    el("span", { class: "ramp", "aria-hidden": "true" }),
    sc.absolute ? ` ${label}: shade from 0 (light) to 100% (dark).`
      : sc.n ? ` ${label}: darker is better; range ${number(sc.lo, info.unit)}–${number(sc.hi, info.unit)} over visible sequence cells.`
        : ` ${label}: no valid values in the visible cells.`,
    model.release ? " Cells show the result selected in this release; hover for provenance, click for details and episodes."
      : " Cells show the newest scored report per training seed; hover for provenance, click for versions and episodes.");
  // Every video of one column and condition in row order, so the player can step through sequences.
  const playlist = (cond, col) => () => datasets.flatMap((d) => d.cases.flatMap((c) =>
    model.shown(cond.id, d.name, c.id, col.key).filter((r) => r.videos.length)));
  const nVideos = conditions.reduce((n, cond) => n + columns.reduce((m, col) => m + playlist(cond, col)().length, 0), 0);
  for (const cond of conditions) if (cond.note) legend.append(` ${cond.label}: ${cond.note}`);
  if (nVideos) legend.append(` ▶ plays a recorded evaluation video (${nVideos} cell${nVideos > 1 ? "s" : ""} in view); ←/→ step through the column.`);

  const table = el("table", { class: "matrix" });
  const head = el("thead");
  const top = el("tr", {}, el("th", { class: "corner", rowspan: conditions.length > 1 ? 2 : 1, text: "Dataset / sequence" }));
  for (const col of columns)
    top.append(el("th", { colspan: conditions.length, scope: "colgroup" },
      el("a", { href: href("method", { column: col.key }), title: `All results of ${col.key}` }, methodLabel(col))));
  head.append(top);
  if (conditions.length > 1) {
    const sub = el("tr");
    for (const _ of columns) for (const cond of conditions) sub.append(el("th", { class: "sub", title: cond.note, text: cond.label }));
    head.append(sub);
  }
  table.append(head);

  const efficiency = metric === "synthesis_time_ratio";
  const summaryOptions = { metric, label, sc, std, common };
  const average = el("tr", { class: "dataset" }, el("th", { scope: "row" },
    el("strong", { text: "All sequences" }), el("small", { text: efficiency ? " · total processing time / total demo time" : " · mean" })));
  for (const col of columns) for (const cond of conditions)
    average.append(summaryCell(model, datasets, cond, col, columns, summaryOptions, efficiency || metric === "training_iterations"));
  table.append(el("tbody", {}, average));

  for (const d of datasets) {
    const body = el("tbody");
    const open = !collapsed.has(d.name);
    const row = el("tr", { class: "dataset" }, el("th", { scope: "rowgroup" },
      el("button", { class: "link", "aria-expanded": String(open), onclick: () => { open ? collapsed.add(d.name) : collapsed.delete(d.name); rerender(); } },
        `${open ? "▾" : "▸"} ${d.name}`), el("small", { text: ` ${d.cases.length} sequences` })));
    for (const col of columns) for (const cond of conditions) row.append(summaryCell(model, [d], cond, col, columns, summaryOptions, true));
    body.append(row);
    if (open) for (const c of d.cases) {
      const tr = el("tr");
      const mixed = conditions.some((cond) => model.rowIdentities(cond.id, d.name, c.id, columns.map((x) => x.key)).size > 1);
      tr.append(el("th", { scope: "row" },
        el("a", { href: href("sequence", { dataset: d.name, case: c.id }) }, breakable(c.label)),
        mixed ? el("span", { class: "warn", title: "Methods in this row were evaluated on different tasks (task_id). Values are shown side by side but are not a controlled comparison.", text: " ⚠ differs" }) : null));
      for (const col of columns) for (const cond of conditions)
        tr.append(sequenceCell(model, cond, d, c, col, { metric, label, sc, std, playlist: playlist(cond, col) }));
      body.append(tr);
    }
    table.append(body);
  }
  page.replaceChildren(...scopeNotes(model), el("div", { class: "toolbar" }, picker, commonToggle), legend,
    datasets.length ? el("div", { class: "table-wrap" }, table) : el("p", { class: "empty", text: "No results in this context and condition." }));
}

function summaryCell(model, datasets, cond, col, columns, options, pooled) {
  const { metric, label, sc, common } = options;
  if (cond.methods && !cond.methods.includes(col.key)) return el("td", { class: "missing", text: "Not targeted" });
  const bySeed = new Map();
  for (const d of datasets) {
    const cases = common ? commonCases(model, cond.id, d, columns) : d.cases;
    for (const c of cases) for (const r of model.shown(cond.id, d.name, c.id, col.key)) {
      if (!bySeed.has(r.training_seed)) bySeed.set(r.training_seed, []);
      bySeed.get(r.training_seed).push(r);
    }
  }
  if (!bySeed.size) return el("td", { class: "missing", text: common ? "No common sequences" : "Not evaluated" });
  const total = datasets.reduce((count, d) => count + d.cases.length, 0);
  if (pooled) return aggregateCell(model, col, bySeed, total, options);
  const td = el("td", { class: "cell aggregate" });
  for (const [seed, results] of bySeed) {
    const protocols = new Set(results.map((r) => JSON.stringify([r.scoring, r.aggregation_policy, r.context_fields.protocol_id])));
    if (protocols.size > 1) {
      td.append(el("span", { class: "chip empty", title: "Scoring versions or protocols differ across sequences.", text: "unavailable" }));
      continue;
    }
    const metrics = results.map((r) => r.metrics[metric]).filter((m) => Number.isFinite(value(m)));
    const mean = metrics.length ? metrics.reduce((sum, m) => sum + value(m), 0) / metrics.length : null;
    const title = `${label} · Training seed ${seed ?? "unrecorded"}\nEqual weight per sequence with a recorded metric value.`;
    const node = el("span", { class: mean === null ? "chip empty" : "chip", style: shade(sc.t(mean)), title,
      text: metricText({ mean, unit: metrics[0]?.unit, status: metrics.some((m) => m.status === "estimated") ? "estimated" : undefined }) });
    if (bySeed.size > 1) node.append(el("small", { text: `s${seed ?? "unrecorded"}` }));
    td.append(node, el("small", { class: "muted", text: `${metrics.length}/${total} sequences` }));
  }
  return td;
}

function sequenceCell(model, cond, d, c, col, { metric, label, sc, std, playlist }) {
  if (cond.methods && !cond.methods.includes(col.key)) return el("td", { class: "missing", text: "Not targeted" });
  const shown = model.shown(cond.id, d.name, c.id, col.key);
  if (!shown.length) return el("td", { class: "missing", text: "Not evaluated" });
  const td = el("td", { class: "cell" });
  const link = el("a", { href: href("result", { result: shown[0].id }), class: "chips" });
  for (const r of shown) link.append(chip(r.metrics[metric], { scale: sc, std, label, title: resultTitle(model, r),
    seedLabel: shown.length > 1 ? `s${r.training_seed}` : null }));
  const recorded = shown.find((r) => r.videos.length);
  td.append(recorded ? el("span", { class: "cell-line" }, link, videoButton(model, recorded, playlist)) : link);
  const notes = [];
  if (metric === "success_rate_pct" && shown.length === 1) notes.push(`${shown[0].n_success}/${shown[0].n_expected}`);
  if (shown.some((r) => !model.isLatest(r))) notes.push("pinned");
  for (const r of shown) {
    if (r.release?.variant && r.column !== `${r.method} · ${r.variant}`) notes.push(`variant ${r.release.variant}`);
    if (r.release && r.checkpoint?.progress) {
      const seed = shown.length > 1 ? `s${r.training_seed} · ` : "";
      const counted = metric === "training_iterations" && r.release.efficiency;
      notes.push(seed + (counted ? `${counted.n_success}/${counted.n_expected} at this checkpoint · results from ` : "")
        + progressText(r.checkpoint));
    }
  }
  for (const r of shown) if (r.method_rollout) notes.push(`method verdict ${r.method_rollout.verdict.n_success}/${r.method_rollout.verdict.n_reported}`);
  if (notes.length) td.append(el("small", { class: "muted", text: notes.join(" · ") }));
  return td;
}

function aggregateCell(model, col, bySeed, total, { metric, label, sc, std, common }) {
  const td = el("td", { class: "cell aggregate" });
  const chips = el("span", { class: "chips" });
  let partial = false;
  const counts = [];
  for (const [seed, results] of bySeed) {
    const a = model.aggregate(results.map((r) => r.id));
    const covered = `${results.length}/${total}`;
    counts.push(covered);
    partial ||= !common && results.length < total;
    if (a === undefined) chips.append(el("span", { class: "chip empty", text: "…" }));
    else if (a.error) chips.append(el("span", { class: "chip empty", title: a.error, text: "unavailable" }));
    else chips.append(chip(a.metrics[metric], { scale: sc, std, label,
      title: `${col.label} · training seed ${seed ?? "unrecorded"} · pooled over ${covered} sequences\nSuccess: ${a.n_success}/${a.n_expected} trajectories${a.n_duplicates_removed ? `\n${a.n_duplicates_removed} repeated rollouts counted once` : ""}`,
      seedLabel: bySeed.size > 1 ? `s${seed}` : null }));
  }
  td.append(chips, el("small", { class: "muted", text: counts.join(" · ") }));
  if (partial) {
    td.classList.add("partial");
    td.title = "Covers only part of the selected sequences.";
  }
  return td;
}

// Report scope: a saved or previewed comparison lists recorded condition differences.
// Release: progress per method and condition, and selections that can no longer be shown.
function scopeNotes(model) {
  const scope = model.index.scope;
  const release = model.release;
  if (release) {
    const notes = [el("details", { class: "notice" },
      el("summary", { text: `${release.title}: ${release.frozen ? "frozen" : "draft"} release of suite ${release.suite}`
        + `${release.derived_from ? ` · derived from ${release.derived_from}` : ""} · training seeds ${release.training_seeds.join(", ")}` }),
      ...release.progress.map((p) => el("div", {}, `${model.column(p.method).label} · ${model.condition(p.condition)?.label}: `,
        el("span", { class: p.filled < p.target ? "muted" : null, text: `${p.filled}/${p.target} cells` }))))];
    if (release.issues.length) notes.push(el("details", { class: "notice warn" },
      el("summary", { text: `${release.issues.length} selected results cannot be shown` }),
      ...release.issues.map((issue) => el("div", { text: issue }))));
    return notes;
  }
  if (!scope) return [];
  const notes = [];
  const comparison = scope.comparison;
  if (comparison) {
    notes.push(el("p", { class: "notice", text: `Descriptive comparison · ${comparison.n_duplicates_removed} repeated rollout references removed. Training seeds stay separate; no paired statistics are inferred.` }));
    if (comparison.issues.length) notes.push(el("details", { class: "notice" },
      el("summary", { text: `${comparison.issues.length} condition or coverage differences / missing records` }),
      ...comparison.issues.map((issue) => el("div", {}, `${issue.case_id || "All"} · ${issue.field}: `,
        el("span", { class: "muted", text: Object.entries(issue.values).map(([id, v]) => `${id}=${JSON.stringify(v)}`).join("; ") })))));
  }
  for (const [key, quantity] of [["jerk", "jerk"], ["acceleration", "acceleration"], ["contact", "contact chattering"]]) {
    const paired = (scope[`paired_${key}`] || []).filter((p) => p.methods.length > 1);
    if (paired.length) notes.push(el("details", { class: "notice" },
      el("summary", { text: `Common complete-rollout paired ${quantity}` }),
      el("pre", { text: JSON.stringify(paired, null, 2) })));
  }
  return notes;
}
