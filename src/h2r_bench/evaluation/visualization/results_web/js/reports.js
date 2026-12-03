// Provenance: batches and their reports, report-scoped matrices and saved cross-batch comparisons.
import { api } from "./api.js";
import { el, message } from "./dom.js";
import { date, names } from "./format.js";
import { href } from "./main.js";

const tray = { selections: [], title: "Cross-batch comparison", previewId: null };
let catalog = null;
let query = "";

export async function renderReports(params, page, force = false) {
  if (!catalog || force) {
    page.replaceChildren(el("p", { class: "muted", text: "Loading reports…" }));
    try {
      catalog = await api("/api/catalog");
    } catch (error) {
      return message(error.message, true);
    }
  }
  draw(page);
}

function draw(page) {
  const search = el("input", { type: "search", placeholder: "Filter batches…", value: query, "aria-label": "Filter batches",
    oninput: (e) => { query = e.target.value; draw(page); requestAnimationFrame(() => { const s = page.querySelector("input[type=search]"); s.focus(); s.setSelectionRange(query.length, query.length); }); } });
  const list = el("div", { class: "batches" });
  for (const batch of catalog.batches.filter((b) => b.id.toLowerCase().includes(query.toLowerCase()))) {
    const card = el("section", { class: "batch" }, el("h2", { text: batch.id }),
      el("p", { class: "muted", text: `${batch.n_declared_runs ?? "Unknown"} declared runs · ${batch.status.replaceAll("_", " ")}${batch.error ? ` · ${batch.error}` : ""}` }));
    if (!batch.reports.length) card.append(el("p", { class: "muted", text: "Not scored. Run summarize-evaluations for this batch." }));
    for (const report of batch.reports) card.append(reportRow(batch, report, page));
    list.append(card);
  }
  page.replaceChildren(el("h1", { text: "Reports" }),
    el("p", { class: "muted", text: "The matrix pools all ordinary reports. Open a single report to see only its results, or select report groups to save a reproducible cross-batch comparison." }),
    comparisonTray(page), search, list);
}

function reportRow(batch, report, page) {
  if (report.status !== "ready")
    return el("div", { class: "report unavailable" }, el("strong", { text: report.name }), el("span", { class: "error", text: ` ${report.error}` }));
  const groups = el("div", { class: "groups", hidden: true });
  for (const g of report.groups) {
    const added = tray.selections.some((s) => s.report_id === report.id && s.groups[0] === g.id);
    groups.append(el("div", {}, el("button", { type: "button", class: "secondary", disabled: added, onclick: () => add(batch, report, g, page),
      text: added ? "Added" : "Add" }), ` ${g.group} · ${g.method} · training seed ${names(g.training_seed)} · ${g.evaluation_mode} · ${g.n_sequences} sequences`));
  }
  return el("div", { class: "report" },
    el("div", {}, el("strong", { text: report.comparison ? `${report.title} (comparison)` : report.name }),
      el("span", { class: "muted", text: ` · ${date(report.created_at)} · ${report.methods.join(", ")} · ${report.n_sequences} sequences · ${report.n_episodes} trajectories` })),
    el("div", { class: "actions" },
      el("a", { class: "button", href: href("matrix", { report: report.id, ctx: null, cond: null }, {}), text: "Open" }),
      el("a", { class: "button secondary", href: `/reports/${report.id}/results.md`, target: "_blank", rel: "noopener", text: "Markdown ↗" }),
      el("button", { type: "button", class: "secondary", onclick: () => { groups.hidden = !groups.hidden; }, text: "Select groups for comparison" })),
    groups);
}

async function add(batch, report, group, page) {
  try {
    const overview = await api(`/api/reports/${report.id}`);
    tray.selections.push({ report_id: report.id, sha256: overview.sha256, groups: [group.id], label: "",
      description: `${batch.id} / ${report.name} · ${group.group} · ${group.method} · seed ${names(group.training_seed)}` });
    tray.previewId = null;
    draw(page);
  } catch (error) {
    message(error.message, true);
  }
}

function comparisonTray(page) {
  if (!tray.selections.length) return el("p", { class: "muted", text: "No groups selected for a comparison." });
  const title = el("input", { value: tray.title, maxlength: 160, "aria-label": "Comparison title", oninput: (e) => { tray.title = e.target.value; tray.previewId = null; } });
  const items = tray.selections.map((item, i) => el("div", { class: "comparison-item" }, el("span", { text: item.description }),
    el("input", { value: item.label, placeholder: "Cohort label (optional)", "aria-label": `Cohort label for ${item.description}`,
      onchange: (e) => { item.label = e.target.value.trim(); tray.previewId = null; } }),
    el("button", { type: "button", class: "secondary", onclick: () => { tray.selections.splice(i, 1); tray.previewId = null; draw(page); }, text: "Remove" })));
  const preview = el("button", { type: "button", text: "Preview comparison", onclick: async () => {
    preview.disabled = true;
    try {
      const result = await api("/api/comparisons/preview", { title: tray.title, selections: tray.selections.map(({ description, ...s }) => s) });
      tray.previewId = result.id;
      location.hash = href("matrix", { report: result.id, ctx: null, cond: null }, {});
    } catch (error) { message(error.message, true); preview.disabled = false; }
  } });
  const save = el("button", { type: "button", disabled: !tray.previewId, text: "Save previewed comparison", onclick: async () => {
    save.disabled = true;
    try {
      const result = await api("/api/comparisons/save", { report_id: tray.previewId });
      tray.selections = []; tray.previewId = null; catalog = null;
      location.hash = href("matrix", { report: result.report_id, ctx: null, cond: null }, {});
    } catch (error) { message(error.message, true); save.disabled = false; }
  } });
  return el("section", { class: "tray" }, el("h2", { text: "Comparison selection" }),
    el("p", { class: "muted", text: "Matching cohort labels join split batches; training seeds and checkpoints stay separate. Preview recomputes from saved episode scores; saving creates a comparison batch." }),
    ...items, el("div", { class: "toolbar" }, el("label", {}, "Title", title), preview, save,
      el("button", { type: "button", class: "secondary", onclick: () => { tray.selections = []; tray.previewId = null; draw(page); }, text: "Clear" })));
}
