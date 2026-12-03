// Hash router, shared controls and index loading.
import { api } from "./api.js";
import { $, options, message } from "./dom.js";
import { short } from "./format.js";
import { Model } from "./model.js";
import { renderMatrix } from "./matrix.js";
import { renderSequence } from "./sequence.js";
import { renderMethod } from "./method.js";
import { renderResult } from "./result.js";
import { renderReports } from "./reports.js";

const PAGES = { matrix: renderMatrix, sequence: renderSequence, method: renderMethod, result: renderResult, reports: renderReports };
const PAGE_KEYS = { sequence: ["dataset", "case"], method: ["column"], result: ["result"] };
const app = { model: null, indexKey: null, render: null };

export function route() {
  const [path, query = ""] = location.hash.replace(/^#\/?/, "").split("?");
  return { page: PAGES[path] ? path : "matrix", params: Object.fromEntries(new URLSearchParams(query)) };
}
export function href(page, changes = {}, base = route().params) {
  // Shared selections always carry over; a page's own keys carry over only when staying on that page.
  const keep = ["report", "rel", "ctx", "cond", "metric", "std", "hide", "common", "group", ...(PAGE_KEYS[page] || [])];
  const params = Object.fromEntries(Object.entries(base).filter(([k]) => keep.includes(k)));
  for (const [k, v] of Object.entries(changes)) {
    if (v === null || v === undefined || v === "") delete params[k];
    else params[k] = v;
  }
  const query = new URLSearchParams(params).toString();
  return `#/${page}${query ? `?${query}` : ""}`;
}
export function go(page, changes = {}) {
  location.hash = href(page, changes);
}
export function rerender() {
  app.render?.();
}

async function loadIndex(params, force = false) {
  const key = JSON.stringify([params.report || "", params.rel || "", params.ctx || ""]);
  if (!force && app.model && app.indexKey === key) return app.model;
  const query = new URLSearchParams();
  if (params.report) query.set("report", params.report);
  if (params.rel) query.set("release", params.rel);
  if (params.ctx) query.set("context", params.ctx);
  const index = await api(`/api/index?${query}`);
  app.model = new Model(index, rerender);
  app.indexKey = JSON.stringify([params.report || "", releaseName(index), index.context || ""]);
  if (force) Model.aggregates.clear();
  return app.model;
}

// The release in view, or "all" for every report; empty inside a report scope.
function releaseName(index) {
  return index.scope ? "" : index.release?.name || "all";
}

function controls(model, params) {
  const index = model.index;
  $("controls").hidden = false;
  const scope = $("scope");
  scope.replaceChildren();
  if (index.scope) {
    const title = index.scope.comparison?.title || `${index.scope.batch_id || "preview"} / ${index.scope.report_id}`;
    const clear = document.createElement("a");
    clear.href = href("matrix", { report: null, ctx: null });
    clear.textContent = "Show all reports";
    scope.append(`Report scope: ${title} · `, clear);
  } else if (index.release) {
    const r = index.release;
    const filled = r.progress.reduce((n, p) => n + p.filled, 0), target = r.progress.reduce((n, p) => n + p.target, 0);
    scope.append(`Release ${r.title} · ${r.frozen ? "frozen" : "draft"} · ${filled}/${target} cells`);
    if (r.has_markdown) scope.append(" · ", Object.assign(document.createElement("a"),
      { href: `/releases/${r.name}/results.md`, target: "_blank", rel: "noopener", textContent: "Markdown ↗" }));
  } else scope.textContent = "All reports · newest version per cell";
  $("release").closest("label").hidden = Boolean(index.scope);
  $("context").closest("label").hidden = Boolean(index.release);
  options($("release"), [...index.releases.map((r) => [r.name, r.error ? `${r.name} · unavailable`
    : `${r.title} · ${r.frozen ? "frozen" : "draft"} · ${r.n_filled}/${r.n_target}`]), ["all", "All reports (exploration)"]],
    releaseName(index) || "all");
  options($("context"), index.contexts.map((c) => [c.id,
    `${c.robot_name || "robot unrecorded"} · ${c.evaluation_simulator}/${c.backend_implementation} · protocol ${short(c.protocol_id)} · ${c.datasets.join(", ")}`]), index.context);
  options($("condition"), [...model.conditions.map((c) => [c.id, c.label]),
    ...(model.conditions.length > 1 ? [["split", "Side by side (all conditions)"]] : [])], params.cond);
  options($("metric"), Object.entries(index.metric_groups).map(([group, metrics]) => ({ group, options: Object.entries(metrics) })),
    params.metric || "success_rate_pct");
  $("show-std").checked = params.std === "1";
}

// Defaults are written back to the URL so every view is a shareable link.
function normalize(model, params) {
  const fixes = {};
  if (model.index.context && params.ctx !== model.index.context) fixes.ctx = model.index.context;
  if (!model.index.scope && params.rel !== releaseName(model.index)) fixes.rel = releaseName(model.index);
  // The default single condition is the bench's own evaluation, not a self-reported column.
  if (params.cond !== "split" && !model.condition(params.cond) && model.conditions.length)
    fixes.cond = (model.conditions.find((c) => !c.note) || model.conditions[0]).id;
  if (!Object.values(model.index.metric_groups).some((group) => params.metric in group)) fixes.metric = "success_rate_pct";
  if (!Object.keys(fixes).length) return false;
  history.replaceState(null, "", href(route().page, fixes, params));
  return true;
}

async function show(force = false) {
  const { page, params } = route();
  for (const link of $("nav").children) link.classList.toggle("active", link.dataset.page === (page === "reports" ? "reports" : "matrix"));
  try {
    if (page === "reports") {
      $("controls").hidden = true;
      app.render = () => renderReports(params, $("page"));
      message();
      return renderReports(params, $("page"), force);
    }
    if (!app.model || force) message("Loading results…");
    const model = await loadIndex(params, force);
    if (normalize(model, params)) return show();
    message(model.results.length || model.index.release ? "" : "No scored results found. Score a batch with summarize-evaluations, then refresh.");
    controls(model, route().params);
    app.render = () => {
      PAGES[page](route().params, model, $("page"));
      model.flush();
    };
    app.render();
  } catch (error) {
    message(error.message, true);
  }
}

// A new context or release has different results, so detail pages fall back to the matrix.
$("release").onchange = () => go("matrix", { rel: $("release").value, ctx: null, cond: null });
$("context").onchange = () => go("matrix", { ctx: $("context").value, cond: null });
$("condition").onchange = () => go(route().page, { cond: $("condition").value });
$("metric").onchange = () => go(route().page, { metric: $("metric").value });
$("show-std").onchange = () => go(route().page, { std: $("show-std").checked ? "1" : null });
$("refresh").onclick = () => show(true);
window.addEventListener("hashchange", () => show());
show();

