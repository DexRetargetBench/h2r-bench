// Derived views over /api/index: cells, default (latest) versions, pins and pooled aggregates.
// In a release, rows, columns and conditions come from its target grid, so empty cells stay visible.
import { api } from "./api.js";
import { SERIES, short, physicsRate } from "./format.js";

const SEP = "\u0001";
// Column order: the method's own simulator first, then the bench's evaluation of the same artifact.
const MODES = ["method-sim", "sim", "sim-dr", "sim2sim"];
// method-sim: each method's own-simulator rollout, imported and scored by the bench.
const SELF_REPORTED = "Self-reported: each method's rollout in its own simulator, imported and scored by the bench. "
  + "Not independently verified, and not comparable across methods.";

export class Model {
  constructor(index, onUpdate) {
    this.index = index;
    this.onUpdate = onUpdate;
    this.results = index.results;
    this.byId = new Map(this.results.map((r) => [r.id, r]));
    this.cells = new Map();
    for (const r of this.results) {
      const key = this.cellKey(r.condition, r.dataset, r.case_id, r.column);
      if (!this.cells.has(key)) this.cells.set(key, []);
      this.cells.get(key).push(r); // Server order: newest first.
    }
    this.release = index.release;
    const configured = index.view.methods.map((m) => m.key);
    const present = this.release ? this.release.methods : [...new Set(this.results.map((r) => r.column))];
    const order = this.release ? present
      : [...configured.filter((k) => present.includes(k)), ...present.filter((k) => !configured.includes(k)).sort()];
    // Color follows the configured method, never its current position.
    this.columns = order.map((key) => {
      const slot = configured.indexOf(key);
      const label = index.view.methods.find((m) => m.key === key)?.label || key;
      return { key, label, slot: slot >= 0 && slot < SERIES ? slot + 1 : null };
    });
    const conditions = new Map();
    for (const c of this.release?.conditions || []) conditions.set(c.id, c);
    for (const r of this.results) if (!this.release) conditions.set(r.condition, r.condition_fields);
    // Conditions sharing a mode are told apart by whatever differs among them.
    const differs = (c, key) => new Set([...conditions.values()].filter((x) => x.evaluation_mode === c.evaluation_mode)
      .map((x) => JSON.stringify(x[key]))).size > 1;
    this.conditions = [...conditions].map(([id, c]) => ({
      id, ...c, note: c.evaluation_mode === "method-sim" ? SELF_REPORTED : null,
      label: [c.evaluation_mode === "method-sim" ? "method-sim (self-reported)" : c.evaluation_mode,
        differs(c, "dr_config_sha256") ? `DR ${short(c.dr_config_sha256)}` : null,
        differs(c, "dt_s") ? physicsRate(c.dt_s) : null,
        differs(c, "initialization") ? `init ${JSON.stringify(c.initialization)}` : null,
        differs(c, "disturbance") ? `disturbance ${JSON.stringify(c.disturbance ?? "unrecorded")}` : null,
        differs(c, "termination") ? `termination ${JSON.stringify(c.termination ?? "unrecorded")}` : null].filter(Boolean).join(" · "),
    })).sort((a, b) => MODES.indexOf(a.evaluation_mode) - MODES.indexOf(b.evaluation_mode) || a.label.localeCompare(b.label));
    this.pins = Model.pins;
    this.aggregates = Model.aggregates;
    this.pending = new Map();
  }
  cellKey(condition, dataset, caseId, column) {
    return [condition, dataset, caseId, column].join(SEP);
  }
  column(key) {
    return this.columns.find((c) => c.key === key) || { key, label: key, slot: null };
  }
  condition(id) {
    return this.conditions.find((c) => c.id === id);
  }
  // Datasets and their sequences seen in the given conditions, ordered by label.
  datasets(conditionIds) {
    const datasets = new Map();
    const rows = this.release ? this.release.cases.map((c) => ({ dataset: c.dataset, case_id: c.case_id, label: c.label }))
      : this.results.filter((r) => conditionIds.includes(r.condition));
    for (const r of rows) {
      if (!datasets.has(r.dataset)) datasets.set(r.dataset, new Map());
      datasets.get(r.dataset).set(r.case_id, r.label);
    }
    return [...datasets].sort(([a], [b]) => a.localeCompare(b)).map(([name, cases]) => ({
      name, cases: [...cases].map(([id, label]) => ({ id, label })).sort((a, b) => a.label.localeCompare(b.label, undefined, { numeric: true })),
    }));
  }
  versions(condition, dataset, caseId, column) {
    return this.cells.get(this.cellKey(condition, dataset, caseId, column)) || [];
  }
  pinKey(r) {
    return [this.cellKey(r.condition, r.dataset, r.case_id, r.column), r.training_seed].join(SEP);
  }
  // One result per training seed: the pinned version, otherwise the newest report.
  shown(condition, dataset, caseId, column) {
    const seeds = new Map();
    for (const r of this.versions(condition, dataset, caseId, column)) {
      const key = String(r.training_seed);
      if (!seeds.has(key)) seeds.set(key, r);
      if (this.pins.get(this.pinKey(r)) === r.id) seeds.set(key, r);
    }
    return [...seeds.values()].sort((a, b) => String(a.training_seed).localeCompare(String(b.training_seed), undefined, { numeric: true }));
  }
  isLatest(r) {
    const v = this.versions(r.condition, r.dataset, r.case_id, r.column).find((x) => x.training_seed === r.training_seed);
    return v?.id === r.id;
  }
  pin(r) {
    if (this.isLatest(r)) this.pins.delete(this.pinKey(r));
    else this.pins.set(this.pinKey(r), r.id);
  }
  // Rows with more than one task identity among the shown results are flagged.
  rowIdentities(condition, dataset, caseId, columns) {
    const ids = new Set();
    for (const c of columns) for (const r of this.shown(condition, dataset, caseId, c)) for (const id of r.task_ids) ids.add(id);
    return ids;
  }
  // Pooled result for a set of shown results, computed by the server from episode records.
  aggregate(ids) {
    if (!ids.length) return null;
    const key = [...ids].sort().join(",");
    if (this.aggregates.has(key)) return this.aggregates.get(key);
    this.pending.set(key, ids);
    return undefined;
  }
  async flush() {
    if (!this.pending.size) return;
    const sets = Object.fromEntries(this.pending);
    this.pending = new Map();
    try {
      const result = await api("/api/aggregate", { sets, release: this.release?.name });
      for (const [key, value] of Object.entries(result)) this.aggregates.set(key, value);
    } catch (error) {
      for (const key of Object.keys(sets)) this.aggregates.set(key, { error: error.message });
    }
    this.onUpdate();
  }
}
Model.pins = new Map();
Model.aggregates = new Map();
