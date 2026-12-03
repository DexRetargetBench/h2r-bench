// Number formatting, method identity colors and the sequential cell ramp.
export const SERIES = 7; // Categorical slots in style.css (--series-1..7); further methods stay neutral.
export const RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281"];

export const value = (m) => m?.mean ?? m?.value ?? null;
export const names = (v) => (v === null || v === undefined ? "Unrecorded" : String(v));
export const short = (hash, n = 8) => (hash ? String(hash).slice(0, n) : "unrecorded");
export const physicsRate = (dt) => (dt ? `${Number((1 / dt).toPrecision(6))} Hz physics` : "physics step unrecorded");

export function number(v, unit) {
  if (v === null || v === undefined) return "—";
  if (unit === "%") return Number.isInteger(v) ? `${v}%` : `${v.toFixed(1)}%`;
  if (unit === "iterations") return v.toLocaleString("en-US", { maximumFractionDigits: 2 });
  const a = Math.abs(v);
  return a !== 0 && (a < 0.01 || a >= 1e5) ? v.toExponential(2) : String(Number(v.toPrecision(3)));
}
export function metricText(m, std = false) {
  const v = value(m);
  if (v === null) return m?.not_applicable ? "n/a" : m?.status === "no_successful_trajectories" ? "no success"
    : m?.status === "no_complete_rollouts" ? "no complete rollout"
    : m?.status === "no_contact" ? "no contact" : m?.status === "unrecorded" ? "unrecorded" : "—";
  let text = number(v, m.unit);
  if (m.unit === "s/s") text += "×"; // processing seconds per second of human input
  if (std && m.std !== null && m.std !== undefined) text += ` ± ${number(m.std, m.unit === "%" ? "" : m.unit)}`;
  return m.status === "estimated" ? `≈${text} (rough estimate)` : text;
}
const hours = (s) => (s === null || s === undefined ? "—" : `${number(s / 3600)} h`);
export function metricTitle(label, m) {
  if (!m) return `${label}: not recorded`;
  if (m.unit === "iterations") return [label, `Selected checkpoint iterations: ${metricText(m)}`,
    `Recorded sequences: ${m.n_recorded} / ${m.n_sequences} (equal weight per sequence)`].join("\n");
  if (m.population === "all_input") return [
    `${label}: ${metricText(m)}`,
    `Status: ${m.status || "valid"}`,
    ...(m.status === "estimated" ? ["Timing was reconstructed from run timestamps through the selected checkpoint."] : []),
    `Build time (prepare + train, failures excluded): ${hours(m.processing_s)}`,
    `Human input: ${m.human_s === null || m.human_s === undefined ? "—" : `${number(m.human_s)} s`}`,
    `Sequences with a build record: ${m.n_recorded ?? "—"} / ${m.n_sequences ?? "—"}`,
    ...(m.n_counted === undefined ? [] : [`Sequences counted: ${m.n_counted} / ${m.n_sequences}`]),
    ...(m.n_excluded_incomplete_build ? [`Not counted, build never succeeded: ${m.n_excluded_incomplete_build}`] : []),
    ...(m.n_excluded_not_executed
      ? [`Not counted, every trajectory rejected at initialization: ${m.n_excluded_not_executed}`] : []),
  ].join("\n");
  const c = m.counts || {};
  return [
    `${label}: ${metricText(m, true)}${m.unit && m.unit !== "%" ? ` ${m.unit}` : ""}`,
    `Status: ${m.status || "valid"}${m.not_applicable ? " (not applicable)" : ""}`,
    `Population: ${m.population === "sr_success" ? "SR-successful trajectories"
      : m.population === "complete_rollout" ? "complete rollouts (any SR)" : "all expected trajectories"}`,
    `Valid / eligible / expected trajectories: ${c.n_valid ?? "—"} / ${c.n_eligible ?? "—"} / ${c.n_expected ?? "—"}`,
    ...(c.n_no_contact ? [`Measured without any finger contact (excluded): ${c.n_no_contact}`] : []),
    `Evaluation seeds valid: ${m.n_seeds_valid ?? "—"} / ${m.n_seeds_expected ?? "—"}`,
  ].join("\n");
}
export function date(iso) {
  if (!iso) return "date unrecorded";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}
export function progressText(checkpoint) {
  const p = checkpoint?.progress;
  if (p) return `${p.value.toLocaleString()} ${p.unit === "environment_steps" ? "env steps" : "iters"}`;
  return checkpoint?.label && checkpoint.label !== "Unrecorded" ? checkpoint.label : "checkpoint unrecorded";
}

// Goodness in [0, 1]: percentages use their absolute scale; other metrics use the visible range.
export function scale(values, unit, direction) {
  const finite = values.filter((v) => v !== null && Number.isFinite(v));
  const absolute = unit === "%";
  const lo = absolute ? 0 : Math.min(...finite), hi = absolute ? 100 : Math.max(...finite);
  const t = (v) => {
    // Context metrics such as contact coverage are neither better nor worse; they stay unshaded.
    if (direction === "none" || v === null || !Number.isFinite(v) || !finite.length) return null;
    const x = hi === lo ? 1 : Math.min(1, Math.max(0, (v - lo) / (hi - lo)));
    return direction === "lower" ? 1 - x : x;
  };
  return { lo, hi, absolute, t, n: finite.length };
}
export function shade(t) {
  if (t === null) return null;
  const index = Math.round(t * (RAMP.length - 1));
  return { background: RAMP[index], color: index >= 7 ? "#ffffff" : "#0b0b0b" };
}
