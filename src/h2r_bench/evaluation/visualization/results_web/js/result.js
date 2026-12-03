// One cell: provenance, all versions (checkpoints / re-scores), episodes and videos.
import { breakable, el } from "./dom.js";
import { metricText, metricTitle, names, date, physicsRate, progressText, short, value } from "./format.js";
import { href, go, rerender } from "./main.js";
import { methodLabel, metricLabel } from "./cells.js";
import { groupTabs, applicable } from "./tables.js";
import { lineChart } from "./chart.js";
import { episodesOf, outcome as reason, mediaUrl, videoText } from "./video.js";

export function renderResult(params, model, page) {
  const r = model.byId.get(params.result);
  if (!r) return page.replaceChildren(el("p", { class: "empty", text: "This result is not in the selected context; refresh or return to the matrix." }));
  const column = model.column(r.column);
  const cond = model.condition(r.condition);
  const versions = model.versions(r.condition, r.dataset, r.case_id, r.column);
  const std = params.std === "1";
  const { nav, metrics } = groupTabs(model, params);
  const shownMetrics = applicable(metrics, [r]);
  const headline = metricLabel(model, params.metric);

  const own = r.method_rollout; // Set for a method's own-simulator rollout (method-sim).
  const facts = [
    ["Report", el("span", {}, `${r.batch_id || "preview"} / ${r.report_name} · ${date(r.created_at)} `,
      r.batch_id ? el("a", { href: `/reports/${r.report_id}/results.md`, target: "_blank", rel: "noopener", text: "Markdown ↗" }) : "")],
    ["Training seed", names(r.training_seed)],
    ["Checkpoint", `${progressText(r.checkpoint)}${r.checkpoint.path ? ` · ${r.checkpoint.path}` : ""}`],
    own ? ["Robot", r.context_fields.robot_name]
      : ["Robot / backend", `${r.context_fields.robot_name} · ${r.context_fields.evaluation_simulator}/${r.context_fields.backend_implementation}`],
    ["Condition", `${cond?.label} · ${own ? "no DR" : `DR config ${short(r.condition_fields.dr_config_sha256, 12)}`} · ${physicsRate(r.condition_fields.dt_s)}`
      + ` · initialization ${JSON.stringify(r.condition_fields.initialization ?? "unrecorded")}`
      + ` · seed disturbance ${JSON.stringify(r.condition_fields.disturbance ?? "unrecorded")}`
      + ` · termination ${JSON.stringify(r.condition_fields.termination ?? "unrecorded")}`],
    ["Task identity", (r.task_ids.map((id) => short(id, 12)).join(", ") || "unrecorded")
      + (r.task_equivalence ? ` · evaluated on ${short(r.task_equivalence.task_id, 12)}, which differs only in legacy build provenance`
        + ` (${r.task_equivalence.task})` : "")],
    ["Trajectories", `${r.n_success} successful / ${r.n_complete_valid} complete / ${r.n_expected} expected`],
  ];
  if (own) facts.splice(4, 0,
    ["Method rollout", `${cond?.note || ""} Simulator: ${own.simulator.name} ${own.simulator.version}, ${physicsRate(own.simulator.physics_dt_s)}, `
      + `${own.simulator.device}${own.simulator.deterministic ? ", deterministic" : ""}${own.interpolated ? "; states interpolated to the scoring grid" : ""}.`],
    ["Method verdict", `${own.verdict.n_success} of ${own.verdict.n_reported} trajectories pass the method's own rule: ${own.criteria}`]);
  if (r.release) facts.splice(1, 0, ["Release selection", `${r.release.action === "replace" ? "Replaced" : "Added"} ${date(r.release.added_at)}`
    + `${r.release.variant ? ` · variant ${r.release.variant}` : ""}${r.release.reason ? ` · reason: ${r.release.reason}` : ""}`]);
  if (r.release?.efficiency) facts.splice(4, 0, ["Efficiency checkpoint", `${progressText(r.release.efficiency.checkpoint)}`
    + ` · ${r.release.efficiency.n_success} successful / ${r.release.efficiency.n_expected} expected`
    + ` · ${r.release.efficiency.checkpoint.path || "path unrecorded"} · scored in ${r.release.efficiency.report}`
    + " · counted by the Efficiency column only; every other metric is of the checkpoint above"]);
  const parts = [
    el("p", { class: "crumbs" }, el("a", { href: href("matrix"), text: "Matrix" }), " › ",
      el("a", { href: href("sequence", { dataset: r.dataset, case: r.case_id }), text: r.label }), " › ",
      el("a", { href: href("method", { column: r.column }) }, column.label)),
    el("h1", {}, breakable(r.label), " · ", methodLabel(column)),
    el("dl", { class: "facts" }, ...facts.flatMap(([k, v]) => [el("dt", { text: k }), el("dd", {}, v)])),
    nav,
    el("div", { class: "table-wrap" }, el("table", { class: "results" },
      el("thead", {}, el("tr", {}, ...shownMetrics.map(([, l]) => el("th", { class: "num", text: l })))),
      el("tbody", {}, el("tr", {}, ...shownMetrics.map(([k, l]) => el("td", { class: "num", title: metricTitle(l, r.metrics[k]), text: metricText(r.metrics[k], std) })))))),
  ];

  // Versions of this cell: every report and checkpoint evaluated for this method and sequence.
  parts.push(el("h2", { text: `Versions (${versions.length})` }));
  const vt = el("table", { class: "results" }, el("thead", {}, el("tr", {}, ...["Scored", "Batch", "Training seed", "Checkpoint", headline, "In matrix"].map((h) => el("th", { text: h })))));
  const vb = el("tbody");
  for (const v of versions) {
    const used = model.shown(v.condition, v.dataset, v.case_id, v.column).some((x) => x.id === v.id);
    vb.append(el("tr", { class: v.id === r.id ? "current" : null },
      el("td", {}, el("a", { href: href("result", { result: v.id }), text: date(v.created_at) })), el("td", { text: v.batch_id || "preview" }),
      el("td", { text: names(v.training_seed) }), el("td", { text: progressText(v.checkpoint) }),
      el("td", { class: "num", title: metricTitle(headline, v.metrics[params.metric]), text: metricText(v.metrics[params.metric], std) }),
      el("td", {}, used ? el("span", { text: model.isLatest(v) ? "Shown (latest)" : "Shown (pinned)" })
        : el("button", { type: "button", class: "secondary", onclick: () => { model.pin(v); rerender(); }, text: "Show this version" }))));
  }
  vt.append(vb);
  parts.push(el("div", { class: "table-wrap" }, vt));
  const progressed = versions.filter((v) => v.checkpoint.progress && value(v.metrics[params.metric]) !== null);
  const units = [...new Set(progressed.map((v) => v.checkpoint.progress.unit))];
  if (progressed.length > 1 && units.length === 1) {
    const seeds = [...new Set(progressed.map((v) => String(v.training_seed)))].sort();
    parts.push(lineChart(seeds.map((seed, i) => ({ label: `Training seed ${seed}`, cls: `series-${(i % 7) + 1}`,
      points: progressed.filter((v) => String(v.training_seed) === seed).map((v) => ({ x: v.checkpoint.progress.value, y: value(v.metrics[params.metric]),
        current: v.id === r.id, title: `seed ${seed} · ${progressText(v.checkpoint)} · ${metricText(v.metrics[params.metric])} · ${date(v.created_at)}`,
        onClick: () => go("result", { result: v.id }) })) })), { xLabel: units[0].replace("_", " "), yLabel: headline, unit: r.metrics[params.metric]?.unit }));
  }

  const episodes = el("section", { "aria-label": "Episodes" }, el("h2", { text: "Evaluation seeds" }), el("p", { class: "muted", text: "Loading episodes…" }));
  parts.push(episodes);
  page.replaceChildren(...parts);
  loadEpisodes(r, episodes, shownMetrics.filter(([key]) => key !== "training_iterations"), std);
}

async function loadEpisodes(r, section, shownMetrics, std) {
  let loaded;
  try {
    loaded = await episodesOf(r);
  } catch (error) {
    section.replaceChildren(el("h2", { text: "Evaluation seeds" }), el("p", { class: "error", text: error.message }));
    return;
  }
  const { episodes, total } = loaded;
  const detail = el("div", { class: "episode-detail" });
  const strip = el("div", { class: "seed-strip", role: "list" }, ...episodes.map((e) => el("button", {
    type: "button", role: "listitem", class: `seed ${e.success ? "good" : "critical"}`, title: e.success ? "Successful" : reason(e),
    onclick: () => showEpisode(r, e, detail, shownMetrics, std) }, el("span", { "aria-hidden": "true", text: e.success ? "✓" : "✗" }), ` seed ${e.seed}`,
    e.video?.available ? el("i", { class: "has-video", title: "Recorded video", text: " ▶" }) : null)));
  const table = el("table", { class: "results" }, el("thead", {}, el("tr", {}, el("th", { text: "Seed" }), el("th", { text: "Outcome" }),
    ...shownMetrics.map(([, l]) => el("th", { class: "num", text: l })))));
  const body = el("tbody");
  for (const e of episodes) body.append(el("tr", {},
    el("td", {}, el("button", { type: "button", class: "link", onclick: () => showEpisode(r, e, detail, shownMetrics, std), text: `seed ${e.seed}` })),
    el("td", { text: e.success ? "Successful" : reason(e) }),
    ...shownMetrics.map(([k, l]) => { const m = episodeMetric(e, k); return el("td", { class: "num", title: metricTitle(l, m), text: metricText(m) }); })));
  table.append(body);
  const recorded = episodes.filter((e) => e.video?.available).map((e) => e.seed);
  section.replaceChildren(el("h2", { text: `Evaluation seeds (${episodes.filter((e) => e.success).length}/${total} successful)` }),
    el("p", { class: "muted", text: recorded.length ? `▶ Recorded video for evaluation seed ${recorded.join(", ")}.` : "No recorded videos for this result." }),
    strip, detail, el("div", { class: "table-wrap" }, table));
  const first = episodes.find((e) => e.video?.available);
  if (first) showEpisode(r, first, detail, shownMetrics, std, false);
}
function episodeMetric(e, key) {
  if (key === "synthesis_time_ratio") return { value: null, status: "per_sequence" }; // a build cost, not per seed
  if (key === "add_auc_10_all_pct") return e.metrics.add_auc_10_pct;
  if (key === "add_auc_10_success_pct") return e.success ? e.metrics.add_auc_10_pct : { value: null, status: "no_successful_trajectories" };
  return e.metrics[key];
}
function showEpisode(r, e, detail, shownMetrics, std, scroll = true) {
  let play = el("p", { class: "muted", text: e.video?.error ? `No recorded video: ${e.video.error}` : "No recorded video for this seed." });
  if (e.video?.available) {
    const video = el("video", { controls: true, playsinline: true, preload: "metadata", src: mediaUrl(r.report_id, e.id) });
    video.onerror = () => { video.replaceWith(el("p", { class: "muted", text: "Video could not be loaded: the file changed since scoring, or this browser cannot decode H.264 MP4." })); };
    play = el("div", {}, video, el("p", { class: "muted video-caption", text: videoText(e.video) }));
  }
  detail.replaceChildren(
    el("h3", { text: `Seed ${e.seed} · ${e.success ? "Successful" : reason(e)}` }),
    e.failure_detail ? el("p", { text: e.failure_detail }) : "",
    el("p", { class: "muted", text: shownMetrics.map(([k, l]) => `${l}: ${metricText(episodeMetric(e, k), std)}`).join(" · ") }),
    play,
    el("details", {}, el("summary", { text: "Metric validity, hand-specific acceleration and jerk and source record" }), el("pre", { text: JSON.stringify(e, null, 2) })));
  if (scroll) detail.scrollIntoView({ behavior: "smooth", block: "nearest" });
}
