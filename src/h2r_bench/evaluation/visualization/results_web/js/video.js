// Recorded evaluation videos: per-result episode records, the matrix player dialog and synchronized players.
// Videos are attachments of the scored rollouts; the dashboard only plays MP4s that already exist.
import { api } from "./api.js";
import { breakable, el } from "./dom.js";
import { names } from "./format.js";
import { href } from "./main.js";
import { methodLabel } from "./cells.js";

const episodeCache = new Map();

// Episode records of one result (its report group and sequence), fetched once per page load.
export function episodesOf(r) {
  if (!episodeCache.has(r.id)) {
    const query = new URLSearchParams({ group: r.group_id, case: r.case_id, limit: 200 });
    const request = api(`/api/reports/${r.report_id}/episodes?${query}`);
    request.catch(() => episodeCache.delete(r.id));
    episodeCache.set(r.id, request);
  }
  return episodeCache.get(r.id);
}
export function outcome(e) {
  if (e.success) return "Successful";
  // A missing or unreadable run names what is wrong with its recording.
  if (e.failure_reason === "invalid_recording" && e.recording_errors?.length)
    return `invalid recording: ${e.recording_errors.join("; ")}`;
  return e.failure_reason || (e.first_violation ? `Tracking violation: ${e.first_violation.kind}` : "SR failed");
}
export const mediaUrl = (reportId, episodeId) => `/media/${reportId}/${episodeId}.mp4`;
export function videoText(video) {
  if (!video) return "";
  const layers = video.references?.length ? video.references.map((n) => n.replace("_", " ")).join(" + ") : "none";
  return `${video.appearance || "unrecorded"} appearance · reference layers: ${layers}`;
}
export function videoElement(src, attrs = {}) {
  const video = el("video", { controls: true, playsinline: true, preload: "metadata", src, ...attrs });
  video.onerror = () => video.replaceWith(el("p", { class: "muted video-missing", text: "Video could not be loaded: the file changed since scoring, or this browser cannot decode H.264 MP4." }));
  return video;
}
function outcomeBadge(e) {
  return el("span", { class: `outcome ${e.success ? "good" : "critical"}`, text: `${e.success ? "✓" : "✗"} ${outcome(e)}` });
}

// Matrix button for a cell; `playlist()` returns every video item of this column and condition in row order.
export function videoButton(model, r, playlist) {
  const seeds = r.videos.map((v) => v.seed).join(", ");
  return el("button", { type: "button", class: "play", title: `Play the recorded evaluation video (evaluation seed ${seeds})`,
    "aria-label": `Play video of ${r.label}`, onclick: (event) => {
      event.preventDefault();
      const items = playlist();
      openPlayer(model, items, Math.max(0, items.findIndex((x) => x.id === r.id)));
    } }, "▶");
}

let current = null;
// One modal player; ←/→ move along the column, Esc closes.
export function openPlayer(model, items, index, seed = null) {
  if (!items.length) return;
  current?.querySelector("video")?.pause();
  current?.remove(); // Removing an open modal dialog also leaves the top layer.
  const r = items[index];
  const chosen = r.videos.find((v) => v.seed === seed) || r.videos[0];
  const cond = model.condition(r.condition);
  const status = el("span", { class: "muted", text: "Loading outcome…" });
  const caption = el("p", { class: "muted video-caption" });
  const move = (step) => openPlayer(model, items, (index + step + items.length) % items.length);
  const close = el("button", { type: "button", class: "secondary", "aria-label": "Close", onclick: () => dialog.close(), text: "✕" });
  const head = el("div", { class: "player-head" },
    el("div", {},
      el("h2", {}, methodLabel(model.column(r.column)), " · ", breakable(r.label)),
      el("p", { class: "muted" }, `${r.dataset} · ${cond?.label || "condition"} · training seed ${names(r.training_seed)} · evaluation seed ${chosen.seed} · `, status)),
    el("div", { class: "player-actions" },
      el("a", { class: "button secondary", href: href("sequence", { dataset: r.dataset, case: r.case_id }), text: "Compare methods ›" }),
      el("a", { class: "button secondary", href: href("result", { result: r.id }), text: "Episodes ›" }),
      close));
  const seedTabs = r.videos.length > 1 ? el("div", { class: "seed-strip" }, ...r.videos.map((v) => el("button", {
    type: "button", class: `seed${v.seed === chosen.seed ? " active" : ""}`, onclick: () => openPlayer(model, items, index, v.seed), text: `seed ${v.seed}` }))) : null;
  const nav = el("div", { class: "player-nav" },
    el("button", { type: "button", class: "secondary", disabled: items.length < 2, onclick: () => move(-1), text: "← Previous" }),
    el("span", { class: "muted", text: `${index + 1} / ${items.length} videos in this column` }),
    el("button", { type: "button", class: "secondary", disabled: items.length < 2, onclick: () => move(1), text: "Next →" }));
  const dialog = el("dialog", { class: "player", "aria-label": `Video of ${r.label}` },
    head, seedTabs, videoElement(mediaUrl(r.report_id, chosen.episode), { autoplay: true }), caption, nav);
  dialog.addEventListener("keydown", (event) => {
    if (event.target.tagName === "VIDEO" && ["ArrowLeft", "ArrowRight"].includes(event.key)) return; // Native seeking.
    if (event.key === "ArrowLeft") { event.preventDefault(); move(-1); }
    if (event.key === "ArrowRight") { event.preventDefault(); move(1); }
  });
  dialog.addEventListener("close", () => {
    dialog.querySelector("video")?.pause();
    dialog.remove();
    if (current === dialog) current = null;
  });
  dialog.addEventListener("click", (event) => { if (event.target === dialog) dialog.close(); }); // Backdrop.
  window.addEventListener("hashchange", () => dialog.close(), { once: true }); // Links leave the player.
  current = dialog;
  document.body.append(dialog);
  dialog.showModal();
  close.focus();
  episodesOf(r).then(({ episodes }) => {
    const e = episodes.find((x) => x.id === chosen.episode);
    status.replaceWith(e ? outcomeBadge(e) : el("span", { class: "muted", text: "outcome unavailable" }));
    if (e) caption.textContent = [e.failure_detail, videoText(e.video)].filter(Boolean).join(" · ");
  }, (error) => status.replaceWith(el("span", { class: "error", text: error.message })));
}

// Sequence page: one player per method at the same evaluation seed, with shared play controls.
export function videoComparison(model, rows) {
  const results = rows.filter((x) => x.result).map((x) => x.result);
  const seeds = [...new Set(results.flatMap((r) => r.videos.map((v) => v.seed)))].sort((a, b) => a - b);
  if (!seeds.length) return null;
  const section = el("section", { class: "video-compare", "aria-label": "Recorded videos" });
  const grid = el("div", { class: "video-grid" });
  const players = () => [...grid.querySelectorAll("video")];
  let seed = seeds.find((s) => results.every((r) => r.videos.some((v) => v.seed === s))) ?? seeds[0];
  const select = el("select", { "aria-label": "Evaluation seed", onchange: () => { seed = Number(select.value); fill(); } },
    ...seeds.map((s) => el("option", { value: s, text: `evaluation seed ${s}` })));
  select.value = seed;
  const all = (action) => () => players().forEach((v) => {
    if (action === "restart") v.currentTime = 0;
    if (action === "pause") v.pause(); else v.play().catch(() => {});
  });
  const missing = rows.filter((row) => !row.result).map((row) => model.column(row.columnKey).label);
  function fill() {
    grid.replaceChildren(...rows.filter((row) => row.result).map((row) => {
      const r = row.result;
      const head = el("div", { class: "video-head" }, methodLabel(model.column(row.columnKey)),
        r ? el("small", { class: "muted", text: ` training seed ${names(r.training_seed)}` }) : null);
      const v = r?.videos.find((x) => x.seed === seed);
      if (!v) return el("figure", { class: "video-cell" }, head,
        el("p", { class: "muted video-missing", text: `No recorded video for evaluation seed ${seed}` }));
      const status = el("span", { class: "muted", text: "…" });
      episodesOf(r).then(({ episodes }) => {
        const e = episodes.find((x) => x.id === v.episode);
        status.replaceWith(e ? outcomeBadge(e) : "");
      }, () => status.remove());
      return el("figure", { class: "video-cell" }, head, videoElement(mediaUrl(r.report_id, v.episode)), el("figcaption", {}, status));
    }));
  }
  fill();
  section.append(el("div", { class: "toolbar" }, el("h3", { text: "Recorded videos" }), select,
    el("button", { type: "button", class: "secondary", onclick: all("restart"), text: "Play all from start" }),
    el("button", { type: "button", class: "secondary", onclick: all("play"), text: "Play all" }),
    el("button", { type: "button", class: "secondary", onclick: all("pause"), text: "Pause all" })), grid,
    missing.length ? el("p", { class: "muted", text: `Not evaluated: ${missing.join(", ")}` }) : null);
  return section;
}
