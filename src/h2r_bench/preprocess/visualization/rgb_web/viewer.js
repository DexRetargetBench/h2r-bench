/* Original RGB stays on the source clock; playback speed only affects viewing. */
"use strict";
const $ = (id) => document.getElementById(id);

async function startViewer() {
    const response = await fetch("/config.json");
    if (!response.ok) throw new Error("Could not load RGB sequence configuration.");
    const cfg = await response.json();
    const video = $("video"), view = $("view"), speed = $("speed");
    const first = cfg.start, last = cfg.stop - 1, hz = cfg.source_hz;
    let frame = cfg.initial_frame, clipEnd = null, edit = "sourceFrame", loading = false, generation = 0;
    const imageName = (f) => String(f + cfg.image_offset).padStart(5, "0") + ".jpg";
    const imageUrl = (camera, f) => `/rgb/${camera}/${imageName(f)}`;
    const refFrame = (f) => (f - cfg.reference_start_frame) / hz * cfg.reference_hz;
    const rounded = (x) => Math.abs(x - Math.round(x)) < 1e-7 ? String(Math.round(x)) : x.toFixed(3);
    const fail = (message) => { $("error").textContent = message; };
    $("title").textContent = `ARCTIC original RGB · ${cfg.subject}/${cfg.sequence}`;
    document.title = $("title").textContent;
    const crop = cfg.encoding.crop_xywh ? ` · cropped video (${cfg.encoding.crop_xywh.join(", ")})` : "";
    $("description").textContent = `${cfg.views.length} cameras · ${hz} fps · source frames ${first}–${last}. Video longest side ≤ ${cfg.encoding.max_size} px${crop}. Original JPGs retain full resolution.`;
    $("timeline").min = $("sourceFrame").min = first;
    $("timeline").max = $("sourceFrame").max = last;
    for (const id of ["sourceTime", "clipStart", "clipEnd"]) {
        $(id).min = first / hz; $(id).max = last / hz;
    }
    $("referenceLabel").hidden = cfg.reference_hz === null;
    $("clipStart").value = Math.max(first / hz, frame / hz - 1).toFixed(4);
    $("clipEnd").value = Math.min(last / hz, frame / hz + 1).toFixed(4);
    for (const camera of cfg.views) {
        const option = new Option(`View ${camera}${camera === 0 ? " · egocentric" : ""}`, camera);
        view.add(option);
    }
    view.value = String(cfg.initial_view);

    function updateGrid() {
        if (!$("allViews").open || (!video.paused && !video.ended)) return;
        $("gridStatus").textContent = `Source frame ${frame} · ${(frame / hz).toFixed(4)} s · RGB ${imageName(frame)}`;
        $("grid").replaceChildren(...cfg.views.map((camera) => {
            const card = document.createElement("div"), link = document.createElement("a"), img = new Image();
            card.textContent = `View ${camera}${camera === 0 ? " · egocentric" : ""}`;
            link.href = img.src = imageUrl(camera, frame); link.target = "_blank"; link.rel = "noopener";
            img.alt = `Camera ${camera}, source frame ${frame}`;
            link.append(img); card.append(link); return card;
        }));
    }

    function display(f) {
        frame = Math.max(first, Math.min(last, f));
        const reference = cfg.reference_hz === null ? "" : ` · Reference ${rounded(refFrame(frame))}`;
        $("status").textContent = `Source frame ${frame} · ${(frame / hz).toFixed(4)} s${reference} · RGB ${imageName(frame)}`;
        $("timeline").value = frame;
        if (document.activeElement !== $("sourceFrame")) $("sourceFrame").value = frame;
        if (document.activeElement !== $("sourceTime")) $("sourceTime").value = (frame / hz).toFixed(6);
        if (cfg.reference_hz !== null && document.activeElement !== $("referenceFrame")) $("referenceFrame").value = rounded(refFrame(frame));
        $("original").href = imageUrl(view.value, frame);
    }

    function seek(f) {
        f = Math.round(f);
        if (!Number.isFinite(f) || f < first || f > last) { fail(`Choose a source frame from ${first} to ${last}.`); return false; }
        video.pause(); clipEnd = null; fail(""); display(f);
        if (video.readyState > 0) video.currentTime = (f - first) / hz + 0.0001;
        updateGrid(); return true;
    }

    function changeView() {
        const saved = frame, current = ++generation;
        video.pause(); clipEnd = null; loading = true;
        video.src = `/videos/view_${view.value}.mp4`;
        video.poster = imageUrl(view.value, saved);
        $("download").href = video.src;
        video.onloadedmetadata = () => {
            if (current !== generation) return;
            loading = false; video.playbackRate = Number(speed.value); seek(saved);
        };
        video.load(); display(saved); updateGrid();
    }

    view.onchange = changeView;
    speed.onchange = () => { video.playbackRate = Number(speed.value); };
    $("prev").onclick = () => seek(Math.max(first, frame - 1));
    $("next").onclick = () => seek(Math.min(last, frame + 1));
    $("initial").onclick = () => seek(cfg.initial_frame);
    $("timeline").oninput = () => seek(Number($("timeline").value));
    for (const id of ["sourceFrame", "sourceTime", "referenceFrame"]) {
        $(id).oninput = () => { edit = id; };
        $(id).onkeydown = (event) => { if (event.key === "Enter") $("seek").click(); };
    }
    $("seek").onclick = () => {
        const value = $(edit).valueAsNumber;
        const f = edit === "sourceTime" ? value * hz : edit === "referenceFrame" ? cfg.reference_start_frame + value / cfg.reference_hz * hz : value;
        seek(f);
    };
    for (const time of cfg.bookmarks) {
        const button = document.createElement("button"); button.textContent = `${time.toFixed(4)} s`;
        button.onclick = () => seek(time * hz); $("bookmarks").append(button);
    }
    $("clip").onclick = () => {
        const begin = $("clipStart").valueAsNumber, end = $("clipEnd").valueAsNumber;
        if (!Number.isFinite(begin) || !Number.isFinite(end) || begin < first / hz || end > last / hz + 1e-4 || begin >= end) {
            fail("Choose a clip within the source time window, with start before end."); return;
        }
        if (!seek(begin * hz)) return;
        speed.value = "0.25"; video.playbackRate = 0.25; clipEnd = end;
        video.play().catch((error) => fail(error.message));
    };
    function checkClip() {
        if (clipEnd !== null && first / hz + video.currentTime >= clipEnd) {
            const end = clipEnd;
            clipEnd = null;
            seek(end * hz);
        }
    }
    if ("requestVideoFrameCallback" in video) {
        const tick = (now, meta) => {
            if (!loading && !video.seeking) { display(first + Math.round(meta.mediaTime * hz)); checkClip(); }
            video.requestVideoFrameCallback(tick);
        };
        video.requestVideoFrameCallback(tick);
    }
    video.ontimeupdate = () => {
        if (!loading && !("requestVideoFrameCallback" in video)) display(first + Math.floor(video.currentTime * hz + 1e-5));
        checkClip();
    };
    video.onpause = video.onseeked = updateGrid;
    $("allViews").ontoggle = () => { if ($("allViews").open) video.pause(); updateGrid(); };
    video.onerror = () => fail(video.canPlayType('video/mp4; codecs="avc1.42E01E"')
        ? "Video could not be loaded. Check the viewer log or try another camera."
        : "This browser cannot play H.264 MP4. Use a browser with H.264 support; original JPGs remain available.");
    display(frame); changeView();
}
startViewer().catch((error) => { $("error").textContent = error.message; });
