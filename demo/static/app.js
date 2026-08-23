"use strict";

const STAGES = [
  { key: "features",  label: "Features" },
  { key: "split",       label: "Split" },
  { key: "classifier",  label: "Classifier" },
  { key: "gap",          label: "Gap Report" },
  { key: "llm",           label: "LLM Advisor" },
  { key: "pin",           label: "Fact-Pinning" },
];
const BASE_DELAY_MS = 2000; // long enough for stage 3/4's SVG reveal animations to resolve at 1x

const el = (id) => document.getElementById(id);
const flowTrack = el("flow-track");
const adPills = el("ad-pills");
const frameTitle = el("frame-title");
const frameSub = el("frame-sub");
const frameBody = el("frame-body");
const btnPrev = el("btn-prev");
const btnPlay = el("btn-play");
const btnNext = el("btn-next");
const btnReset = el("btn-reset");
const stepCounter = el("step-counter");
const speedGroup = el("speed-group");

const state = {
  ads: [],
  adId: null,
  adDetail: null,
  frames: new Array(STAGES.length).fill(null), // {title, sub, bodyHTML, onShow?}
  completed: -1,   // highest stage index that has finished this run
  current: -1,     // stage index currently shown in the frame panel
  running: false,
  speed: 1,
  es: null,        // active EventSource, if any
  ollamaModel: null, // last model name seen from the background status poll
};

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const delay = () => sleep(BASE_DELAY_MS / state.speed);

async function fetchJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + " -> HTTP " + r.status);
  return r.json();
}

/* ------------------------------------------------------------ Ollama status */
async function pollOllamaStatus() {
  const pill = el("ollama-status");
  const text = el("ollama-status-text");
  try {
    const s = await fetchJSON("/api/ollama/status");
    state.ollamaModel = s.model;
    pill.className = "status-pill " + (s.online ? "status-online" : "status-offline");
    text.textContent = s.online ? "ollama online - " + s.model : "ollama offline";
  } catch {
    pill.className = "status-pill status-offline";
    text.textContent = "ollama unreachable";
  }
}

/* -------------------------------------------------------------------- flow */
function renderFlow() {
  flowTrack.innerHTML = "";
  STAGES.forEach((s, i) => {
    const node = document.createElement("div");
    node.className = "flow-node";
    if (i <= state.completed) node.classList.add("done");
    if (state.running && i === state.completed + 1) node.classList.add("active");
    if (i === state.current) node.classList.add("current");
    node.innerHTML = '<div class="connector"></div><div class="circle"></div><div class="label">' + s.label + "</div>";
    node.addEventListener("click", () => {
      if (i <= state.completed) showFrame(i);
    });
    flowTrack.appendChild(node);
  });
}

/* ------------------------------------------------------------------- frame */
function showFrame(i) {
  state.current = i;
  const f = state.frames[i];
  if (!f) return;
  frameTitle.textContent = f.title;
  frameSub.textContent = f.sub || "";
  frameBody.innerHTML = f.bodyHTML;
  stepCounter.textContent = (i + 1) + " / " + STAGES.length;
  btnPrev.disabled = i <= 0;
  btnNext.disabled = i >= state.completed;
  renderFlow();
  if (f.onShow) f.onShow(frameBody);
}

function kv(pairs) {
  const rows = pairs.map(([k, v, cls]) =>
    '<div class="k">' + escapeHtml(k) + '</div><div class="v' + (cls ? " " + cls : "") + '">' + v + "</div>"
  ).join("");
  return '<div class="kv-grid">' + rows + "</div>";
}

// steps: [{shape, desc, op}, ...]. op is the transition BELOW that step; the
// last step has no op. Renders a tensor-shape-by-shape execution trace, like
// stepping through the pipeline's actual array shapes in a debugger.
function shapeTrace(steps) {
  const html = steps.map((s, i) => {
    const row = '<div class="ts-row"><span class="ts-shape">' + escapeHtml(s.shape) + '</span>' +
      '<span class="ts-desc">' + escapeHtml(s.desc) + "</span></div>";
    const conn = s.op
      ? '<div class="ts-connector"><span class="ts-bar">|</span>' + escapeHtml(s.op) + "</div>" +
        '<div class="ts-connector"><span class="ts-arrow">&#9660;</span></div>'
      : "";
    return '<div class="ts-step" style="--d:' + (i * 90) + 'ms">' + row + conn + "</div>";
  }).join("");
  return '<div class="shape-trace">' + html + "</div>";
}

/* -------------------------------------------------------- stage frame data */

// STAGE 1 -- feature extraction: a window sliding across the clip, and the
// per-channel/per-band grid it concatenates into a 160-dim vector.
function frameFeatures(d) {
  const f = d.stages.feature_extraction;
  const nCells = f.n_channels * f.n_bands;
  const cells = Array.from({ length: nCells }, (_, i) =>
    '<div class="feat-cell" style="--d:' + (i * 6) + 'ms"></div>'
  ).join("");
  const vizHTML =
    '<div class="viz">' +
      '<div class="timeline">' +
        '<div class="timeline-track"></div>' +
        '<div class="timeline-window" id="viz-window" style="width:0%;left:0%"></div>' +
      "</div>" +
      '<div class="timeline-ticks"><span>0s</span><span id="viz-window-count">0 / ' + f.n_windows_per_trial + ' windows</span><span>60s</span></div>' +
      '<div class="feat-grid play" id="viz-feat-grid">' + cells + "</div>" +
      '<div class="viz-caption">' + f.n_channels + ' channels x ' + f.n_bands + ' bands, concatenated channel-major into a <b>' + f.feature_dim + '-dim</b> vector per window</div>' +
    "</div>";
  const rfftBins = f.window_size_samples / 2 + 1;
  const traceHTML = shapeTrace([
    { shape: "(" + f.n_channels + ", 8064)", desc: "1 trial: " + f.n_channels + " EEG channels, 8064 samples",
      op: "windowing (" + f.window_size_samples + "-sample window, " + f.step_size_samples + "-sample step)" },
    { shape: "(" + f.n_channels + ", " + f.n_windows_per_trial + ", " + f.window_size_samples + ")",
      desc: f.n_channels + " channels x " + f.n_windows_per_trial + " windows x " + f.window_size_samples + " samples/window",
      op: "FFT per window" },
    { shape: "(" + f.n_channels + ", " + f.n_windows_per_trial + ", " + rfftBins + ")",
      desc: "magnitude spectrum (" + rfftBins + " = " + f.window_size_samples + "/2+1 rfft bins)",
      op: "sum by frequency band" },
    { shape: "(" + f.n_channels + ", " + f.n_windows_per_trial + ", " + f.n_bands + ")",
      desc: f.n_channels + " channels x " + f.n_windows_per_trial + " windows x " + f.n_bands + " bands",
      op: "transpose + reshape (channel-major)" },
    { shape: "(" + f.n_windows_per_trial + ", " + f.feature_dim + ")",
      desc: f.n_windows_per_trial + " windows, each a " + f.feature_dim + "-feature vector" },
  ]);
  return {
    title: "STAGE 1 - FEATURE EXTRACTION",
    sub: f.feature_dim + "-dim vector per window",
    bodyHTML: vizHTML + traceHTML + kv([
      ["window", f.window_size_samples + " samples (" + f.window_s + " s)"],
      ["step", f.step_size_samples + " samples (" + f.step_s + " s)"],
      ["windows / trial", '<span class="var-box">' + f.n_windows_per_trial + "</span>"],
      ["channels", f.n_channels],
      ["bands", f.n_bands],
      ["feature dim", '<span class="var-box">' + f.n_channels + " x " + f.n_bands + " = " + f.feature_dim + "</span>", "amber"],
    ]),
    onShow: (root) => {
      const winWidthPct = (f.window_s / 60) * 100;
      const winEl = root.querySelector("#viz-window");
      const countEl = root.querySelector("#viz-window-count");
      if (!winEl) return;
      winEl.style.width = winWidthPct + "%";
      const duration = 1700 / state.speed;
      const start = performance.now();
      (function tick(now) {
        const t = Math.min(1, (now - start) / duration);
        const ease = 1 - Math.pow(1 - t, 3);
        winEl.style.left = ease * (100 - winWidthPct) + "%";
        countEl.textContent = Math.round(ease * f.n_windows_per_trial) + " / " + f.n_windows_per_trial + " windows";
        if (t < 1) requestAnimationFrame(tick);
      })(start);
    },
  };
}

// STAGE 2 -- split: the full subject x video matrix, with the held-out
// columns and this ad's column picked out.
function frameSplit(d) {
  const s = d.stages.split;
  const heldOut = new Set(s.held_out_trials);
  let cells = "";
  for (let r = 0; r < s.n_subjects; r++) {
    for (let c = 0; c < s.n_trials; c++) {
      const cls = c === d.trial_id ? "split-cell selected" : heldOut.has(c) ? "split-cell heldout" : "split-cell";
      cells += '<div class="' + cls + '" style="--d:' + (r * 3 + c * 0.5).toFixed(0) + 'ms"></div>';
    }
  }
  const vizHTML =
    '<div class="viz">' +
      '<div class="split-matrix">' + cells + "</div>" +
      '<div class="viz-caption">' + s.n_subjects + ' subjects (rows) x ' + s.n_trials + ' videos (columns)' +
        '<span class="legend-dot" style="background:#c99a52"></span>held-out' +
        '<span class="legend-dot" style="background:var(--amber)"></span>this ad (column ' + d.trial_id + ")</div>" +
    "</div>";
  const nHeldOut = s.held_out_trials.length;
  const nTrainTrials = s.n_trials - nHeldOut;
  const wpt = d.stages.feature_extraction.n_windows_per_trial;
  const trainWindows = s.n_subjects * nTrainTrials * wpt;
  const testWindows = s.n_subjects * nHeldOut * wpt;
  const traceHTML = shapeTrace([
    { shape: "(" + s.n_subjects + ", " + s.n_trials + ")", desc: "subject x video grid, " + wpt + " windows per cell",
      op: "hold out " + nHeldOut + " whole videos (group-disjoint)" },
    { shape: "(" + s.n_subjects + ", " + nTrainTrials + ") / (" + s.n_subjects + ", " + nHeldOut + ")",
      desc: nTrainTrials + " train videos / " + nHeldOut + " held-out test videos, per subject",
      op: "expand each cell to its " + wpt + " windows" },
    { shape: "(" + trainWindows + ", 160) / (" + testWindows + ", 160)",
      desc: "leak-free train / test window matrices" },
  ]);
  return {
    title: "STAGE 2 - SPLIT",
    sub: s.mode,
    bodyHTML: vizHTML + traceHTML + kv([
      ["mode", '<span class="var-box">' + escapeHtml(s.mode) + "</span>", "amber"],
      ["held-out ads", s.held_out_trials.join(", ")],
      ["regime", escapeHtml(s.description)],
    ]),
  };
}

// STAGE 3 -- classifier: one representative viewer's per-window P(reported
// class) trace, sweeping in left-to-right, collapsing to its mean.
function frameClassifier(d) {
  const c = d.stages.classifier;
  const acc = (v) => (v == null ? "-" : (v * 100).toFixed(1) + "%");
  const tr = c.sample_trace;
  const W = 900, H = 140, PAD = 4;
  const n = tr.p_true_V.length;
  const xAt = (i) => PAD + (i / (n - 1)) * (W - 2 * PAD);
  const yAt = (p) => PAD + (1 - p) * (H - 2 * PAD);
  const pathFor = (arr) => arr.map((p, i) => (i === 0 ? "M" : "L") + xAt(i).toFixed(1) + "," + yAt(p).toFixed(1)).join(" ");
  const meanV = tr.p_true_V.reduce((a, b) => a + b, 0) / n;
  const meanA = tr.p_true_A.reduce((a, b) => a + b, 0) / n;
  const vizHTML =
    '<div class="viz">' +
      '<div class="trace-wrap">' +
        '<svg viewBox="0 0 ' + W + " " + H + '" width="100%" height="' + H + '" preserveAspectRatio="none">' +
          '<line x1="' + PAD + '" y1="' + yAt(0.5).toFixed(1) + '" x2="' + (W - PAD) + '" y2="' + yAt(0.5).toFixed(1) + '" style="stroke:var(--border)" stroke-width="1" stroke-dasharray="3,3" />' +
          '<g class="trace-draw">' +
            '<path d="' + pathFor(tr.p_true_V) + '" fill="none" style="stroke:var(--amber)" stroke-width="1.5" />' +
            '<path d="' + pathFor(tr.p_true_A) + '" fill="none" style="stroke:var(--blue)" stroke-width="1.5" />' +
          "</g>" +
          '<line class="trace-mean-label" x1="' + PAD + '" y1="' + yAt(meanV).toFixed(1) + '" x2="' + (W - PAD) + '" y2="' + yAt(meanV).toFixed(1) + '" style="stroke:var(--amber)" stroke-width="1" />' +
          '<line class="trace-mean-label" x1="' + PAD + '" y1="' + yAt(meanA).toFixed(1) + '" x2="' + (W - PAD) + '" y2="' + yAt(meanA).toFixed(1) + '" style="stroke:var(--blue)" stroke-width="1" />' +
        "</svg>" +
      "</div>" +
      '<div class="viz-caption">subject ' + tr.subject_id + ", " + n + " windows, dashed line = chance (0.5)" +
        '<span class="legend-dot" style="background:var(--amber)"></span>Valence P(reported) -&gt; mean ' + meanV.toFixed(3) +
        '<span class="legend-dot" style="background:var(--blue)"></span>Arousal P(reported) -&gt; mean ' + meanA.toFixed(3) + "</div>" +
    "</div>";
  const s = d.stages.split;
  const wpt = d.stages.feature_extraction.n_windows_per_trial;
  const testWindows = s.n_subjects * s.held_out_trials.length * wpt;
  const adWindows = s.n_subjects * wpt;
  const traceHTML = shapeTrace([
    { shape: "(" + testWindows + ", 160)", desc: "all held-out test windows, this split",
      op: c.valence_model + " (V) / " + c.arousal_model + " (A) forward pass" },
    { shape: "(" + testWindows + ", 2)", desc: "softmax [P(Low), P(High)] per window",
      op: "gather P(reported class) per window" },
    { shape: "(" + testWindows + ",)", desc: "p_true, one scalar per window",
      op: "select this ad's windows (" + s.n_subjects + " viewers x " + wpt + ")" },
    { shape: "(" + s.n_subjects + ", " + wpt + ")", desc: "ad " + d.trial_id + ": one row per viewer, one column per window (" + adWindows.toLocaleString() + " values)" },
  ]);
  return {
    title: "STAGE 3 - CLASSIFIER",
    sub: c.valence_model + " (V) - " + c.arousal_model + " (A)",
    bodyHTML: vizHTML + traceHTML + kv([
      ["valence model", '<span class="var-box">' + escapeHtml(c.valence_model) + "</span>"],
      ["valence acc / baseline", acc(c.valence_per_window_acc) + " / " + acc(c.valence_baseline)],
      ["arousal model", '<span class="var-box">' + escapeHtml(c.arousal_model) + "</span>"],
      ["arousal acc / baseline", acc(c.arousal_per_window_acc) + " / " + acc(c.arousal_baseline)],
    ]),
  };
}

// STAGE 4 -- gap report: every viewer's gap plotted as a dot, collapsing to
// the ad-level mean (thick line) with its spread (shaded band).
function frameGap(d) {
  const g = d.stages.gap_report;
  const W = 900, H = 46, PAD = 10;
  const xAt = (v) => PAD + Math.max(0, Math.min(1, v)) * (W - 2 * PAD);
  const dotsRow = (axis, color) => {
    const key = "gap_" + axis;
    const viewers = [...g.viewers].sort((a, b) => a[key] - b[key]);
    const mean = g[key], std = g[key + "_std"];
    const bandX0 = xAt(mean - std), bandX1 = xAt(mean + std);
    const dots = viewers.map((v, i) =>
      '<circle class="gap-dot" style="--d:' + (i * 22) + "ms;fill:" + color + '" cx="' + xAt(v[key]).toFixed(1) + '" cy="' + (H / 2) + '" r="3.4"></circle>'
    ).join("");
    return (
      '<div class="dot-row">' +
        '<div class="dot-row-label">gap_' + axis + " - " + g["confirmation_" + axis] + "</div>" +
        '<svg viewBox="0 0 ' + W + " " + H + '" width="100%" height="' + H + '">' +
          '<line x1="' + PAD + '" y1="' + (H / 2) + '" x2="' + (W - PAD) + '" y2="' + (H / 2) + '" style="stroke:var(--border)" stroke-width="1" />' +
          '<line x1="' + xAt(0.5).toFixed(1) + '" y1="4" x2="' + xAt(0.5).toFixed(1) + '" y2="' + (H - 4) + '" style="stroke:var(--border)" stroke-width="1" stroke-dasharray="2,2" />' +
          '<rect class="gap-mean-line" x="' + bandX0.toFixed(1) + '" y="' + (H / 2 - 7) + '" width="' + (bandX1 - bandX0).toFixed(1) + '" height="14" style="fill:' + color + '" opacity="0.12"></rect>' +
          dots +
          '<line class="gap-mean-line" x1="' + xAt(mean).toFixed(1) + '" y1="2" x2="' + xAt(mean).toFixed(1) + '" y2="' + (H - 2) + '" style="stroke:' + color + '" stroke-width="2" />' +
        "</svg>" +
      "</div>"
    );
  };
  const vizHTML =
    '<div class="viz">' +
      dotsRow("V", "var(--amber)") +
      dotsRow("A", "var(--blue)") +
      '<div class="viz-caption">each dot = one viewer\'s gap (mean over their windows) - thick line = ad-level mean - band = +/-1 std</div>' +
    "</div>";
  const wpt = d.stages.feature_extraction.n_windows_per_trial;
  const traceHTML = shapeTrace([
    { shape: "(" + g.n_viewers + ", " + wpt + ")", desc: "p_true per viewer per window, ad " + d.trial_id,
      op: "gap = 1 - p, mean over windows (axis=1)" },
    { shape: "(" + g.n_viewers + ",)", desc: "one gap value per viewer",
      op: "mean + std over viewers (axis=0)" },
    { shape: "scalar", desc: "gap_t (+/- std_t) -- direction + confirmation strength computed from it" },
  ]);
  return {
    title: "STAGE 4 - GAP REPORT",
    sub: "ad " + d.trial_id + " - " + g.n_viewers + " viewers",
    bodyHTML: vizHTML + traceHTML + kv([
      ["gap_V", '<span class="var-box">' + g.gap_V.toFixed(3) + " +/- " + g.gap_V_std.toFixed(3) + "</span> -> " + g.confirmation_V, "amber"],
      ["gap_A", '<span class="var-box">' + g.gap_A.toFixed(3) + " +/- " + g.gap_A_std.toFixed(3) + "</span> -> " + g.confirmation_A, "amber"],
      ["direction_V", g.direction_V],
      ["direction_A", g.direction_A],
    ]),
  };
}

function frameLLMInitial(llmInfo) {
  const traceHTML = shapeTrace([
    { shape: "gap report + VA reference + ad metadata + objective", desc: "structured inputs, " + llmInfo.user_chars.toLocaleString() + " chars",
      op: "concatenate into one user prompt" },
    { shape: "system (" + llmInfo.system_chars.toLocaleString() + ") + user (" + llmInfo.user_chars.toLocaleString() + " chars)",
      desc: "two chat messages", op: "stream to " + llmInfo.model + " locally, T=0.2" },
    { shape: "raw text (streamed)", desc: "token-by-token JSON generation", op: "tolerant JSON parse" },
    { shape: "Diagnosis object", desc: "overall, valence, arousal, consistency, observations[], recommendations[], caveat" },
  ]);
  return {
    title: "STAGE 5 - LLM ADVISOR (LIVE)",
    sub: llmInfo.model,
    bodyHTML: traceHTML + '<div class="llm-stream" id="llm-stream"><span class="cursor">&nbsp;</span></div>',
  };
}

function frameFinal(finalData) {
  const diag = finalData.diagnosis;
  const corr = finalData.corrections;
  const byAxisField = {};
  corr.forEach((c) => { byAxisField[c.axis + ":" + c.field] = c; });

  const pinRow = (axisLabel, field, computedVal) => {
    const c = byAxisField[axisLabel + ":" + field];
    if (!c) {
      return '<div class="pin-row pin-ok"><span class="pin-axis">' + axisLabel + " " + field + "</span>" +
             '<span class="pin-check">&#10003; LLM matched: <b>' + escapeHtml(computedVal) + "</b></span></div>";
    }
    return '<div class="pin-row pin-corrected"><span class="pin-axis">' + axisLabel + " " + field + "</span>" +
           '<span class="said">' + escapeHtml(c.llm_said) + '</span><span class="arrow">-&gt;</span>' +
           '<span class="fixed">' + escapeHtml(c.computed) + "</span></div>";
  };

  const recs = (diag.recommendations || []).map((r) =>
    "<li><b>[" + escapeHtml(r.target_axis) + " " + escapeHtml(r.direction) + " - " + escapeHtml(r.lever) + "]</b> " +
    escapeHtml(r.action) + (r.rationale ? " -- <i>" + escapeHtml(r.rationale) + "</i>" : "") + "</li>"
  ).join("");
  const obs = (diag.key_observations || []).map((o) => "<li>" + escapeHtml(o) + "</li>").join("");

  const traceHTML = shapeTrace([
    { shape: "4 factual fields", desc: "direction x2 axes, confirmation x2 axes -- the LLM's claim",
      op: "compare vs report.direction_word() / confirmation_word() [deterministic]" },
    { shape: corr.length + " mismatch" + (corr.length === 1 ? "" : "es"), desc: "logged as parse_warnings",
      op: "overwrite mismatched fields" },
    { shape: "Diagnosis (pinned)", desc: "factual fields now guaranteed correct, model-independent" },
  ]);

  const bodyHTML =
    traceHTML +
    '<div class="pin-rows">' +
      pinRow("Valence", "direction", diag.valence.reported_direction) +
      pinRow("Valence", "confirmation", diag.valence.neural_confirmation) +
      pinRow("Arousal", "direction", diag.arousal.reported_direction) +
      pinRow("Arousal", "confirmation", diag.arousal.neural_confirmation) +
    "</div>" +
    '<div class="diagnosis-text">' +
      '<div class="section-label">overall</div>' +
      "<div>" + escapeHtml(diag.overall_assessment) + "</div>" +
      (obs ? '<div class="section-label">key observations</div><ul>' + obs + "</ul>" : "") +
      (recs ? '<div class="section-label">recommendations</div><ul>' + recs + "</ul>" : "") +
    "</div>";

  return {
    title: "STAGE 6 - FACT-PINNING",
    sub: corr.length ? corr.length + " field" + (corr.length > 1 ? "s" : "") + " corrected" : "no corrections needed",
    bodyHTML,
  };
}

/* --------------------------------------------------------------- ad picker */
function renderAdPills() {
  adPills.innerHTML = "";
  state.ads.forEach((ad) => {
    const btn = document.createElement("button");
    btn.className = "ad-pill" + (ad.trial_id === state.adId ? " active" : "");
    const name = ad.artist || ad.title || "untitled";
    btn.innerHTML = '<span class="ad-num">' + String(ad.trial_id).padStart(2, "0") + "</span>" + escapeHtml(name);
    btn.addEventListener("click", () => selectAd(ad.trial_id));
    adPills.appendChild(btn);
  });
}

async function selectAd(trialId) {
  resetRun();
  state.adId = trialId;
  renderAdPills();
  state.adDetail = await fetchJSON("/api/ads/" + trialId);

  state.frames[0] = frameFeatures(state.adDetail);
  state.frames[1] = frameSplit(state.adDetail);
  state.frames[2] = frameClassifier(state.adDetail);
  state.frames[3] = frameGap(state.adDetail);
  state.frames[4] = null;
  state.frames[5] = null;

  const meta = state.adDetail.metadata;
  frameTitle.textContent = "AD " + String(trialId).padStart(2, "0") + " SELECTED";
  frameSub.textContent = [meta.artist, meta.title].filter(Boolean).join(" - ") || "";
  frameBody.innerHTML = '<p class="hint">Press <b>Play</b> to run the pipeline for this ad.</p>';
  stepCounter.textContent = "- / " + STAGES.length;
  btnPlay.disabled = false;
  renderFlow();
}

/* ------------------------------------------------------------------- stats */
function updateStats(gapReport, finalData) {
  el("stat-gap-v").textContent = gapReport.gap_V.toFixed(3);
  el("stat-gap-v-sub").textContent = gapReport.confirmation_V;
  el("stat-gap-a").textContent = gapReport.gap_A.toFixed(3);
  el("stat-gap-a-sub").textContent = gapReport.confirmation_A;
  const n = finalData.corrections.length;
  el("stat-corrections").textContent = String(n);
  el("stat-corrections-sub").textContent = n ? "this ad" : "LLM was right";
}

function resetStats() {
  ["stat-gap-v", "stat-gap-a", "stat-corrections"].forEach((id) => (el(id).textContent = "-"));
  el("stat-gap-v-sub").innerHTML = "&nbsp;";
  el("stat-gap-a-sub").innerHTML = "&nbsp;";
  el("stat-corrections-sub").textContent = "this ad";
}

/* --------------------------------------------------------------- transport */
function resetRun() {
  if (state.es) { state.es.close(); state.es = null; }
  state.completed = -1;
  state.current = -1;
  state.running = false;
  state.frames[4] = null;
  state.frames[5] = null;
  btnPlay.disabled = state.adId == null;
  btnPlay.innerHTML = "&#9654;&nbsp;PLAY";
  resetStats();
  renderFlow();
  stepCounter.textContent = "- / " + STAGES.length;
}

async function runPipeline() {
  if (state.running || state.adId == null) return;
  state.running = true;
  state.completed = -1;
  btnPlay.disabled = true;
  btnPlay.innerHTML = "RUNNING...";

  for (let i = 0; i < 4; i++) {
    renderFlow();
    showFrame(i);
    await delay();
    state.completed = i;
  }
  renderFlow();

  const llmModel = state.ollamaModel || state.adDetail.stages.llm.model;
  state.frames[4] = frameLLMInitial({ ...state.adDetail.stages.llm, model: llmModel });
  showFrame(4);
  renderFlow();

  await new Promise((resolve) => {
    const url = "/api/ads/" + state.adId + "/diagnose";
    const es = new EventSource(url);
    state.es = es;
    let buf = "";

    es.addEventListener("delta", (e) => {
      const { text } = JSON.parse(e.data);
      buf += text;
      const stream = el("llm-stream");
      if (stream) {
        stream.innerHTML = escapeHtml(buf).replace(/\n/g, "<br>") + '<span class="cursor">&nbsp;</span>';
        stream.scrollTop = stream.scrollHeight;
      }
    });

    es.addEventListener("final", (e) => {
      const finalData = JSON.parse(e.data);
      state.completed = 4;
      state.frames[5] = frameFinal(finalData);
      state.completed = 5;
      showFrame(5);
      updateStats(state.adDetail.stages.gap_report, finalData);
      es.close();
      state.es = null;
      resolve();
    });

    es.addEventListener("error", (e) => {
      let msg = "connection to the demo server was lost.";
      try { msg = JSON.parse(e.data).message; } catch {}
      const stream = el("llm-stream");
      if (stream) {
        stream.innerHTML = '<span style="color:var(--red)">x ' + escapeHtml(msg) + "</span>";
      }
      es.close();
      state.es = null;
      resolve();
    });
  });

  state.running = false;
  btnPlay.disabled = false;
  btnPlay.innerHTML = "&#8635;&nbsp;RUN AGAIN";
  renderFlow();
}

/* --------------------------------------------------------------- controls */
btnPlay.addEventListener("click", runPipeline);
btnReset.addEventListener("click", () => {
  if (state.adId != null) selectAd(state.adId);
});
btnPrev.addEventListener("click", () => {
  if (state.current > 0) showFrame(state.current - 1);
});
btnNext.addEventListener("click", () => {
  if (state.current < state.completed) showFrame(state.current + 1);
});
speedGroup.addEventListener("click", (e) => {
  const btn = e.target.closest(".speed-btn");
  if (!btn) return;
  state.speed = parseFloat(btn.dataset.speed);
  [...speedGroup.querySelectorAll(".speed-btn")].forEach((b) => b.classList.toggle("active", b === btn));
});

/* ------------------------------------------------------------------- init */
(async function init() {
  renderFlow();
  pollOllamaStatus();
  setInterval(pollOllamaStatus, 8000);
  try {
    state.ads = await fetchJSON("/api/ads");
    renderAdPills();
    if (state.ads.length) await selectAd(state.ads[0].trial_id);
  } catch (e) {
    frameBody.innerHTML = '<p class="hint" style="color:var(--red)">Could not load /api/ads (' + escapeHtml(e.message) + "). Is the server running?</p>";
  }
})();
