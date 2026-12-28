// ==========================================
// DOM ELEMENT SELECTIONS
// ==========================================
const fileInput = document.getElementById("fileInput");
const dropZone = document.getElementById("dropZone");
const resultSection = document.getElementById("resultSection");
const previewImage = document.getElementById("previewImage");
const resultContainer = document.getElementById("resultContainer");
const kpiStrip = document.getElementById("kpiStrip");
const caseHashBadge = document.getElementById("caseHashBadge");
const evidenceMetaStrip = document.getElementById("evidenceMetaStrip");
const menuToggle = document.getElementById("menuToggle");
const navLinks = document.getElementById("navLinks");

const previewToggleBar = document.getElementById("previewToggleBar");
const showOriginalBtn = document.getElementById("showOriginalBtn");
const showHeatmapBtn = document.getElementById("showHeatmapBtn");
const heatmapCaption = document.getElementById("heatmapCaption");
const scanOverlay = document.getElementById("scanOverlay");

const CUSTOM_API_BASE = (window.AVISHAKAR_API_BASE || "").trim().replace(/\/+$/, "");
const API_BASE =
  CUSTOM_API_BASE ||
  (window.location.protocol === "http:" || window.location.protocol === "https:"
    ? window.location.origin
    : "http://127.0.0.1:5001");

let currentOriginalUrl = "";
let currentHeatmapUrl = "";

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

// ==========================================
// ORIGINAL / HEATMAP VIEWPORT TOGGLE
// ==========================================
function setPreviewView(view) {
  if (!previewImage) return;
  const isHeat = view === "heatmap" && currentHeatmapUrl;
  previewImage.src = isHeat ? currentHeatmapUrl : currentOriginalUrl;
  if (showOriginalBtn && showHeatmapBtn) {
    showOriginalBtn.classList.toggle("active", !isHeat);
    showHeatmapBtn.classList.toggle("active", Boolean(isHeat));
  }
  if (heatmapCaption) heatmapCaption.classList.toggle("hidden", !isHeat);
}

if (showOriginalBtn) showOriginalBtn.addEventListener("click", () => setPreviewView("original"));
if (showHeatmapBtn) showHeatmapBtn.addEventListener("click", () => setPreviewView("heatmap"));

// ==========================================
// FILE INPUT & DRAG-AND-DROP
// ==========================================
if (fileInput) {
  fileInput.addEventListener("change", (event) => {
    if (event.target.files && event.target.files.length > 0) {
      handleFile(event.target.files[0]);
      event.target.value = "";
    }
  });
}

if (dropZone) {
  ["dragenter", "dragover"].forEach((ev) => {
    dropZone.addEventListener(ev, (event) => {
      event.preventDefault();
      event.stopPropagation();
      dropZone.classList.add("dragging");
    });
  });

  ["dragleave", "drop"].forEach((ev) => {
    dropZone.addEventListener(ev, (event) => {
      event.preventDefault();
      event.stopPropagation();
      dropZone.classList.remove("dragging");
    });
  });

  dropZone.addEventListener("drop", (event) => {
    if (event.dataTransfer && event.dataTransfer.files.length > 0) {
      handleFile(event.dataTransfer.files[0]);
    }
  });
}

// ==========================================
// RENDERING HELPERS
// ==========================================
function renderKpiStrip(items) {
  if (!kpiStrip) return;
  kpiStrip.innerHTML = items
    .map(
      (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${escapeHtml(k.label)}</div>
        <div class="kpi-value" style="color: ${k.color || "var(--text-title)"};">${escapeHtml(k.value)}</div>
        <div class="kpi-sub">${escapeHtml(k.sub)}</div>
      </div>
    `
    )
    .join("");
}

function renderBreakdownRow(label, percent, fillClass, color) {
  const safePct = Math.max(0, Math.min(100, Number(percent) || 0));
  return `
    <div class="metric-row">
      <div class="metric-row-head">
        <span>${escapeHtml(label)}</span>
        <b class="mono" style="color: ${color};">${safePct.toFixed(1)}%</b>
      </div>
      <div class="progression-track">
        <div class="progression-fill ${fillClass}" data-target="${safePct}" style="width: 0%;"></div>
      </div>
    </div>
  `;
}

function renderModelAgreement(modelScores, disagreementPct) {
  if (!modelScores || typeof modelScores !== "object") return "";
  const entries = Object.entries(modelScores);
  if (!entries.length) return "";
  const rows = entries
    .map(([name, aiPct]) => {
      const val = Number(aiPct) || 0;
      const color = val >= 65 ? "#dc2626" : val <= 35 ? "#059669" : "#d97706";
      const fill = val >= 65 ? "fill-ai" : val <= 35 ? "fill-real" : "fill-warn";
      return renderBreakdownRow(`${name} (AI/Fake Score)`, val, fill, color);
    })
    .join("");
  return `
    <div class="forensic-subbox" style="margin-top: 12px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <b>Per-Model Ensemble Breakdown</b>
        <span class="mono" style="font-size:11px;color:#475569;">Spread: ${Number(disagreementPct || 0).toFixed(1)}%</span>
      </div>
      ${rows}
    </div>
  `;
}

function renderActiveBars(bars) {
  if (!Array.isArray(bars) || !bars.length) return "";
  return bars
    .map((b) => renderBreakdownRow(b.label, b.percent, b.fill || "fill-info", b.color || "#334155"))
    .join("");
}

function renderMetadataSection(meta, engineName, data) {
  if (!meta) return "";
  const chips = [];
  if (data && data.visible_ai_watermark && data.visible_ai_watermark.detected) {
    const wm = data.visible_ai_watermark;
    chips.push(`Visible AI Logo: ${wm.provider || "Detected"} (${((Number(wm.confidence) || 0) * 100).toFixed(0)}%)`);
  }
  if (data && data.source_provider && data.source_provider !== "unknown") {
    const provLabel = data.source_provider_label || data.source_provider;
    chips.push(`Likely Generator: ${provLabel}${data.source_subfamily ? ` (${data.source_subfamily})` : ""}`);
  }
  if (data && data.raiw_local_edit_detected) {
    chips.push("24×24 Patch Edit: Localized Anomaly");
  }
  if (data && data.display_category) chips.push(`Category: ${data.display_category}`);
  if (meta.width && meta.height) chips.push(`${meta.width}×${meta.height}px`);
  if (meta.format) chips.push(meta.format);
  if (meta.file_size_kb) chips.push(`${meta.file_size_kb} KB`);
  if (meta.camera) chips.push(`Camera: ${meta.camera}`);
  if (meta.camera_exif_strength && meta.camera_exif_strength !== "none") {
    chips.push(`EXIF Strength: ${meta.camera_exif_strength} (${meta.exif_field_count || 0} tags${meta.has_gps ? " + GPS" : ""})`);
  }
  if (meta.software) chips.push(`Software: ${meta.software}`);
  if (meta.has_c2pa) chips.push(meta.c2pa_ai_provenance ? "C2PA: AI Marker Found" : "C2PA Container Present");
  if (!meta.has_exif) chips.push("EXIF: Stripped / Absent");
  if (data && data.fft_spectral) {
    chips.push(`FFT High-Freq: ${(data.fft_spectral.high_freq_share * 100).toFixed(1)}%`);
    chips.push(`FFT Spike: ${(data.fft_spectral.spectral_spike_score * 100).toFixed(0)}%`);
  }
  if (data && typeof data.ghost_percent === "number") chips.push(`JPEG Ghost: ${data.ghost_percent.toFixed(1)}%`);
  if (data && typeof data.copy_move_matches === "number") chips.push(`Clone Matches: ${data.copy_move_matches}`);
  if (data && data.face_detector_type) chips.push(`Face Detector: ${data.face_detector_type}`);

  if (caseHashBadge) {
    caseHashBadge.textContent = meta.sha256 ? `SHA-256: ${meta.sha256}` : "SHA-256: LOCAL";
  }
  if (evidenceMetaStrip) {
    evidenceMetaStrip.innerHTML = chips.slice(0, 4).map((c) => `<span>${escapeHtml(c)}</span>`).join(" · ");
  }

  const flagsHtml = (meta.flags || []).map((f) => `<li>${escapeHtml(f)}</li>`).join("");

  return `
    <details class="telemetry-details">
      <summary>Technical Metadata, FFT &amp; Provenance (${escapeHtml(engineName || "Forensic Stack")})</summary>
      <div class="meta-chips">
        ${chips.map((c) => `<span class="meta-chip">${escapeHtml(c)}</span>`).join("")}
      </div>
      ${flagsHtml ? `<ul class="findings-list" style="margin-top:8px;font-size:12px;">${flagsHtml}</ul>` : ""}
    </details>
  `;
}

function animateAllBars() {
  setTimeout(() => {
    document.querySelectorAll(".progression-fill[data-target]").forEach((bar) => {
      bar.style.width = `${bar.getAttribute("data-target")}%`;
    });
  }, 80);
}

function renderScreenshotSection(data) {
  const ssPct = Number(data.screenshot_percent) || 0;
  const signals = Array.isArray(data.screenshot_signals) ? data.screenshot_signals : [];
  if (ssPct < 20 && !signals.length) return "";
  const title = data.screenshot_detected
    ? `Screenshot Signals (${data.screenshot_type || "Screen Capture"})`
    : "Screenshot Check Details";
  return `
    <div class="forensic-subbox" style="margin-top: 12px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
        <b>${escapeHtml(title)}</b>
        <span class="mono" style="font-size:11px;color:${data.screenshot_detected ? "#0369a1" : "#475569"};">${ssPct.toFixed(1)}%</span>
      </div>
      ${data.ai_inside_screenshot_note ? `<div style="margin-bottom:6px;color:#0f172a;">${escapeHtml(data.ai_inside_screenshot_note)}</div>` : ""}
      ${signals.length ? `<ul class="findings-list" style="font-size:12px;">${signals.map((s) => `<li>${escapeHtml(s)}</li>`).join("")}</ul>` : ""}
    </div>
  `;
}

function renderFaceDetails(faceDetails) {
  if (!Array.isArray(faceDetails) || !faceDetails.length) return "";
  const cards = faceDetails
    .map((f) => {
      const pct = Number(f.fake_percent) || 0;
      const color = f.status === "Deepfake / Swap Suspect" ? "#dc2626" : pct >= 45 ? "#d97706" : "#059669";
      const subParts = [f.status];
      if (typeof f.raiw_percent === "number") {
        subParts.push(`ONNX ${f.raiw_percent.toFixed(0)}%`);
      }
      if (typeof f.vit_percent === "number" && typeof f.gen_percent === "number") {
        subParts.push(`ViT ${f.vit_percent.toFixed(0)}% · Gen ${f.gen_percent.toFixed(0)}%`);
      }
      if (f.size_px) subParts.push(`${f.size_px}px`);
      return `
        <div class="detail-chip-card">
          <div class="chip-top">
            <span>Face #${escapeHtml(f.index)} (${escapeHtml(f.position)})</span>
            <span class="mono" style="color:${color};">${pct.toFixed(1)}%</span>
          </div>
          <div class="chip-sub">${escapeHtml(subParts.join(" · "))}</div>
        </div>
      `;
    })
    .join("");
  return `
    <div class="forensic-subbox" style="margin-top: 12px;">
      <b>Face-by-Face Deepfake / Swap Scan (Corroborated)</b>
      <div class="detail-chip-grid">${cards}</div>
    </div>
  `;
}

function renderZoneDetails(zoneDetails) {
  if (!Array.isArray(zoneDetails) || !zoneDetails.length) return "";
  const cards = zoneDetails
    .map((z) => {
      const pct = Number(z.ai_percent) || 0;
      const color = pct >= 68 ? "#dc2626" : pct <= 32 ? "#059669" : "#d97706";
      return `
        <div class="detail-chip-card">
          <div class="chip-top">
            <span>${escapeHtml(z.zone)}</span>
            <span class="mono" style="color:${color};">${pct.toFixed(1)}% AI</span>
          </div>
          <div class="chip-sub">${escapeHtml(z.status)}</div>
        </div>
      `;
    })
    .join("");
  return `
    <div class="forensic-subbox" style="margin-top: 12px;">
      <b>Zone-by-Zone AI-Edit / Subject Scan</b>
      <div class="detail-chip-grid">${cards}</div>
    </div>
  `;
}

function renderPipelineSteps(steps) {
  if (!Array.isArray(steps) || !steps.length) return "";
  const rows = steps
    .map(
      (s) => `
      <div class="pipeline-row st-${escapeHtml(s.status || "info")}">
        <span class="p-step">${escapeHtml(s.step)}</span>
        <span class="p-detail">${escapeHtml(s.detail)}</span>
      </div>
    `
    )
    .join("");
  return `
    <div class="forensic-subbox" style="margin-top: 12px;">
      <b>Decision Pipeline (Step-by-Step)</b>
      <div class="pipeline-list">${rows}</div>
    </div>
  `;
}

function renderCategorySignals(title, pct, signals, accentColor) {
  if (!Array.isArray(signals) || !signals.length) return "";
  return `
    <div class="forensic-subbox" style="margin-top: 12px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
        <b>${escapeHtml(title)}</b>
        <span class="mono" style="font-size:11px;color:${accentColor};">${(Number(pct) || 0).toFixed(1)}%</span>
      </div>
      <ul class="findings-list" style="font-size:12px;">${signals.map((s) => `<li>${escapeHtml(s)}</li>`).join("")}</ul>
    </div>
  `;
}

function renderImageResult(data) {
  const code = data.verdict_code || "uncertain";
  const uiMap = {
    real: { verdictClass: "verdict-real", tagClass: "tag-real", icon: "✓", tagText: "REAL PHOTO", color: "#059669", bg: "#ecfdf5", shortCls: "Authentic Real" },
    ai: { verdictClass: "verdict-ai", tagClass: "tag-ai", icon: "⚡", tagText: "AI / FAKE", color: "#dc2626", bg: "#fef2f2", shortCls: "AI Generated" },
    edited: { verdictClass: "verdict-warn", tagClass: "tag-warn", icon: "⚠", tagText: "EDITED / SWAP", color: "#d97706", bg: "#fffbeb", shortCls: "Digitally Edited" },
    screenshot: { verdictClass: "verdict-screenshot", tagClass: "tag-screenshot", icon: "▣", tagText: "REAL SCREENSHOT", color: "#0284c7", bg: "#e0f2fe", shortCls: "Screen Capture" },
    screenshot_ai: { verdictClass: "verdict-screenshot-ai", tagClass: "tag-ai", icon: "⚡", tagText: "AI + SCREENSHOT", color: "#dc2626", bg: "#fef2f2", shortCls: "AI Inside Screenshot" },
    document: { verdictClass: "verdict-document", tagClass: "tag-document", icon: "≡", tagText: "DOCUMENT", color: "#334155", bg: "#f1f5f9", shortCls: "Document / Text" },
    other: { verdictClass: "verdict-other", tagClass: "tag-other", icon: "◈", tagText: "GRAPHIC / OTHER", color: "#6d28d9", bg: "#f5f3ff", shortCls: "Digital Graphic" },
    uncertain: { verdictClass: "verdict-neutral", tagClass: "tag-neutral", icon: "?", tagText: "REVIEW NEEDED", color: "#4338ca", bg: "#eef2ff", shortCls: "Needs Review" },
  };
  const ui = uiMap[code] || uiMap.uncertain;
  const confVal = Number(data.confidence) || 0;
  const confPct = `${Math.round(confVal * 100)}%`;
  const confTier = code === "uncertain" ? "Mixed" : confVal >= 0.85 ? "High" : confVal >= 0.65 ? "Medium" : "Moderate";
  const primaryLikelihood =
    code === "real"
      ? `${Number(data.real_percent || 0).toFixed(0)}% Real`
      : code === "ai" || code === "screenshot_ai"
      ? `${Number(data.ai_percent || 0).toFixed(0)}% AI`
      : code === "edited"
      ? `${Math.max(Number(data.manipulation_percent) || 0, Number(data.face_swap_percent) || 0).toFixed(0)}% Edited`
      : code === "screenshot"
      ? `${Number(data.screenshot_percent || 0).toFixed(0)}% Screen`
      : code === "document"
      ? `${Number(data.document_percent || 0).toFixed(0)}% Doc`
      : code === "other"
      ? `${Number(data.graphic_percent || 0).toFixed(0)}% Graphic`
      : "Mixed";

  const meta = data.metadata || {};
  const faceCount = Number(data.face_count) || 0;
  const evidenceItems = Array.isArray(data.evidence_summary) ? data.evidence_summary : [];
  const activeBarsHtml = renderActiveBars(data.active_bars);
  const categoryBadge = data.display_category || data.clip_category_label || "Image";

  renderKpiStrip([
    { label: "Image Category", value: data.clip_category ? data.clip_category.toUpperCase() : "IMAGE", sub: categoryBadge, color: ui.color },
    { label: "Verdict", value: ui.tagText, sub: (code === "ai" || code === "screenshot_ai") && data.source_provider && data.source_provider !== "unknown" ? `Likely ${data.source_provider_label || data.source_provider}` : ui.shortCls, color: ui.color },
    { label: "Confidence", value: confTier, sub: primaryLikelihood, color: ui.color },
    {
      label: "Provenance",
      value: data.camera_safeguard_applied
        ? "Camera EXIF"
        : meta.c2pa_ai_provenance
        ? "AI C2PA"
        : data.screenshot_detected
        ? "Screenshot"
        : "No EXIF",
      sub: meta.camera || (meta.has_gps ? "GPS Present" : meta.software || (meta.has_exif ? "EXIF Present" : "Stripped / Digital")),
      color: data.camera_safeguard_applied ? "#059669" : meta.c2pa_ai_provenance ? "#dc2626" : data.screenshot_detected ? "#0284c7" : "#334155",
    },
  ]);

  const isSimpleClean = code === "real" || code === "document" || code === "other";
  const collapsibleDetails = `
    <details class="telemetry-details" style="margin-top: 12px;">
      <summary>${isSimpleClean ? "Show Technical Forensic Details (Models, FFT, Faces & Metadata)" : "Full Forensic Evidence & Technical Breakdown"}</summary>
      <div style="margin-top: 10px;">
        ${renderModelAgreement(data.model_scores, data.model_disagreement_percent)}
        ${renderFaceDetails(data.face_details)}
        ${renderZoneDetails(data.zone_details)}
        ${renderScreenshotSection(data)}
        ${
          evidenceItems.length
            ? `<div class="forensic-subbox" style="margin-top: 10px;"><b>Evidence Summary</b><ul class="findings-list" style="font-size:12px;">${evidenceItems.map((e) => `<li>${escapeHtml(e)}</li>`).join("")}</ul></div>`
            : ""
        }
        ${renderMetadataSection(meta, data.detection_type, data)}
      </div>
    </details>
  `;

  resultContainer.innerHTML = `
    <span class="status-pill" style="background: ${ui.bg}; color: ${ui.color};">${escapeHtml(categoryBadge.toUpperCase())}</span>
    <h2>Verification Report</h2>

    <div class="verdict-box ${ui.verdictClass}">
      <div class="verdict-icon">${ui.icon}</div>
      <div class="verdict-text">
        <h3>${escapeHtml(data.prediction)} <span class="confidence-tag ${ui.tagClass}" style="margin-left:6px;vertical-align:middle;">${escapeHtml(primaryLikelihood)}</span></h3>
        <p>${escapeHtml(data.reason)}</p>
      </div>
    </div>

    <div class="progression-card">
      <div class="exec-summary-card">
        <div class="exec-summary-item">
          <div class="es-lbl">Likelihood</div>
          <div class="es-val" style="color:${ui.color};">${escapeHtml(primaryLikelihood)}</div>
        </div>
        <div class="exec-summary-item">
          <div class="es-lbl">Confidence</div>
          <div class="es-val">${escapeHtml(confTier)}</div>
        </div>
        <div class="exec-summary-item">
          <div class="es-lbl">Classification</div>
          <div class="es-val">${escapeHtml(ui.shortCls)}</div>
        </div>
      </div>

      <div class="progression-header">
        <span class="progression-title">Active Verification Signals</span>
        <span class="confidence-tag ${ui.tagClass}">${ui.tagText}</span>
      </div>

      ${activeBarsHtml}
      ${renderPipelineSteps(data.pipeline_steps)}
      ${code === "ai" || code === "edited" || code === "screenshot_ai" ? renderFaceDetails(data.face_details) : ""}
      ${code === "edited" ? renderZoneDetails(data.zone_details) : ""}
      ${code === "document" ? renderCategorySignals("Document Layout Signals", data.document_percent, data.document_signals, "#334155") : ""}
      ${code === "other" ? renderCategorySignals("Graphic / Non-Photo Signals", data.graphic_percent, data.graphic_signals, "#6d28d9") : ""}
      ${code === "screenshot" || code === "screenshot_ai" ? renderScreenshotSection(data) : ""}
      ${collapsibleDetails}
    </div>

    <button type="button" class="btn-reset-scan" id="resetScanBtn">↻ Analyze Another Image</button>
  `;

  const resetBtn = document.getElementById("resetScanBtn");
  if (resetBtn && fileInput) {
    resetBtn.addEventListener("click", () => {
      if (dropZone) dropZone.scrollIntoView({ behavior: "smooth", block: "center" });
      fileInput.click();
    });
  }
  animateAllBars();
}

// ==========================================
// UPLOAD & API EXECUTION
// ==========================================
async function handleFile(file) {
  if (!file) return;
  const allowedMimes = ["image/jpeg", "image/jpg", "image/png", "image/webp"];
  const allowedExt = /\.(jpe?g|png|webp)$/i;
  const fileMime = (file.type || "").toLowerCase().split(";")[0].trim();
  const isStaticImage =
    !fileMime.startsWith("video/") &&
    fileMime !== "image/gif" &&
    (fileMime ? allowedMimes.includes(fileMime) : allowedExt.test(file.name || "")) &&
    allowedExt.test(file.name || "");

  if (!isStaticImage) {
    if (resultSection) {
      resultSection.classList.remove("hidden");
      resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
    }
    if (kpiStrip) kpiStrip.innerHTML = "";
    if (resultContainer) {
      resultContainer.innerHTML = `
        <span class="status-pill" style="background: #fef2f2; color: #dc2626;">UNSUPPORTED FILE</span>
        <h2>Static Images Only</h2>
        <div class="verdict-box verdict-ai" style="margin-top: 12px;">
          <div class="verdict-icon">!</div>
          <div class="verdict-text">
            <h3>Unsupported File Type</h3>
            <p>Only static image files (<b>JPG, PNG, WEBP</b>) are accepted.</p>
          </div>
        </div>
      `;
    }
    return;
  }

  if (currentOriginalUrl) URL.revokeObjectURL(currentOriginalUrl);
  currentOriginalUrl = URL.createObjectURL(file);
  currentHeatmapUrl = "";

  if (resultSection) {
    resultSection.classList.remove("hidden");
    resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }
  if (previewToggleBar) previewToggleBar.classList.add("hidden");
  if (scanOverlay) scanOverlay.classList.remove("hidden");
  if (dropZone) dropZone.classList.add("is-busy");
  if (evidenceMetaStrip) evidenceMetaStrip.textContent = `${file.name} · ${(file.size / 1024).toFixed(1)} KB`;
  if (caseHashBadge) caseHashBadge.textContent = "SHA-256: COMPUTING...";
  if (kpiStrip) kpiStrip.innerHTML = "";
  setPreviewView("original");

  const scanStepsList = [
    "Step 1: Checking Image Category (Photo / Screenshot / Document / Graphic)",
    "Step 2: Checking Authentic Camera EXIF & AI vs Real Ensemble",
    "Step 3: Checking Face-Swap / Deepfake on Detected Faces",
    "Step 4: Checking AI-Added Person, Splicing & Clone Edits",
  ];

  const scanStartedAt = Date.now();
  if (resultContainer) {
    resultContainer.innerHTML = `
      <span class="status-pill">LIVE PIPELINE SCAN IN PROGRESS</span>
      <h2>Analyzing Image Step-by-Step...</h2>
      <div class="scan-progress-wrap">
        <div class="scan-progress-track"><div class="scan-progress-bar" id="liveScanBar"></div></div>
        <span class="mono" id="liveScanPct" style="font-size:12px;color:#334155;min-width:68px;text-align:right;">8% · 0.0s</span>
      </div>
      <div class="scan-steps" id="liveScanSteps">
        ${scanStepsList
          .map(
            (label, idx) => `
          <div class="scan-step ${idx === 0 ? "active" : ""}" data-step="${idx}">
            <span class="scan-step-dot"></span>
            <span>${escapeHtml(label)}</span>
          </div>`
          )
          .join("")}
      </div>
    `;
  }

  let stepIdx = 0;
  const stepTimer = setInterval(() => {
    const elapsed = (Date.now() - scanStartedAt) / 1000;
    const pct = Math.min(92, Math.round(8 + (1 - Math.exp(-elapsed / 3.5)) * 86));
    const barEl = document.getElementById("liveScanBar");
    const pctEl = document.getElementById("liveScanPct");
    if (barEl) barEl.style.width = `${pct}%`;
    if (pctEl) pctEl.textContent = `${pct}% · ${elapsed.toFixed(1)}s`;

    const stepsEl = document.getElementById("liveScanSteps");
    if (!stepsEl) return;
    const targetIdx = Math.min(scanStepsList.length - 1, Math.floor(elapsed / 1.4));
    while (stepIdx < targetIdx) {
      const prev = stepsEl.querySelector(`[data-step="${stepIdx}"]`);
      if (prev) {
        prev.classList.remove("active");
        prev.classList.add("done");
      }
      stepIdx += 1;
      const next = stepsEl.querySelector(`[data-step="${stepIdx}"]`);
      if (next) next.classList.add("active");
    }
  }, 200);

  const formData = new FormData();
  formData.append("file", file);

  try {
    const response = await fetch(`${API_BASE}/detect`, { method: "POST", body: formData });
    clearInterval(stepTimer);
    if (scanOverlay) scanOverlay.classList.add("hidden");
    if (dropZone) dropZone.classList.remove("is-busy");
    if (!response.ok) {
      let errMsg = `Server returned status ${response.status}`;
      try {
        const errBody = await response.json();
        if (errBody && errBody.detail) errMsg = errBody.detail;
      } catch (_) {}
      const err = new Error(errMsg);
      err.status = response.status;
      throw err;
    }
    const data = await response.json();

    if (data.heatmap_b64) {
      currentHeatmapUrl = data.heatmap_b64;
      if (previewToggleBar) previewToggleBar.classList.remove("hidden");
      // Always keep Original clean on Real / Screenshot / Document / Graphic (never flash orange overlay!)
      setPreviewView(data.verdict_code === "edited" ? "heatmap" : "original");
    }

    renderImageResult(data);
  } catch (error) {
    clearInterval(stepTimer);
    if (scanOverlay) scanOverlay.classList.add("hidden");
    if (dropZone) dropZone.classList.remove("is-busy");
    console.error("Backend Error:", error);
    if (resultContainer) {
      if (error && error.status === 400) {
        if (kpiStrip) kpiStrip.innerHTML = "";
        resultContainer.innerHTML = `
          <span class="status-pill" style="background: #fef2f2; color: #dc2626;">UNSUPPORTED FILE</span>
          <h2>Static Images Only</h2>
          <div class="verdict-box verdict-ai" style="margin-top: 12px;">
            <div class="verdict-icon">!</div>
            <div class="verdict-text">
              <h3>${escapeHtml(error.message || "Only static JPG, PNG, or WEBP images are supported.")}</h3>
              <p>Please upload a static JPG, PNG, or WEBP image file.</p>
            </div>
          </div>
        `;
      } else {
        resultContainer.innerHTML = `
          <span class="status-pill" style="background: #fef2f2; color: #dc2626;">CONNECTION ERROR</span>
          <h2>Backend Unreachable</h2>
          <div class="verdict-box verdict-ai" style="margin-top: 12px;">
            <div class="verdict-icon">!</div>
            <div class="verdict-text">
              <h3>Could Not Reach Python Server</h3>
              <p>Run <code>python app.py</code> inside <code>D:\\avishakar\\backend</code> on port 5001.</p>
            </div>
          </div>
        `;
      }
    }
  }
}

// ==========================================
// MOBILE MENU
// ==========================================
if (menuToggle && navLinks) {
  menuToggle.addEventListener("click", () => {
    const isOpen = navLinks.classList.toggle("open");
    menuToggle.setAttribute("aria-expanded", isOpen);
  });
}

document.querySelectorAll(".nav-links a").forEach((link) => {
  link.addEventListener("click", () => {
    if (navLinks) navLinks.classList.remove("open");
    if (menuToggle) menuToggle.setAttribute("aria-expanded", "false");
    document.querySelectorAll(".nav-links a").forEach((item) => item.classList.remove("active"));
    link.classList.add("active");
  });
});

// ==========================================
// SCROLL-REVEAL OBSERVER
// ==========================================
const revealTargets = document.querySelectorAll(".reveal-item");
if ("IntersectionObserver" in window && revealTargets.length > 0) {
  const revealObserver = new IntersectionObserver(
    (entries, observer) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          observer.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.12, rootMargin: "0px 0px -24px 0px" }
  );
  revealTargets.forEach((el) => revealObserver.observe(el));
} else {
  revealTargets.forEach((el) => el.classList.add("is-visible"));
}
