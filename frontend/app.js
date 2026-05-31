/**
 * app.js
 * ------
 * CropGuard AI — Frontend logic
 *
 * Handles:
 *  - Drag & drop + click-to-upload with image preview
 *  - POST /predict  → disease name + animated confidence bar + severity badge
 *  - POST /explain  → Grad-CAM heatmap display
 *  - Loading spinner management
 *  - Error toast notifications
 */

"use strict";

// ── API base URL (change if Flask runs on a different host/port) ───────────
const API_BASE = "http://127.0.0.1:5000";

// ── DOM references ────────────────────────────────────────────────────────
const dropZone        = document.getElementById("drop-zone");
const fileInput       = document.getElementById("file-input");
const previewWrapper  = document.getElementById("preview-wrapper");
const previewImg      = document.getElementById("preview-img");
const removeBtn       = document.getElementById("remove-btn");
const btnDetect       = document.getElementById("btn-detect");
const btnExplain      = document.getElementById("btn-explain");
const spinnerOverlay  = document.getElementById("spinner-overlay");
const spinnerText     = document.getElementById("spinner-text");
const resultsSection  = document.getElementById("results-section");
const diseaseName     = document.getElementById("disease-name");
const confidenceValue = document.getElementById("confidence-value");
const progressFill    = document.getElementById("progress-fill");
const severityBadge   = document.getElementById("severity-badge");
const resultOriginal  = document.getElementById("result-original");
const resultHeatmap   = document.getElementById("result-heatmap");
const heatmapPlaceholder = document.getElementById("heatmap-placeholder");
const toast           = document.getElementById("toast");
const toastMessage    = document.getElementById("toast-message");

// ── State ─────────────────────────────────────────────────────────────────
let selectedFile = null;
let toastTimer   = null;

// ══════════════════════════════════════════════════════════════════════════
// Drag & Drop + File Selection
// ══════════════════════════════════════════════════════════════════════════

/** Open the hidden file input when the drop zone is clicked. */
dropZone.addEventListener("click", () => fileInput.click());

/** Keyboard accessibility — trigger click on Enter/Space. */
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

/** Highlight drop zone on drag-over. */
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-over");
});

/** Handle dropped files. */
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (file) handleFileSelected(file);
});

/** Handle files chosen via the file picker. */
fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) handleFileSelected(fileInput.files[0]);
});

/** Remove the selected image and reset the UI. */
removeBtn.addEventListener("click", resetUpload);

/**
 * Validate and preview the selected file.
 * @param {File} file
 */
function handleFileSelected(file) {
  const ALLOWED = ["image/jpeg", "image/png", "image/webp", "image/bmp"];
  const MAX_MB  = 10;

  if (!ALLOWED.includes(file.type)) {
    showToast("Unsupported file type. Please upload a JPG, PNG, or WEBP image.", "error");
    return;
  }

  if (file.size > MAX_MB * 1024 * 1024) {
    showToast(`File too large. Maximum size is ${MAX_MB} MB.`, "error");
    return;
  }

  selectedFile = file;

  // Show preview
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    previewWrapper.classList.remove("hidden");
    dropZone.classList.add("hidden");
  };
  reader.readAsDataURL(file);

  // Enable action buttons
  btnDetect.disabled  = false;
  btnExplain.disabled = false;

  // Reset previous results
  resetResults();
}

/** Reset the upload area to its initial state. */
function resetUpload() {
  selectedFile = null;
  fileInput.value = "";
  previewImg.src  = "";
  previewWrapper.classList.add("hidden");
  dropZone.classList.remove("hidden");
  btnDetect.disabled  = true;
  btnExplain.disabled = true;
  resetResults();
}

// ══════════════════════════════════════════════════════════════════════════
// API Calls
// ══════════════════════════════════════════════════════════════════════════

/** POST /predict — run disease detection. */
btnDetect.addEventListener("click", async () => {
  if (!selectedFile) return;

  setLoading(true, "Detecting disease…");
  setButtonsDisabled(true);

  try {
    const formData = new FormData();
    formData.append("image", selectedFile);

    const response = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      body:   formData,
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || `Server error ${response.status}`);
    }

    displayPrediction(data);

  } catch (err) {
    showToast(`Detection failed: ${err.message}`, "error");
  } finally {
    setLoading(false);
    setButtonsDisabled(false);
  }
});

/** POST /explain — generate Grad-CAM heatmap. */
btnExplain.addEventListener("click", async () => {
  if (!selectedFile) return;

  setLoading(true, "Generating Grad-CAM heatmap…");
  setButtonsDisabled(true);

  try {
    const formData = new FormData();
    formData.append("image", selectedFile);

    const response = await fetch(`${API_BASE}/explain`, {
      method: "POST",
      body:   formData,
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || `Server error ${response.status}`);
    }

    displayHeatmap(data.heatmap);

  } catch (err) {
    showToast(`Explanation failed: ${err.message}`, "error");
  } finally {
    setLoading(false);
    setButtonsDisabled(false);
  }
});

// ══════════════════════════════════════════════════════════════════════════
// UI Update Helpers
// ══════════════════════════════════════════════════════════════════════════

/**
 * Render the prediction result in the results card.
 * @param {{ disease_name: string, confidence: number, class_id: number }} data
 */
function displayPrediction(data) {
  // Show results section
  resultsSection.classList.remove("hidden");

  // Disease name — replace underscores/triple-underscores for readability
  const readable = formatClassName(data.disease_name);
  diseaseName.textContent = readable;

  // Confidence bar (animated)
  const pct = Math.round(data.confidence);
  confidenceValue.textContent = `${pct}%`;

  // Animate after a short delay so the transition is visible
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      progressFill.style.width = `${pct}%`;
      const track = progressFill.closest("[role=progressbar]");
      if (track) track.setAttribute("aria-valuenow", pct);
    });
  });

  // Severity badge
  const { label, cls } = getSeverity(pct);
  severityBadge.textContent = label;
  severityBadge.className   = `severity-badge ${cls}`;

  // Original image in results panel
  resultOriginal.src = previewImg.src;

  // Scroll to results
  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

/**
 * Display the Grad-CAM heatmap.
 * @param {string} base64Png  – data:image/png;base64,… string
 */
function displayHeatmap(base64Png) {
  // Make sure results section is visible
  resultsSection.classList.remove("hidden");

  resultHeatmap.src = base64Png;
  resultHeatmap.classList.remove("hidden");
  heatmapPlaceholder.classList.add("hidden");

  // Refresh feather icons in case new ones were added
  if (window.feather) feather.replace();
}

/** Clear all result fields. */
function resetResults() {
  resultsSection.classList.add("hidden");
  diseaseName.textContent     = "—";
  confidenceValue.textContent = "0%";
  progressFill.style.width    = "0%";
  severityBadge.textContent   = "—";
  severityBadge.className     = "severity-badge";
  resultOriginal.src          = "";
  resultHeatmap.src           = "";
  resultHeatmap.classList.add("hidden");
  heatmapPlaceholder.classList.remove("hidden");
}

// ══════════════════════════════════════════════════════════════════════════
// Spinner
// ══════════════════════════════════════════════════════════════════════════

/**
 * Show or hide the loading spinner.
 * @param {boolean} visible
 * @param {string}  [message]
 */
function setLoading(visible, message = "Processing…") {
  if (visible) {
    spinnerText.textContent = message;
    spinnerOverlay.classList.remove("hidden");
  } else {
    spinnerOverlay.classList.add("hidden");
  }
}

/** Enable or disable both action buttons. */
function setButtonsDisabled(disabled) {
  btnDetect.disabled  = disabled;
  btnExplain.disabled = disabled;
}

// ══════════════════════════════════════════════════════════════════════════
// Toast Notifications
// ══════════════════════════════════════════════════════════════════════════

/**
 * Show a toast notification.
 * @param {string} message
 * @param {"info"|"error"} [type="info"]
 * @param {number} [duration=4000]  ms before auto-dismiss
 */
function showToast(message, type = "info", duration = 4000) {
  if (toastTimer) clearTimeout(toastTimer);

  toastMessage.textContent = message;
  toast.className = `toast ${type === "error" ? "error" : ""}`;
  toast.classList.remove("hidden");

  // Refresh feather icons inside toast
  if (window.feather) feather.replace();

  toastTimer = setTimeout(() => {
    toast.classList.add("hidden");
  }, duration);
}

// ══════════════════════════════════════════════════════════════════════════
// Utility
// ══════════════════════════════════════════════════════════════════════════

/**
 * Convert a PlantVillage class name to a human-readable string.
 * e.g. "Tomato___Early_blight" → "Tomato — Early Blight"
 * @param {string} name
 * @returns {string}
 */
function formatClassName(name) {
  const parts = name.split("___");
  if (parts.length === 2) {
    const plant   = parts[0].replace(/_/g, " ").replace(/,/g, ",");
    const disease = parts[1].replace(/_/g, " ");
    return `${plant} — ${toTitleCase(disease)}`;
  }
  return name.replace(/_/g, " ");
}

/**
 * Convert a string to Title Case.
 * @param {string} str
 * @returns {string}
 */
function toTitleCase(str) {
  return str.replace(/\w\S*/g, (word) =>
    word.charAt(0).toUpperCase() + word.slice(1).toLowerCase()
  );
}

/**
 * Determine severity label and CSS class from confidence percentage.
 * @param {number} pct  0-100
 * @returns {{ label: string, cls: string }}
 */
function getSeverity(pct) {
  if (pct >= 80) return { label: "High Confidence",   cls: "high"   };
  if (pct >= 50) return { label: "Medium Confidence", cls: "medium" };
  return              { label: "Low Confidence",    cls: "low"    };
}
