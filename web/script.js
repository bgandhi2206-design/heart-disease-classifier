"use strict";

const SAMPLE_PATIENT = {
  age: 54,
  chol: 240,
  trestbps: 130,
  cp: 3,
};

const FIELD_RULES = {
  age: {
    label: "Age",
    minHard: 1,
    maxHard: 120,
    sliderMin: 20,
    sliderMax: 90,
    checkAdvisory: (v) => {
      if (v < 25) return "That age is younger than the Cleveland adult cohort (29–77 yrs), please double-check.";
      if (v > 85) return "That age is above the Cleveland cohort maximum (77 yrs), please double-check.";
      return "";
    },
  },
  chol: {
    label: "Cholesterol",
    minHard: 1,
    maxHard: 1000,
    sliderMin: 100,
    sliderMax: 600,
    checkAdvisory: (v) => {
      if (v < 120) return "That cholesterol value looks unusually low for mg/dL, please double-check.";
      if (v >= 320) return "That cholesterol value looks unusually high—please double-check the lab report.";
      return "";
    },
  },
  trestbps: {
    label: "Resting blood pressure",
    minHard: 1,
    maxHard: 300,
    sliderMin: 80,
    sliderMax: 220,
    checkAdvisory: (v) => {
      if (v < 90) return "That blood pressure looks unusually low, please double-check the reading.";
      if (v >= 160) return "That blood pressure looks unusually high, please double-check.";
      return "";
    },
  },
};

const form = document.getElementById("intake-form");
const submitBtn = document.getElementById("submit-btn");
const formStatus = document.getElementById("form-status");
const loadSampleBtn = document.getElementById("load-sample-btn");

const resultSheet = document.getElementById("result-sheet");
const resultBadge = document.getElementById("result-badge");
const resultHeadline = document.getElementById("result-headline");
const bestModelInline = document.getElementById("best-model-inline");
const probabilityValue = document.getElementById("probability-value");
const probFill = document.getElementById("prob-fill");
const probDot = document.getElementById("prob-dot");
const resultExplanation = document.getElementById("result-explanation");
const resultWarnings = document.getElementById("result-warnings");
const agreementCount = document.getElementById("agreement-count");
const modelVotesList = document.getElementById("model-votes-list");
const resultDisclaimer = document.getElementById("result-disclaimer");

const modelsTableBody = document.getElementById("models-table-body");
const bestModelRationale = document.getElementById("best-model-rationale");

function clamp(val, min, max) {
  return Math.min(Math.max(val, min), max);
}

function validateNumericField(name) {
  const input = document.getElementById(`${name}-input`);
  const feedback = document.getElementById(`${name}-feedback`);
  const rule = FIELD_RULES[name];
  const raw = input.value.trim();

  if (raw === "" || Number.isNaN(Number(raw))) {
    feedback.textContent = `Please enter a valid number for ${rule.label.toLowerCase()}.`;
    feedback.className = "field-feedback is-error";
    return false;
  }

  const val = Number(raw);
  if (val < rule.minHard || val > rule.maxHard) {
    feedback.textContent = `${rule.label} must be between ${rule.minHard} and ${rule.maxHard}.`;
    feedback.className = "field-feedback is-error";
    return false;
  }

  const advisory = rule.checkAdvisory(val);
  if (advisory) {
    feedback.textContent = advisory;
    feedback.className = "field-feedback is-advisory";
  } else {
    feedback.textContent = "";
    feedback.className = "field-feedback";
  }
  return true;
}

function bindSliderAndNumber(name) {
  const numberInput = document.getElementById(`${name}-input`);
  const sliderInput = document.getElementById(`${name}-slider`);
  const rule = FIELD_RULES[name];

  sliderInput.addEventListener("input", () => {
    numberInput.value = sliderInput.value;
    validateNumericField(name);
  });

  numberInput.addEventListener("input", () => {
    const num = Number(numberInput.value);
    if (!Number.isNaN(num) && numberInput.value.trim() !== "") {
      sliderInput.value = String(clamp(num, rule.sliderMin, rule.sliderMax));
    }
    validateNumericField(name);
  });
}

function getSelectedCp() {
  const checked = form.querySelector('input[name="cp"]:checked');
  return checked ? Number(checked.value) : null;
}

function applyValues(patient) {
  Object.keys(FIELD_RULES).forEach((key) => {
    const input = document.getElementById(`${key}-input`);
    const slider = document.getElementById(`${key}-slider`);
    const rule = FIELD_RULES[key];
    input.value = String(patient[key]);
    slider.value = String(clamp(patient[key], rule.sliderMin, rule.sliderMax));
    validateNumericField(key);
  });

  const radio = form.querySelector(`input[name="cp"][value="${patient.cp}"]`);
  if (radio) radio.checked = true;
}

function renderPrediction(data) {
  const isHighRisk = data.predicted_label === 1;
  const pct = Math.round(data.probability * 1000) / 10;
  const isInitialRender = resultSheet.classList.contains("is-idle");

  if (!isInitialRender) {
    resultSheet.classList.add("is-updating");
  }

  resultSheet.classList.remove("is-idle", "is-low-risk", "is-high-risk");
  resultSheet.classList.add(isHighRisk ? "is-high-risk" : "is-low-risk");

  resultBadge.textContent = data.predicted_class;
  resultHeadline.textContent = data.summary;
  bestModelInline.textContent = data.best_model;
  probabilityValue.textContent = `${pct.toFixed(1)}%`;

  const clampedPct = clamp(pct, 0, 100);
  probFill.style.width = `${clampedPct}%`;
  probDot.style.left = `${clampedPct}%`;

  resultExplanation.textContent = data.explanation;

  if (Array.isArray(data.warnings) && data.warnings.length > 0) {
    resultWarnings.hidden = false;
    resultWarnings.textContent = data.warnings.join(" ");
  } else {
    resultWarnings.hidden = true;
    resultWarnings.textContent = "";
  }

  agreementCount.textContent = `${data.agreement.agree_count} of ${data.agreement.total_models} agree`;
  modelVotesList.innerHTML = "";

  data.model_votes.forEach((vote) => {
    const li = document.createElement("li");
    li.className = "vote-item";

    const left = document.createElement("span");
    left.className = "vote-name-wrap";

    const mark = document.createElement("span");
    mark.className = `vote-mark ${vote.predicted_label === 1 ? "is-positive" : "is-negative"}`;
    mark.setAttribute("aria-hidden", "true");

    const name = document.createElement("span");
    name.textContent = vote.model;

    left.appendChild(mark);
    left.appendChild(name);

    if (vote.is_best) {
      const tag = document.createElement("span");
      tag.className = "vote-tag";
      tag.textContent = "Primary";
      left.appendChild(tag);
    }

    const right = document.createElement("span");
    right.className = `vote-outcome tabular ${vote.predicted_label === 1 ? "is-positive" : ""}`;
    right.textContent = `${vote.predicted_class} · ${(vote.probability * 100).toFixed(1)}%`;

    li.appendChild(left);
    li.appendChild(right);
    modelVotesList.appendChild(li);
  });

  if (data.disclaimer) {
    resultDisclaimer.textContent = data.disclaimer;
  }

  if (!isInitialRender) {
    window.setTimeout(() => {
      resultSheet.classList.remove("is-updating");
    }, 100);
  } else {
    window.requestAnimationFrame(() => {
      resultSheet.classList.add("has-animated");
    });
  }
}

function showServerUnavailableState(reason) {
  resultSheet.classList.remove("is-idle", "is-updating", "is-low-risk", "is-high-risk");
  resultBadge.textContent = "Server offline";
  resultHeadline.textContent = "Could not reach the prediction server.";
  bestModelInline.textContent = "Primary model";
  probabilityValue.textContent = "—";
  probFill.style.width = "0%";
  probDot.style.left = "0%";
  resultExplanation.textContent =
    reason ||
    "Make sure the local app is running (start it with python run.py), then click Update Screening Note or refresh the page.";
  resultWarnings.hidden = true;
  resultWarnings.textContent = "";
  agreementCount.textContent = "Unavailable";
  modelVotesList.innerHTML = "";
}

async function runPrediction() {
  const validAll = ["age", "chol", "trestbps"].every(validateNumericField);
  const cp = getSelectedCp();

  if (!validAll || cp === null) {
    formStatus.textContent = "Please correct the highlighted fields above.";
    return;
  }

  const payload = {
    age: Number(document.getElementById("age-input").value),
    chol: Number(document.getElementById("chol-input").value),
    trestbps: Number(document.getElementById("trestbps-input").value),
    cp,
  };

  submitBtn.disabled = true;
  formStatus.textContent = "Checking models...";

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const msg = data.detail || "Unable to evaluate those readings.";
      formStatus.textContent = typeof msg === "string" ? msg : "Please verify your input values.";
      return;
    }

    renderPrediction(data);
    formStatus.textContent = "Screening note updated.";
  } catch (err) {
    showServerUnavailableState();
    formStatus.textContent = "Could not reach the prediction server. Run `python run.py` and try again.";
  } finally {
    submitBtn.disabled = false;
  }
}

async function loadModelComparison() {
  try {
    const response = await fetch("/models");
    if (!response.ok) {
      bestModelRationale.textContent = "Model comparison metrics are unavailable until training completes.";
      modelsTableBody.innerHTML =
        '<tr><td colspan="8">Model comparison is not available yet. Restart with python run.py if models have not finished training.</td></tr>';
      return;
    }
    const data = await response.json();
    const bestName = data.best_model?.name || "";
    bestModelRationale.textContent = data.best_model?.rationale || "";

    modelsTableBody.innerHTML = "";
    (data.models || []).forEach((row) => {
      const tr = document.createElement("tr");
      const isBest = row.model === bestName;
      if (isBest) tr.className = "is-best";

      const modelTd = document.createElement("td");
      const modelWrap = document.createElement("span");
      modelWrap.className = "model-cell";

      const nameSpan = document.createElement("span");
      nameSpan.textContent = row.model;
      if (isBest) nameSpan.className = "best-model-name";
      modelWrap.appendChild(nameSpan);

      if (isBest) {
        const tag = document.createElement("span");
        tag.className = "selected-tag";
        tag.textContent = "Selected";
        modelWrap.appendChild(tag);
      }
      modelTd.appendChild(modelWrap);
      tr.appendChild(modelTd);

      const cells = [
        `${(row.recall * 100).toFixed(1)}%`,
        row.f1.toFixed(3),
        row.roc_auc.toFixed(3),
        `${(row.precision * 100).toFixed(1)}%`,
        `${(row.accuracy * 100).toFixed(1)}%`,
        row.cv_mean_std,
        `${Number(row.training_time_sec).toFixed(2)}s`,
      ];

      cells.forEach((val) => {
        const td = document.createElement("td");
        td.className = "num-col";
        td.textContent = val;
        tr.appendChild(td);
      });

      modelsTableBody.appendChild(tr);
    });
  } catch (err) {
    bestModelRationale.textContent =
      "Could not reach the prediction server to load the model ledger. Start the app with python run.py and refresh.";
    modelsTableBody.innerHTML =
      '<tr><td colspan="8">Model comparison unavailable while the local server is offline.</td></tr>';
  }
}

function init() {
  ["age", "chol", "trestbps"].forEach(bindSliderAndNumber);

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    runPrediction();
  });

  loadSampleBtn.addEventListener("click", () => {
    applyValues(SAMPLE_PATIENT);
    runPrediction();
  });

  applyValues(SAMPLE_PATIENT);
  loadModelComparison();
  runPrediction();
}

document.addEventListener("DOMContentLoaded", init);
