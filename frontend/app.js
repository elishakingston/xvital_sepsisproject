/**
 * X-VitalGNN Clinical AI Decision-Support Frontend Application
 * Final Production UI Integration & Demo (Phase T)
 */

const VITAL_SIGNS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"];

const TIME_LABELS_6H = ["T-5", "T-4", "T-3", "T-2", "T-1", "T"];
const TIME_LABELS_12H = [
  "T-11", "T-10", "T-9", "T-8", "T-7", "T-6",
  "T-5", "T-4", "T-3", "T-2", "T-1", "T"
];

const state = {
  mode: '6h', // '6h' (primary default) or '12h' (research)
  observations: [],
  patientId: null,
  activeDemoType: null,
  charts: {},
  currentResult: null,
  graphNodes: [],
  graphEdges: []
};

// Initialize Application
document.addEventListener("DOMContentLoaded", () => {
  initMode('6h');
  initEventListeners();
  checkBackendHealth();
  initGraphCanvasListener();
  setInterval(checkBackendHealth, 15000); // 15s health check
});

// Mode Switcher (6h vs 12h)
async function initMode(mode) {
  state.mode = mode.toLowerCase();
  const numRows = state.mode === '6h' ? 6 : 12;
  const timeLabels = state.mode === '6h' ? TIME_LABELS_6H : TIME_LABELS_12H;
  const totalCells = numRows * 7;

  // Update Model Switcher Buttons
  document.getElementById("btn-mode-6h")?.classList.toggle("active", state.mode === '6h');
  document.getElementById("btn-mode-12h")?.classList.toggle("active", state.mode === '12h');

  // Update Badges & Titles
  const panelBadge = document.getElementById("panel-mode-badge");
  if (panelBadge) {
    panelBadge.textContent = state.mode === '6h' ? "6-Hour Observation Window" : "12-Hour Observation Window";
  }

  const rowSummary = document.getElementById("input-row-summary");
  if (rowSummary) {
    rowSummary.textContent = state.mode === '6h' 
      ? "6 consecutive hourly observations (T-5 → T)" 
      : "12 consecutive hourly observations (T-11 → T)";
  }

  const gridTotal = document.getElementById("grid-total-count");
  if (gridTotal) gridTotal.textContent = String(totalCells);
  const gridTotal2 = document.getElementById("grid-total-count-2");
  if (gridTotal2) gridTotal2.textContent = String(totalCells);

  const predThreshold = document.getElementById("pred-threshold-badge");
  if (predThreshold) {
    predThreshold.textContent = `Decision Threshold: ${state.mode === '6h' ? '1.00% (0.0100)' : '2.00% (0.0200)'}`;
  }

  const trendsTitle = document.getElementById("trends-title");
  if (trendsTitle) {
    trendsTitle.textContent = `${state.mode === '6h' ? '6-HOUR' : '12-HOUR'} VITAL TRENDS`;
  }

  const infoLookback = document.getElementById("info-lookback");
  if (infoLookback) {
    infoLookback.textContent = state.mode === '6h' ? "6 Hours (T-5 → T)" : "12 Hours (T-11 → T)";
  }

  const infoGraph = document.getElementById("info-graph");
  if (infoGraph) {
    infoGraph.textContent = state.mode === '6h' 
      ? "42 Nodes | 161 Undirected Edges (322 Pairs)" 
      : "84 Nodes | 329 Undirected Edges (658 Pairs)";
  }

  const infoThreshold = document.getElementById("info-threshold");
  if (infoThreshold) {
    infoThreshold.textContent = state.mode === '6h' ? "0.0100 (1.00% Calibrated Sepsis Risk)" : "0.0200 (2.00% Calibrated Sepsis Risk)";
  }

  // Reset Prediction to Placeholder
  resetPredictionState();

  // If a demo was active, automatically load the matching demo in the new mode
  if (state.activeDemoType) {
    const isHigh = state.activeDemoType === 'high';
    const curIdx = isHigh ? Math.max(0, demoIndexHigh - 1) : Math.max(0, demoIndexLow - 1);
    try {
      const res = await fetch(`/api/demo-data/${state.activeDemoType}?mode=${state.mode}&index=${curIdx}`);
      if (res.ok) {
        const data = await res.json();
        const pidInput = document.getElementById("patient-id-input");
        if (pidInput) pidInput.value = data.patient_id;
        state.patientId = data.patient_id;
        populateVitalsGrid(data.vitals || data.observations || []);
        return;
      }
    } catch (e) {
      console.warn("Could not reload demo on mode switch:", e);
    }
  }

  // Otherwise, initialize observations matrix
  state.observations = Array(numRows).fill(null).map(() => ({
    HR: null, O2Sat: null, Temp: null, SBP: null, MAP: null, DBP: null, Resp: null
  }));

  renderVitalsTable(timeLabels);
  updateDataCounters();
  renderCharts(state.observations, timeLabels);
}


// Render Vitals Input Grid
function renderVitalsTable(timeLabels) {
  const tbody = document.getElementById("vitals-table-body");
  if (!tbody) return;
  tbody.innerHTML = "";

  timeLabels.forEach((label, rowIdx) => {
    const tr = document.createElement("tr");

    // Hour Label Cell
    const tdHour = document.createElement("td");
    tdHour.className = "hour-col";
    tdHour.textContent = label;
    tr.appendChild(tdHour);

    // 7 Vital Input Cells
    VITAL_SIGNS.forEach(vital => {
      const td = document.createElement("td");
      const input = document.createElement("input");
      input.type = "number";
      input.step = (vital === "Temp" || vital === "O2Sat") ? "0.1" : "1";
      input.placeholder = "NaN";
      input.dataset.row = rowIdx;
      input.dataset.vital = vital;
      input.setAttribute("aria-label", `${vital} at time ${label}`);

      const currentVal = state.observations[rowIdx]?.[vital];
      if (currentVal !== null && currentVal !== undefined && !isNaN(currentVal)) {
        input.value = currentVal;
      }

      input.addEventListener("input", (e) => {
        const valStr = e.target.value.trim();
        const val = valStr === "" ? null : parseFloat(valStr);
        state.observations[rowIdx][vital] = (val !== null && !isNaN(val)) ? val : null;
        updateDataCounters();
      });

      td.appendChild(input);
      tr.appendChild(td);
    });

    tbody.appendChild(tr);
  });
}

// Update Observed vs Missing Counters
function updateDataCounters() {
  const numRows = state.mode === '6h' ? 6 : 12;
  const total = numRows * 7;
  let observed = 0;

  for (let r = 0; r < numRows; r++) {
    for (const v of VITAL_SIGNS) {
      const val = state.observations[r]?.[v];
      if (val !== null && val !== undefined && !isNaN(val)) {
        observed++;
      }
    }
  }

  const missing = total - observed;
  const elObs = document.getElementById("grid-observed-count");
  if (elObs) elObs.textContent = String(observed);
  const elMiss = document.getElementById("grid-missing-count");
  if (elMiss) elMiss.textContent = String(missing);
}

// Populate Vitals Grid with Array of Row Objects
function populateVitalsGrid(dataRows) {
  const numRows = state.mode === '6h' ? 6 : 12;
  const timeLabels = state.mode === '6h' ? TIME_LABELS_6H : TIME_LABELS_12H;
  const selectedRows = dataRows.slice(-numRows);

  for (let r = 0; r < numRows; r++) {
    const rowObj = selectedRows[r] || {};
    for (const v of VITAL_SIGNS) {
      const rawVal = rowObj[v];
      const val = (rawVal === null || rawVal === undefined || isNaN(rawVal)) ? null : parseFloat(rawVal);
      state.observations[r][v] = val;
    }
  }

  renderVitalsTable(timeLabels);
  updateDataCounters();
  renderCharts(state.observations, timeLabels);
}

// Reset Prediction UI to Initial State
function resetPredictionState() {
  state.currentResult = null;
  document.getElementById("prediction-placeholder")?.style.setProperty("display", "block");
  document.getElementById("prediction-active-result")?.style.setProperty("display", "none");
  document.getElementById("explainability-placeholder")?.style.setProperty("display", "block");
  document.getElementById("explainability-active-container")?.style.setProperty("display", "none");
  document.getElementById("btn-export-report")?.style.setProperty("display", "none");
}

// Event Listeners Initialization
function initEventListeners() {
  // Mode Switchers
  document.getElementById("btn-mode-6h")?.addEventListener("click", () => initMode('6h'));
  document.getElementById("btn-mode-12h")?.addEventListener("click", () => initMode('12h'));

  // Prediction Button
  document.getElementById("btn-run-prediction")?.addEventListener("click", handleRunPrediction);

  // Demo Loaders
  document.getElementById("btn-load-high-risk")?.addEventListener("click", () => loadDemoData("high"));
  document.getElementById("btn-load-stable")?.addEventListener("click", () => loadDemoData("low"));

  // Clear Input Button
  document.getElementById("btn-clear-table")?.addEventListener("click", handleClearTable);

  // CSV Upload
  const fileInput = document.getElementById("csv-file-input");
  document.getElementById("btn-upload-csv")?.addEventListener("click", () => fileInput?.click());
  fileInput?.addEventListener("change", handleCSVUpload);

  // Export Report Button
  document.getElementById("btn-export-report")?.addEventListener("click", handleExportReport);
}

// Check Backend Health
async function checkBackendHealth() {
  const dotModel = document.getElementById("dot-model");
  const textModel = document.getElementById("text-model-status");
  const dotApi = document.getElementById("dot-api");
  const textApi = document.getElementById("text-api-status");

  try {
    const res = await fetch("/api/health");
    if (res.ok) {
      const data = await res.json();
      if (dotModel) { dotModel.className = "status-dot online"; }
      if (textModel) textModel.textContent = "MODEL ONLINE";
      if (dotApi) { dotApi.className = "status-dot online"; }
      if (textApi) textApi.textContent = "API CONNECTED";
    } else {
      throw new Error("Health check returned status " + res.status);
    }
  } catch (err) {
    if (dotModel) { dotModel.className = "status-dot offline"; }
    if (textModel) textModel.textContent = "MODEL OFFLINE";
    if (dotApi) { dotApi.className = "status-dot offline"; }
    if (textApi) textApi.textContent = "API DISCONNECTED";
  }
}

let demoIndexHigh = 0;
let demoIndexLow = 0;

// Load Demonstration Trajectory from Backend (Cycles through distinct clinical patient cases)
async function loadDemoData(riskType) {
  try {
    const isHigh = riskType === 'high';
    const currentIndex = isHigh ? demoIndexHigh++ : demoIndexLow++;
    const res = await fetch(`/api/demo-data/${riskType}?mode=${state.mode}&index=${currentIndex}`);
    if (!res.ok) throw new Error("Failed to fetch demo data.");
    const data = await res.json();

    const pidInput = document.getElementById("patient-id-input");
    if (pidInput) pidInput.value = data.patient_id || (isHigh ? "DEMO-10842" : "DEMO-10195");
    state.patientId = pidInput?.value;
    state.activeDemoType = riskType;

    const demoBadge = document.getElementById("demo-indicator-badge");
    if (demoBadge) {
      demoBadge.style.display = "inline-block";
      demoBadge.textContent = `${isHigh ? '🚨 High-Risk' : '🟢 Low-Risk'} Case ${(data.case_index ?? 0) + 1}/${data.total_cases ?? 5}: ${data.case_name || ''}`;
    }


    populateVitalsGrid(data.vitals || data.observations || []);
    resetPredictionState();
    showToast(`Loaded Case #${(data.case_index ?? 0) + 1} (${data.patient_id}): ${data.case_name || ''}`, "success");
  } catch (err) {
    showToast(`Demo Data Error: ${err.message}`, "error");
  }
}


// Handle Patient Analysis Execution
async function handleRunPrediction() {
  const numRows = state.mode === '6h' ? 6 : 12;
  const timeLabels = state.mode === '6h' ? TIME_LABELS_6H : TIME_LABELS_12H;
  const pidInput = document.getElementById("patient-id-input");
  state.patientId = pidInput?.value?.trim() || null;

  // Validate format
  const rowsToSend = [];
  for (let r = 0; r < numRows; r++) {
    const rowObj = {};
    for (const v of VITAL_SIGNS) {
      const val = state.observations[r]?.[v];
      rowObj[v] = (val !== null && val !== undefined && !isNaN(val)) ? parseFloat(val) : null;
    }
    rowsToSend.push(rowObj);
  }

  // Multi-Stage Progress State Animation
  const progressContainer = document.getElementById("inference-progress-container");
  const progressBar = document.getElementById("inference-progress-bar");
  const stepIndicator = document.getElementById("progress-step-indicator");
  const btnRun = document.getElementById("btn-run-prediction");

  if (progressContainer) progressContainer.style.display = "block";
  if (btnRun) {
    btnRun.disabled = true;
    btnRun.classList.add("loading");
  }

  const setProgressStage = (stageNum, pct, title) => {
    if (progressBar) progressBar.style.width = `${pct}%`;
    if (stepIndicator) stepIndicator.textContent = `Stage ${stageNum} of 6: ${title}`;
    for (let i = 1; i <= 6; i++) {
      const el = document.getElementById(`stage-${i}`);
      if (el) {
        el.classList.toggle("active", i === stageNum);
        el.classList.toggle("completed", i < stageNum);
      }
    }
  };

  try {
    setProgressStage(1, 16, "Validating Observations");
    await new Promise(res => setTimeout(res, 120));

    setProgressStage(2, 33, "Preparing Temporal Features");
    await new Promise(res => setTimeout(res, 120));

    setProgressStage(3, 50, `Building ${numRows * 7}-Node Graph`);
    await new Promise(res => setTimeout(res, 120));

    setProgressStage(4, 68, "Running X-VitalGNN Message Passing");

    const payload = {
      model: state.mode,
      patient_id: state.patientId,
      vitals: rowsToSend,
      explain: true
    };

    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.error || `Prediction failed with status ${res.status}`);
    }

    setProgressStage(5, 84, "Applying Probability Calibration");
    await new Promise(res => setTimeout(res, 100));

    const result = await res.json();
    state.currentResult = result;

    setProgressStage(6, 100, "Generating Integrated Gradients Explanation");
    await new Promise(res => setTimeout(res, 150));

    // Render Full Results
    renderPredictionResult(result);
    renderExplainability(result);
    renderCharts(state.observations, timeLabels);

    document.getElementById("btn-export-report")?.style.setProperty("display", "inline-flex");
    showToast("Patient analysis complete.", "success");

  } catch (err) {
    showToast(err.message, "error");
  } finally {
    if (progressContainer) progressContainer.style.display = "none";
    if (btnRun) {
      btnRun.disabled = false;
      btnRun.classList.remove("loading");
    }
  }
}

// Render Prediction Result Section
function renderPredictionResult(data) {
  const cardPlaceholder = document.getElementById("prediction-placeholder");
  const cardActive = document.getElementById("prediction-active-result");
  if (cardPlaceholder) cardPlaceholder.style.display = "none";
  if (cardActive) cardActive.style.display = "block";

  const pred = data.prediction || {};
  const calProb = pred.calibrated_probability !== undefined ? pred.calibrated_probability : (pred.risk_probability || 0.0);
  const rawProb = pred.raw_probability !== undefined ? pred.raw_probability : calProb;
  const calPercent = (calProb * 100.0).toFixed(2);
  const rawPercent = (rawProb * 100.0).toFixed(2);
  const calThreshold = pred.calibrated_threshold || (state.mode === '6h' ? 0.01 : 0.02);
  const rawThreshold = pred.raw_threshold || (state.mode === '6h' ? 0.30 : 0.36);
  const isHighRisk = pred.status === "HIGH RISK" || (calProb >= calThreshold);

  // Percentage & Status
  const elRiskPct = document.getElementById("res-risk-percentage");
  if (elRiskPct) {
    elRiskPct.textContent = `${calPercent}%`;
    elRiskPct.style.color = isHighRisk ? "var(--accent-red)" : "var(--accent-green)";
  }

  const elStatusBadge = document.getElementById("res-status-badge");
  if (elStatusBadge) {
    elStatusBadge.textContent = isHighRisk ? "HIGH RISK" : "LOW RISK";
    elStatusBadge.className = isHighRisk ? "status-badge status-high" : "status-badge status-low";
  }

  // Progress Bar
  const elRiskBar = document.getElementById("res-risk-bar");
  if (elRiskBar) {
    const barWidth = Math.min(100, Math.max(0, calProb * 100.0 * 5.0)); // Scale for visual clarity around 1-2%
    elRiskBar.style.width = `${Math.max(5, barWidth)}%`;
    elRiskBar.style.background = isHighRisk 
      ? "linear-gradient(90deg, #f59e0b, #ef4444)" 
      : "linear-gradient(90deg, #3b82f6, #10b981)";
  }

  // What this means
  const elInterp = document.getElementById("res-interpretation-text");
  if (elInterp) {
    if (isHighRisk) {
      elInterp.textContent = `The model detected a higher predicted risk pattern within the supplied ${state.mode === '6h' ? 'six-hour' : 'twelve-hour'} trajectory and crossed the locked decision threshold (${(calThreshold*100).toFixed(2)}%). Early sepsis evaluation is recommended.`;
    } else {
      elInterp.textContent = `The model did not cross the locked decision threshold (${(calThreshold*100).toFixed(2)}%) for the supplied ${state.mode === '6h' ? 'six-hour' : 'twelve-hour'} trajectory. Routine physiological monitoring indicated.`;
    }
  }

  // Probability Breakdown
  const elCalProb = document.getElementById("res-cal-prob");
  if (elCalProb) elCalProb.textContent = `${calPercent}%`;
  const elCalSub = document.getElementById("res-cal-threshold-sub");
  if (elCalSub) elCalSub.textContent = `Cutoff: ${(calThreshold*100).toFixed(2)}%`;

  const elRawProb = document.getElementById("res-raw-prob");
  if (elRawProb) elRawProb.textContent = `${rawPercent}%`;
  const elRawSub = document.getElementById("res-raw-threshold-sub");
  if (elRawSub) elRawSub.textContent = `Raw Cutoff: ${(rawThreshold*100).toFixed(1)}%`;
}

// Render Explainability Section
function renderExplainability(data) {
  const expPlaceholder = document.getElementById("explainability-placeholder");
  const expActive = document.getElementById("explainability-active-container");
  if (expPlaceholder) expPlaceholder.style.display = "none";
  if (expActive) expActive.style.display = "block";

  const exp = data.explainability || {};
  const numRows = state.mode === '6h' ? 6 : 12;
  const timeLabels = state.mode === '6h' ? TIME_LABELS_6H : TIME_LABELS_12H;

  // 1. Natural Language Summary
  const elNatLang = document.getElementById("exp-natural-language");
  if (elNatLang) {
    elNatLang.textContent = exp.natural_language_explanation || "Explainability successfully generated using 20-step Integrated Gradients.";
  }

  const elFlowGraph = document.getElementById("flow-graph-dim");
  if (elFlowGraph) elFlowGraph.textContent = `${numRows * 7}-Node Graph`;

  const elFlowPred = document.getElementById("flow-pred-val");
  if (elFlowPred) elFlowPred.textContent = `${(data.prediction?.calibrated_percentage || 0)}% Risk`;

  // 2. Top Contributing Vital Signs Bars
  const vitalsBarsContainer = document.getElementById("vitals-contrib-bars");
  if (vitalsBarsContainer) {
    vitalsBarsContainer.innerHTML = "";
    const vitalsAttr = exp.vital_attribution || {};
    const sortedVitals = Object.entries(vitalsAttr).sort((a, b) => b[1] - a[1]);
    const maxVitalVal = sortedVitals[0]?.[1] || 1.0;

    sortedVitals.forEach(([vital, val]) => {
      const pct = maxVitalVal > 0 ? (val / maxVitalVal) * 100.0 : 0;
      const row = document.createElement("div");
      row.style.display = "flex";
      row.style.alignItems = "center";
      row.style.gap = "0.75rem";
      row.style.fontSize = "0.8rem";

      row.innerHTML = `
        <span style="width: 45px; font-weight: 600; color: #fff;">${vital}</span>
        <div style="flex: 1; height: 8px; background: rgba(255, 255, 255, 0.08); border-radius: 4px; overflow: hidden;">
          <div style="height: 100%; width: ${Math.max(4, pct)}%; background: var(--accent-cyan); border-radius: 4px;"></div>
        </div>
        <span style="width: 50px; text-align: right; color: var(--text-muted); font-size: 0.75rem;">${(val * 100).toFixed(1)}%</span>
      `;
      vitalsBarsContainer.appendChild(row);
    });
  }

  // 3. Temporal Attribution Bars
  const temporalBarsContainer = document.getElementById("temporal-contrib-bars");
  if (temporalBarsContainer) {
    temporalBarsContainer.innerHTML = "";
    const tempAttr = exp.temporal_attribution || {};
    const maxTempVal = Math.max(...Object.values(tempAttr), 0.001);

    timeLabels.forEach(tLabel => {
      const val = tempAttr[tLabel] || 0.0;
      const pct = (val / maxTempVal) * 100.0;
      const row = document.createElement("div");
      row.style.display = "flex";
      row.style.alignItems = "center";
      row.style.gap = "0.75rem";
      row.style.fontSize = "0.8rem";

      row.innerHTML = `
        <span style="width: 45px; font-weight: 600; color: #fff;">${tLabel}</span>
        <div style="flex: 1; height: 8px; background: rgba(255, 255, 255, 0.08); border-radius: 4px; overflow: hidden;">
          <div style="height: 100%; width: ${Math.max(4, pct)}%; background: var(--accent-blue); border-radius: 4px;"></div>
        </div>
        <span style="width: 50px; text-align: right; color: var(--text-muted); font-size: 0.75rem;">${(val * 100).toFixed(1)}%</span>
      `;
      temporalBarsContainer.appendChild(row);
    });
  }

  // 4. Spatio-Temporal Attribution Heatmap (Vital x Time)
  renderHeatmap(exp.node_attribution_matrix || [], timeLabels);

  // 5. Top Influential Observations
  const topNodesTbody = document.getElementById("top-nodes-tbody");
  if (topNodesTbody) {
    topNodesTbody.innerHTML = "";
    const topNodes = exp.top_nodes || [];
    topNodes.slice(0, 5).forEach((node, idx) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td style="font-weight: 700; color: var(--accent-cyan);">#${idx + 1}</td>
        <td style="font-weight: 600; color: #fff;">${node['Vital Sign']} @ ${node['Time']}</td>
        <td><span style="font-size: 0.75rem; background: var(--bg-primary); padding: 0.15rem 0.4rem; border-radius: 3px;">${node['Vital Sign']}</span></td>
        <td style="color: var(--accent-yellow); font-weight: 600;">${node['Node Importance']}</td>
      `;
      topNodesTbody.appendChild(tr);
    });
  }

  // 6. 11 Feature Contributions
  const featBarsContainer = document.getElementById("feature-contrib-bars");
  if (featBarsContainer) {
    featBarsContainer.innerHTML = "";
    const featImp = exp.feature_attribution || {};
    const sortedFeats = Object.entries(featImp).sort((a, b) => b[1] - a[1]);
    const maxFeatVal = sortedFeats[0]?.[1] || 1.0;

    sortedFeats.slice(0, 7).forEach(([fName, val]) => {
      const pct = (val / maxFeatVal) * 100.0;
      const isDynamic = !fName.startsWith("Vital Identity");
      const row = document.createElement("div");
      row.style.display = "flex";
      row.style.alignItems = "center";
      row.style.gap = "0.75rem";
      row.style.fontSize = "0.75rem";

      row.innerHTML = `
        <span style="width: 140px; color: ${isDynamic ? '#fff' : 'var(--text-dim)'}; font-weight: ${isDynamic ? '600' : '400'}; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;" title="${fName}">${fName}</span>
        <div style="flex: 1; height: 6px; background: rgba(255, 255, 255, 0.08); border-radius: 3px; overflow: hidden;">
          <div style="height: 100%; width: ${Math.max(4, pct)}%; background: ${isDynamic ? 'var(--accent-purple)' : '#4b5563'}; border-radius: 3px;"></div>
        </div>
        <span style="width: 45px; text-align: right; color: var(--text-muted); font-size: 0.7rem;">${(val * 100).toFixed(1)}%</span>
      `;
      featBarsContainer.appendChild(row);
    });
  }

  // 7. Missingness Representation
  const elExpObs = document.getElementById("exp-obs-count");
  if (elExpObs) elExpObs.textContent = String(data.input_summary?.observed_measurements ?? "--");
  const elExpMiss = document.getElementById("exp-missing-count");
  if (elExpMiss) elExpMiss.textContent = String(data.input_summary?.missing_measurements ?? "--");
  const elExpTotal = document.getElementById("exp-total-count");
  if (elExpTotal) elExpTotal.textContent = String(data.input_summary?.total_measurements ?? "--");
  const elExpTotal2 = document.getElementById("exp-total-count-2");
  if (elExpTotal2) elExpTotal2.textContent = String(data.input_summary?.total_measurements ?? "--");
  const elExpMissImp = document.getElementById("exp-missing-imp");
  if (elExpMissImp) elExpMissImp.textContent = `${((exp.missingness_contribution || 0.0) * 100).toFixed(1)}% Relative Weight`;

  // 8. Graph Canvas Lattice
  renderGraphCanvas(exp.node_importance || [], timeLabels);
}

// Render Heatmap Matrix (7 Vitals x N Hours)
function renderHeatmap(matrix, timeLabels) {
  const table = document.getElementById("heatmap-table");
  if (!table) return;
  table.innerHTML = "";

  const numRows = timeLabels.length;
  // Matrix is shape (numRows, 7)
  let maxVal = 0.001;
  if (Array.isArray(matrix)) {
    matrix.forEach(row => {
      if (Array.isArray(row)) {
        row.forEach(v => { if (v > maxVal) maxVal = v; });
      }
    });
  }

  // Header Row
  const thead = document.createElement("thead");
  const trHead = document.createElement("tr");
  const thCorner = document.createElement("th");
  thCorner.textContent = "Vital";
  trHead.appendChild(thCorner);

  timeLabels.forEach(tLabel => {
    const th = document.createElement("th");
    th.style.textAlign = "center";
    th.textContent = tLabel;
    trHead.appendChild(th);
  });
  thead.appendChild(trHead);
  table.appendChild(thead);

  // Body Rows (7 Vitals)
  const tbody = document.createElement("tbody");
  VITAL_SIGNS.forEach((vital, vIdx) => {
    const tr = document.createElement("tr");
    const tdVital = document.createElement("td");
    tdVital.style.fontWeight = "700";
    tdVital.style.color = "#fff";
    tdVital.textContent = vital;
    tr.appendChild(tdVital);

    timeLabels.forEach((tLabel, tIdx) => {
      const td = document.createElement("td");
      td.style.textAlign = "center";
      td.style.padding = "0.5rem 0.25rem";
      td.style.fontSize = "0.75rem";
      td.style.cursor = "pointer";

      const val = matrix[tIdx]?.[vIdx] || 0.0;
      const norm = maxVal > 0 ? Math.min(1.0, val / maxVal) : 0.0;
      const rawVal = state.observations[tIdx]?.[vital];
      const isMissing = rawVal === null || rawVal === undefined || isNaN(rawVal);

      // Color interpolation from dark navy to blue to red
      if (norm < 0.5) {
        const factor = norm * 2;
        td.style.backgroundColor = `rgba(59, 130, 246, ${0.15 + factor * 0.4})`;
      } else {
        const factor = (norm - 0.5) * 2;
        td.style.backgroundColor = `rgba(239, 68, 68, ${0.35 + factor * 0.55})`;
      }

      td.innerHTML = `<strong>${(val * 100).toFixed(1)}%</strong>`;
      td.title = `${vital} at ${tLabel}\nObservation: ${isMissing ? 'Missing (NaN)' : rawVal}\nAttribution: ${(val * 100).toFixed(2)}%\nStatus: ${isMissing ? 'Missingness Imputed' : 'Observed'}`;
      tr.appendChild(td);
    });

    tbody.appendChild(tr);
  });

  table.appendChild(tbody);
}

// Render Graph Canvas (Interactive Spatio-Temporal Lattice)
function renderGraphCanvas(nodeImportances, timeLabels) {
  const canvas = document.getElementById("graph-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const width = (canvas.width = canvas.parentElement.clientWidth);
  const height = (canvas.height = canvas.parentElement.clientHeight);

  ctx.clearRect(0, 0, width, height);

  const numT = timeLabels.length;
  const numV = VITAL_SIGNS.length;
  const paddingX = 45;
  const paddingY = 30;
  const stepX = (width - paddingX * 2) / (numT - 1);
  const stepY = (height - paddingY * 2) / (numV - 1);

  state.graphNodes = [];
  state.graphEdges = [];

  // 1. Compute Node Coordinates
  for (let t = 0; t < numT; t++) {
    for (let v = 0; v < numV; v++) {
      const idx = t * numV + v;
      const x = paddingX + t * stepX;
      const y = paddingY + v * stepY;
      const rawVal = state.observations[t]?.[VITAL_SIGNS[v]];
      const isMissing = rawVal === null || rawVal === undefined || isNaN(rawVal);
      const attr = nodeImportances[idx] || 0.0;

      state.graphNodes.push({
        idx, t, v, x, y,
        time: timeLabels[t],
        vital: VITAL_SIGNS[v],
        value: rawVal,
        isMissing,
        attr,
        radius: Math.max(4, Math.min(12, 4 + attr * 80.0))
      });
    }
  }

  // 2. Draw Edges
  // Temporal Edges (blue horizontal lines)
  ctx.lineWidth = 1.2;
  ctx.strokeStyle = "rgba(59, 130, 246, 0.4)";
  for (let v = 0; v < numV; v++) {
    for (let t = 0; t < numT - 1; t++) {
      const u = state.graphNodes[t * numV + v];
      const w = state.graphNodes[(t + 1) * numV + v];
      ctx.beginPath();
      ctx.moveTo(u.x, u.y);
      ctx.lineTo(w.x, w.y);
      ctx.stroke();
    }
  }

  // Cross-Vital Edges (purple vertical/relational lines)
  ctx.lineWidth = 0.8;
  ctx.strokeStyle = "rgba(139, 92, 246, 0.25)";
  for (let t = 0; t < numT; t++) {
    for (let v1 = 0; v1 < numV; v1++) {
      for (let v2 = v1 + 1; v2 < numV; v2++) {
        const u = state.graphNodes[t * numV + v1];
        const w = state.graphNodes[t * numV + v2];
        ctx.beginPath();
        ctx.moveTo(u.x, u.y);
        ctx.lineTo(w.x, w.y);
        ctx.stroke();
      }
    }
  }

  // 3. Draw Nodes
  state.graphNodes.forEach(node => {
    ctx.beginPath();
    ctx.arc(node.x, node.y, node.radius, 0, Math.PI * 2);

    if (node.isMissing) {
      ctx.fillStyle = "rgba(245, 158, 11, 0.85)"; // Amber for missing
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1;
    } else {
      ctx.fillStyle = node.attr > 0.03 ? "rgba(239, 68, 68, 0.95)" : "rgba(6, 182, 212, 0.85)";
      ctx.strokeStyle = "#1e293b";
      ctx.lineWidth = 1;
    }

    ctx.fill();
    ctx.stroke();
  });
}

// Graph Canvas Mouse Hover Tooltip Listener
function initGraphCanvasListener() {
  const canvas = document.getElementById("graph-canvas");
  const tooltip = document.getElementById("graph-tooltip");
  if (!canvas || !tooltip) return;

  canvas.addEventListener("mousemove", (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    let hoveredNode = null;
    for (const node of state.graphNodes) {
      const dist = Math.hypot(node.x - mx, node.y - my);
      if (dist <= node.radius + 4) {
        hoveredNode = node;
        break;
      }
    }

    if (hoveredNode) {
      tooltip.style.display = "block";
      tooltip.style.left = `${hoveredNode.x + 12}px`;
      tooltip.style.top = `${hoveredNode.y - 12}px`;
      tooltip.innerHTML = `
        <strong>${hoveredNode.vital} @ ${hoveredNode.time}</strong><br>
        Value: ${hoveredNode.isMissing ? 'Missing (NaN)' : hoveredNode.value}<br>
        Attribution: ${(hoveredNode.attr * 100).toFixed(2)}%<br>
        Status: ${hoveredNode.isMissing ? 'Imputed via Preprocessing' : 'Observed'}
      `;
    } else {
      tooltip.style.display = "none";
    }
  });

  canvas.addEventListener("mouseleave", () => {
    tooltip.style.display = "none";
  });
}

// Render Longitudinal Vital Trends (Chart.js)
function renderCharts(observations, timeLabels) {
  const chartConfigs = [
    { id: "chart-hr", vital: "HR", label: "Heart Rate (bpm)", color: "#ef4444", min: 40, max: 150 },
    { id: "chart-o2", vital: "O2Sat", label: "O2Sat (%)", color: "#06b6d4", min: 80, max: 100 },
    { id: "chart-temp", vital: "Temp", label: "Temperature (°C)", color: "#f59e0b", min: 35, max: 40 },
    { id: "chart-bp", vitals: ["SBP", "MAP", "DBP"], label: "Blood Pressures", colors: ["#3b82f6", "#10b981", "#8b5cf6"], min: 40, max: 180 },
    { id: "chart-resp", vital: "Resp", label: "Respiration Rate (/min)", color: "#10b981", min: 10, max: 40 }
  ];

  chartConfigs.forEach(cfg => {
    const canvas = document.getElementById(cfg.id);
    if (!canvas) return;

    if (state.charts[cfg.id]) {
      state.charts[cfg.id].destroy();
    }

    let datasets = [];
    if (cfg.vitals) {
      datasets = cfg.vitals.map((v, i) => ({
        label: v,
        data: observations.map(row => (row[v] !== null && row[v] !== undefined) ? row[v] : null),
        borderColor: cfg.colors[i],
        backgroundColor: cfg.colors[i],
        borderWidth: 2,
        tension: 0.25,
        spanGaps: false,
        pointRadius: 4,
        pointHoverRadius: 6
      }));
    } else {
      datasets = [{
        label: cfg.label,
        data: observations.map(row => (row[cfg.vital] !== null && row[cfg.vital] !== undefined) ? row[cfg.vital] : null),
        borderColor: cfg.color,
        backgroundColor: cfg.color,
        borderWidth: 2,
        tension: 0.25,
        spanGaps: false,
        pointRadius: 4,
        pointHoverRadius: 6
      }];
    }

    state.charts[cfg.id] = new Chart(canvas, {
      type: "line",
      data: {
        labels: timeLabels,
        datasets: datasets
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            display: Boolean(cfg.vitals),
            labels: { color: "#9ca3af", font: { size: 10 } }
          },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.dataset.label}: ${ctx.raw !== null ? ctx.raw : 'Missing'}`
            }
          }
        },
        scales: {
          x: {
            grid: { color: "rgba(255, 255, 255, 0.05)" },
            ticks: { color: "#9ca3af", font: { size: 10 } }
          },
          y: {
            min: cfg.min,
            max: cfg.max,
            grid: { color: "rgba(255, 255, 255, 0.05)" },
            ticks: { color: "#9ca3af", font: { size: 10 } }
          }
        }
      }
    });
  });
}

// Clear / Reset Dashboard
function handleClearTable() {
  const numRows = state.mode === '6h' ? 6 : 12;
  const timeLabels = state.mode === '6h' ? TIME_LABELS_6H : TIME_LABELS_12H;

  state.observations = Array(numRows).fill(null).map(() => ({
    HR: null, O2Sat: null, Temp: null, SBP: null, MAP: null, DBP: null, Resp: null
  }));
  state.patientId = null;
  state.activeDemoType = null;

  const pidInput = document.getElementById("patient-id-input");

  if (pidInput) pidInput.value = "";

  const demoBadge = document.getElementById("demo-indicator-badge");
  if (demoBadge) demoBadge.style.display = "none";

  resetPredictionState();
  renderVitalsTable(timeLabels);
  updateDataCounters();
  renderCharts(state.observations, timeLabels);

  showToast("Input table and results cleared.", "info");
}

// CSV Upload Handler
async function handleCSVUpload(e) {
  const file = e.target.files?.[0];
  if (!file) return;

  const formData = new FormData();
  formData.append("file", file);

  try {
    showToast(`Uploading ${file.name}...`, "info");
    const res = await fetch("/api/upload-csv", { method: "POST", body: formData });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error || `Upload failed with status ${res.status}`);
    }

    const data = await res.json();
    if (data.mode && data.mode !== state.mode) {
      initMode(data.mode);
    }

    if (data.patient_id) {
      const pidInput = document.getElementById("patient-id-input");
      if (pidInput) pidInput.value = data.patient_id;
      state.patientId = data.patient_id;
    }

    populateVitalsGrid(data.vitals || data.observations || []);
    showToast(`Loaded ${data.vitals?.length || 0} observations from CSV.`, "success");
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    e.target.value = "";
  }
}

// Export Complete JSON Research Report
function handleExportReport() {
  if (!state.currentResult) {
    showToast("No analysis available to export. Run a prediction first.", "warning");
    return;
  }

  const exportData = {
    report_title: "X-VitalGNN Clinical Decision Support Analysis Report",
    generated_at: new Date().toISOString(),
    model_mode: state.mode,
    patient_id: state.patientId,
    model_metadata: state.currentResult.model,
    prediction_summary: state.currentResult.prediction,
    input_observations: state.observations,
    input_data_quality: state.currentResult.input_summary,
    explainability_attributions: state.currentResult.explainability,
    clinical_disclaimer: (
      "X-VitalGNN is an experimental research and decision-support prototype. " +
      "Model predictions and attributions do not constitute a medical diagnosis and should not replace professional clinical judgment. " +
      "Attribution reflects representation sensitivity rather than physiological causation."
    )
  };

  const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `xvitalgnn_report_${state.mode}_${state.patientId || 'anonymous'}_${Date.now()}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);

  showToast("Analysis report exported successfully.", "success");
}

// Toast Notifications
function showToast(message, type = "info") {
  const container = document.getElementById("toast-container");
  if (!container) return;

  const toast = document.createElement("div");
  toast.style.padding = "0.75rem 1.25rem";
  toast.style.marginBottom = "0.5rem";
  toast.style.borderRadius = "6px";
  toast.style.fontSize = "0.85rem";
  toast.style.fontWeight = "600";
  toast.style.boxShadow = "0 4px 14px rgba(0,0,0,0.4)";
  toast.style.transition = "all 0.3s ease";
  toast.style.display = "flex";
  toast.style.alignItems = "center";
  toast.style.gap = "0.5rem";

  if (type === "success") {
    toast.style.background = "rgba(16, 185, 129, 0.95)";
    toast.style.color = "#fff";
    toast.innerHTML = `<span>✓</span> <span>${message}</span>`;
  } else if (type === "error") {
    toast.style.background = "rgba(239, 68, 68, 0.95)";
    toast.style.color = "#fff";
    toast.innerHTML = `<span>⚠️</span> <span>${message}</span>`;
  } else if (type === "warning") {
    toast.style.background = "rgba(245, 158, 11, 0.95)";
    toast.style.color = "#000";
    toast.innerHTML = `<span>⚡</span> <span>${message}</span>`;
  } else {
    toast.style.background = "rgba(59, 130, 246, 0.95)";
    toast.style.color = "#fff";
    toast.innerHTML = `<span>ℹ</span> <span>${message}</span>`;
  }

  container.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transform = "translateY(-10px)";
    setTimeout(() => toast.remove(), 300);
  }, 4000);
}
