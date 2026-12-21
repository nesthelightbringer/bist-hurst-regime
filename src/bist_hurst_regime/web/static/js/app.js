/** Main Obsidian Desk controller wiring API, state, views, debounced Inspector, and scan polling. */

import {
  cancelScanJob,
  fetchHistory,
  fetchResults,
  fetchScanJob,
  fetchTicker,
  fetchUniverse,
  startScanJob,
} from "./api.js";
import { renderForestPlot } from "./charts/forest.js";
import { renderSectorTreemap } from "./charts/treemap.js";
import { renderVolcanoPlot } from "./charts/volcano.js";
import { renderCmdbar } from "./cmdbar.js";
import { clear, h } from "./dom.js";
import { grabSnapshot } from "./grab.js";
import { renderInspector, resizeInspectorCharts } from "./inspector.js";
import { bindKeyboard, renderHelpModal } from "./keys.js";
import { getFilteredSortedRows, renderScreener } from "./screener.js";
import { initSplitter } from "./splitter.js";
import { setState, state, subscribe } from "./state.js";
import { renderTopbar } from "./topbar.js";
import { renderTransitionsTab } from "./transitions.js";

const topbarEl = document.getElementById("topbar");
const cmdbarEl = document.getElementById("cmdbar-wrap");
const viewEqsEl = document.getElementById("view-eqs");
const eqsLeftEl = document.getElementById("eqs-left");
const eqsGutterEl = document.getElementById("eqs-gutter");
const eqsRightEl = document.getElementById("eqs-right");
const viewMapEl = document.getElementById("view-map");
const viewTransEl = document.getElementById("view-transitions");
const statusbarEl = document.getElementById("statusbar");
const helpModalEl = document.getElementById("help-modal");

let inspectorDebounceTimer = null;
let inspectorAbort = null;
let jobPollTimer = null;
let mapLeftSvg = null;
let mapRightSvg = null;

function renderStatusbar() {
  clear(statusbarEl);
  const meta = state.results ? state.results.meta : null;
  const uni = state.universe;
  const uniText =
    uni && uni.as_of
      ? `universe=${uni.as_of} (${uni.source_origin || "packaged"})`
      : null;
  const leftText = state.statusMsg;
  const parts = [];
  if (meta) {
    parts.push(`scan=${meta.scan_id}`);
    parts.push(uniText || `as_of=${meta.universe_as_of}`);
    parts.push(`fdr_q=${meta.fdr_q}`);
  } else {
    parts.push("bist-hurst-regime");
    if (uniText) parts.push(uniText);
    parts.push("Local 127.0.0.1");
  }
  parts.push("Observer-only (not SPK advice)");
  statusbarEl.appendChild(h("span", null, leftText));
  statusbarEl.appendChild(h("span", null, parts.join(" · ")));
}

function renderMapTab() {
  clear(viewMapEl);
  mapLeftSvg = null;
  mapRightSvg = null;

  const btnD = h("button", { class: `btn ${state.mapTf === "D" ? "btn-active" : ""}` }, "D");
  btnD.addEventListener("click", () => setState({ mapTf: "D" }, "map"));
  const btnW = h("button", { class: `btn ${state.mapTf === "W" ? "btn-active" : ""}` }, "W");
  btnW.addEventListener("click", () => setState({ mapTf: "W" }, "map"));

  const btnVol = h("button", { class: `btn ${state.mapRightMode === "volcano" ? "btn-active" : ""}` }, "VOLCANO");
  btnVol.addEventListener("click", () => setState({ mapRightMode: "volcano" }, "map"));
  const btnFor = h("button", { class: `btn ${state.mapRightMode === "forest" ? "btn-active" : ""}` }, "TOP-25 FOREST");
  btnFor.addEventListener("click", () => setState({ mapRightMode: "forest" }, "map"));

  const btnY = h(
    "button",
    { class: "btn", title: "Toggle Volcano Y-axis (Y)" },
    state.volcanoYMode === "z" ? "Y: |z| [Y]" : "Y: -log10(p) [Y]"
  );
  btnY.addEventListener("click", () =>
    setState({ volcanoYMode: state.volcanoYMode === "z" ? "neglogp" : "z" }, "map")
  );

  const toolbar = h(
    "div",
    { class: "pane-toolbar" },
    h("span", { class: "pane-title" }, "MAP · BIST100 REGIME TOPOLOGY"),
    btnD,
    btnW,
    h("span", { class: "vsep" }),
    btnVol,
    btnFor,
    state.mapRightMode === "volcano" ? btnY : null
  );
  viewMapEl.appendChild(toolbar);

  const leftStage = h("div", { class: "svg-stage" });
  const rightStage = h("div", { class: "svg-stage" });
  const grid = h(
    "div",
    { class: "map-grid" },
    h("div", { class: "map-panel" }, leftStage),
    h("div", { class: "map-panel" }, rightStage)
  );
  viewMapEl.appendChild(grid);

  const rows = state.results ? state.results.rows : [];
  const meta = state.results ? state.results.meta : null;
  const pickFromMap = (sym) => {
    setState({ tab: "eqs", inspectorTf: state.mapTf }, "tab");
    selectSymbol(sym, state.mapTf);
  };

  requestAnimationFrame(() => {
    if (!viewMapEl.classList.contains("active")) return;
    mapLeftSvg = renderSectorTreemap(leftStage, rows, state.mapTf, { onSelectSymbol: pickFromMap });
    if (state.mapRightMode === "forest") {
      mapRightSvg = renderForestPlot(rightStage, rows, state.mapTf, { onSelectSymbol: pickFromMap });
    } else {
      mapRightSvg = renderVolcanoPlot(rightStage, rows, state.mapTf, meta, {
        yMode: state.volcanoYMode,
        onSelectSymbol: pickFromMap,
      });
    }
  });
}

function loadTickerDebounced(symbol, tfOverride = null) {
  if (tfOverride) {
    state.inspectorTf = tfOverride;
  }
  if (inspectorDebounceTimer) clearTimeout(inspectorDebounceTimer);
  if (inspectorAbort) {
    inspectorAbort.abort();
    inspectorAbort = null;
  }

  setState({ selectedSymbol: symbol, inspectorLoading: true, inspectorError: null }, "inspector");

  inspectorDebounceTimer = setTimeout(async () => {
    const ac = new AbortController();
    inspectorAbort = ac;
    const tfList = state.experimental ? "D,W,M,1H" : "D,W,M";
    try {
      const data = await fetchTicker(symbol, {
        tf: tfList,
        bars: 500,
        experimental: state.experimental,
        signal: ac.signal,
      });
      if (inspectorAbort !== ac) return;
      setState({ inspectorData: data, inspectorLoading: false, inspectorError: null }, "inspector");
    } catch (err) {
      if (err && err.name === "AbortError") return;
      setState(
        { inspectorLoading: false, inspectorError: err ? err.message : "Failed to load ticker" },
        "inspector"
      );
    }
  }, 150);
}

function selectSymbol(symbol, tfOverride = null) {
  loadTickerDebounced(symbol, tfOverride);
  // Highlight selected row in screener without full re-render delay
  renderScreener(eqsLeftEl, { onSelectSymbol: selectSymbol, onStartScan: triggerScan });
}

function selectInspectorTf(tf) {
  if (tf === state.inspectorTf) return;
  setState({ inspectorTf: tf }, "inspector");
  if (state.selectedSymbol && (!state.inspectorData || !state.inspectorData.timeframes[tf])) {
    loadTickerDebounced(state.selectedSymbol, tf);
  }
}

async function refreshData() {
  try {
    const [results, history] = await Promise.all([fetchResults("latest"), fetchHistory(50)]);
    const patch = { results, history };
    if (results && results.rows && results.rows.length > 0 && !state.selectedSymbol) {
      const sorted = results.rows
        .slice()
        .sort((a, b) => Math.abs((b.tf?.D?.z) || 0) - Math.abs((a.tf?.D?.z) || 0));
      patch.selectedSymbol = sorted[0].symbol;
    }
    setState(patch, "all");
    if (state.selectedSymbol) {
      loadTickerDebounced(state.selectedSymbol);
    }
    return results;
  } catch (err) {
    setState({ statusMsg: `Refresh failed: ${err.message}` }, "status");
    return null;
  }
}

function startJobPolling(jobId) {
  if (jobPollTimer) clearInterval(jobPollTimer);
  jobPollTimer = setInterval(async () => {
    try {
      const st = await fetchScanJob(jobId);
      setState({ activeJob: st }, "job");
      if (st.state === "done" || st.state === "failed" || st.state === "cancelled") {
        clearInterval(jobPollTimer);
        jobPollTimer = null;
        if (st.state === "done") {
          setState({ statusMsg: `Scan ${st.scan_id} complete (${st.elapsed_s}s)` }, "status");
          try {
            const uni = await fetchUniverse();
            setState({ universe: uni }, "all");
          } catch {
            // Preserve previously loaded universe if re-fetch fails
          }
          const results = await refreshData();
          const warns =
            results && results.meta && Array.isArray(results.meta.warnings)
              ? results.meta.warnings
              : [];
          if (warns.length > 0) {
            setState(
              { statusMsg: `Scan ${st.scan_id} complete (${st.elapsed_s}s) · ${warns.join(" · ")}` },
              "status"
            );
          }
        } else if (st.state === "failed") {
          setState({ statusMsg: `Scan failed: ${st.error || "unknown error"}` }, "status");
        } else if (st.state === "cancelled") {
          setState({ statusMsg: `Scan cancelled (${st.elapsed_s}s)` }, "status");
        }
      }
    } catch {
      clearInterval(jobPollTimer);
      jobPollTimer = null;
    }
  }, 600);
}

async function triggerScan(overrides = {}) {
  const body = {
    index: overrides.index || "XU100",
    sector: state.sectorFilter || null,
    timeframes: overrides.timeframes || ["D", "W"],
    null_mode: "wild",
    n_boot: 299,
    experimental: state.experimental,
  };
  try {
    const resp = await startScanJob(body);
    setState(
      {
        activeJob: {
          job_id: resp.job_id,
          state: "queued",
          done: 0,
          total: 0,
          phase: "queued",
          elapsed_s: 0,
        },
        statusMsg: `Scan started (job=${resp.job_id})`,
      },
      "job"
    );
    startJobPolling(resp.job_id);
  } catch (err) {
    if (err.status === 409 && err.payload && err.payload.detail && err.payload.detail.job_id) {
      startJobPolling(err.payload.detail.job_id);
    }
    setState({ statusMsg: `Scan error: ${err.message}` }, "status");
  }
}

async function handleCancelJob(jobId) {
  try {
    const st = await cancelScanJob(jobId);
    setState({ activeJob: st, statusMsg: `Cancel requested for job=${jobId}` }, "job");
  } catch (err) {
    setState({ statusMsg: `Cancel error: ${err.message}` }, "status");
  }
}

function handleGrab() {
  grabSnapshot({ mapLeftSvg, mapRightSvg });
}

function syncTabs() {
  viewEqsEl.classList.toggle("active", state.tab === "eqs");
  viewMapEl.classList.toggle("active", state.tab === "map");
  viewTransEl.classList.toggle("active", state.tab === "transitions");
}

function renderAll(topic) {
  syncTabs();

  if (topic === "all" || topic === "tab" || topic === "job" || topic === "help") {
    renderTopbar(topbarEl, { onStartScan: triggerScan, onGrab: handleGrab });
    renderCmdbar(cmdbarEl, {
      onSelectSymbol: selectSymbol,
      onStartScan: triggerScan,
      onCancelJob: handleCancelJob,
      onGrab: handleGrab,
    });
  }
  if (topic === "all" || topic === "screener" || topic === "tab") {
    renderScreener(eqsLeftEl, { onSelectSymbol: selectSymbol, onStartScan: triggerScan });
  }
  if (topic === "all" || topic === "inspector" || topic === "tab") {
    renderInspector(eqsRightEl, { onSelectTf: selectInspectorTf });
  }
  if ((topic === "all" || topic === "tab" || topic === "map") && state.tab === "map") {
    renderMapTab();
  }
  if ((topic === "all" || topic === "tab") && state.tab === "transitions") {
    renderTransitionsTab(viewTransEl, {
      onSelectSymbol: (sym, tf) => {
        setState({ tab: "eqs" }, "tab");
        selectSymbol(sym, tf);
      },
    });
  }
  if (topic === "all" || topic === "help") {
    renderHelpModal(helpModalEl);
  }
  renderStatusbar();
}

async function boot() {
  subscribe(renderAll);
  initSplitter(viewEqsEl, eqsGutterEl, resizeInspectorCharts);
  window.addEventListener("resize", () => {
    resizeInspectorCharts();
    if (state.tab === "map") renderMapTab();
  });
  bindKeyboard({
    onSelectSymbol: selectSymbol,
    onSelectTf: selectInspectorTf,
    onStartScan: triggerScan,
    onGrab: handleGrab,
  });

  try {
    const uni = await fetchUniverse();
    setState({ universe: uni }, "all");
  } catch (err) {
    setState({ statusMsg: `Universe load failed: ${err.message}` }, "status");
  }

  await refreshData();
  const visible = getFilteredSortedRows();
  if (visible.length > 0 && !state.selectedSymbol) {
    selectSymbol(visible[0].symbol);
  }
}

boot();
