/** GRAB single-keystroke audit snapshot exporter (JSON, CSV, Canvas PNG, Standalone SVG). */

import { getRollingCanvas } from "./charts/rolling.js";
import { getLastLogLogSvg } from "./inspector.js";
import { getFilteredSortedRows } from "./screener.js";
import { setState, state } from "./state.js";

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function downloadSvg(svgEl, filename) {
  const clone = svgEl.cloneNode(true);
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  const xml = new XMLSerializer().serializeToString(clone);
  downloadBlob(new Blob([xml], { type: "image/svg+xml;charset=utf-8" }), filename);
}

export function grabSnapshot({ mapLeftSvg = null, mapRightSvg = null } = {}) {
  const meta = state.results ? state.results.meta : null;
  const scanId = meta ? meta.scan_id : "noscan";
  const barDate =
    state.results && state.results.rows && state.results.rows[0]
      ? Object.values(state.results.rows[0].tf)[0]?.bar_date || "nodate"
      : "nodate";

  if (state.tab === "map") {
    let exported = 0;
    if (mapLeftSvg) {
      downloadSvg(mapLeftSvg, `bhr_treemap_${scanId}_${barDate}.svg`);
      exported += 1;
    }
    if (mapRightSvg) {
      downloadSvg(mapRightSvg, `bhr_${state.mapRightMode}_${scanId}_${barDate}.svg`);
      exported += 1;
    }
    setState({ statusMsg: `GRAB exported ${exported} standalone SVG(s)` }, "status");
    return;
  }

  // EQS or Transitions: export filtered JSON + Inspector canvas PNG + log-log SVG
  const rows = getFilteredSortedRows();
  const payload = {
    meta,
    exported_at: new Date().toISOString(),
    filter: {
      activeOnly: state.activeOnly,
      sector: state.sectorFilter,
      agreeOnly: state.agreeOnly,
      hideDq: state.hideDq,
    },
    rows,
  };
  downloadBlob(
    new Blob([JSON.stringify(payload, null, 2)], { type: "application/json;charset=utf-8" }),
    `bhr_${state.tab}_${scanId}_${barDate}.json`
  );

  const canvas = getRollingCanvas();
  if (canvas && state.selectedSymbol) {
    canvas.toBlob((blob) => {
      if (blob) {
        downloadBlob(blob, `bhr_rolling_${state.selectedSymbol}_${state.inspectorTf}_${barDate}.png`);
      }
    }, "image/png");
  }

  const logSvg = getLastLogLogSvg();
  if (logSvg && state.selectedSymbol) {
    downloadSvg(logSvg, `bhr_loglog_${state.selectedSymbol}_${state.inspectorTf}_${barDate}.svg`);
  }

  setState({ statusMsg: `GRAB snapshot saved (${rows.length} rows JSON + active charts)` }, "status");
}
