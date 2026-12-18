/**
 * Vendored uPlot rolling H*(t) chart with ±1.96σ0 null band, Schmitt enter/exit rails,
 * bottom 6px regime ribbon, and transition ▲ markers.
 */

import uPlot from "../../vendor/uplot/uPlot.esm.js";
import { PALETTE, clear, h, regimeColor } from "../dom.js";

let activeChart = null;

export function destroyRollingChart() {
  if (activeChart) {
    activeChart.destroy();
    activeChart = null;
  }
}

export function getRollingCanvas() {
  if (!activeChart) return null;
  return activeChart.ctx ? activeChart.ctx.canvas : null;
}

export function renderRollingChart(containerEl, tfPayload, { showCiBand = true } = {}) {
  destroyRollingChart();
  clear(containerEl);

  const hist = tfPayload && tfPayload.history ? tfPayload.history : null;
  const bands = tfPayload && tfPayload.bands ? tfPayload.bands : null;
  const sig = tfPayload && tfPayload.signal ? tfPayload.signal : null;

  if (!hist || !hist.t || hist.t.length < 2) {
    const msg = sig
      ? `INSUFFICIENT · n=${sig.n} < window`
      : "INSUFFICIENT · no closed rolling history";
    containerEl.appendChild(h("div", { class: "empty-box" }, msg));
    return;
  }

  const n = hist.t.length;
  const sigma0 = bands && Number.isFinite(bands.sigma0) ? bands.sigma0 : 0.08;
  const zEnter = bands && Number.isFinite(bands.z_enter) ? bands.z_enter : 2.0;
  const zExit = bands && Number.isFinite(bands.z_exit) ? bands.z_exit : 1.0;
  const effFloor = bands && Number.isFinite(bands.effect_floor) ? bands.effect_floor : 0.05;

  const nullLo = 0.5 - 1.96 * sigma0;
  const nullHi = 0.5 + 1.96 * sigma0;
  const enterUp = 0.5 + Math.max(zEnter * sigma0, effFloor);
  const enterDn = 0.5 - Math.max(zEnter * sigma0, effFloor);
  const exitUp = 0.5 + zExit * sigma0;
  const exitDn = 0.5 - zExit * sigma0;

  const tArr = hist.t;
  const hArr = hist.h.map((v) => (v === null || !Number.isFinite(v) ? null : v));
  const loArr = new Array(n).fill(nullLo);
  const hiArr = new Array(n).fill(nullHi);
  const regArr = hist.reg || [];

  // Y range: default [0.20, 0.80], expand if data exceeds bounds
  let yMin = 0.20;
  let yMax = 0.80;
  for (const v of hArr) {
    if (v !== null) {
      if (v < yMin + 0.03) yMin = Math.floor((v - 0.05) * 20) / 20;
      if (v > yMax - 0.03) yMax = Math.ceil((v + 0.05) * 20) / 20;
    }
  }

  const width = Math.max(280, Math.floor(containerEl.clientWidth - 2));
  const height = 215;

  const drawOverlayHook = (u) => {
    const ctx = u.ctx;
    const { left, top, width: pW, height: pH } = u.bbox;
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, pW, pH);
    ctx.clip();

    const drawHLine = (yVal, color, dash, label, alignTop) => {
      const y = u.valToPos(yVal, "y", true);
      if (y < top || y > top + pH) return;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(left + pW, y);
      ctx.stroke();
      if (label) {
        ctx.setLineDash([]);
        ctx.fillStyle = color;
        ctx.font = "9px monospace";
        ctx.fillText(label, left + 4, alignTop ? y - 3 : y + 10);
      }
      ctx.restore();
    };

    // H=0.50 center hairline
    drawHLine(0.50, PALETTE.borderStrong, [], "0.50", true);
    // Dashed DFA enter rails
    drawHLine(enterUp, PALETTE.pers, [4, 3], "enter (DFA)", true);
    drawHLine(enterDn, PALETTE.anti, [4, 3], "enter (DFA)", false);
    // Dotted Schmitt exit rails
    drawHLine(exitUp, "rgba(229, 154, 43, 0.45)", [2, 3], null, true);
    drawHLine(exitDn, "rgba(56, 189, 248, 0.45)", [2, 3], null, false);

    // Bottom 6px Schmitt regime ribbon + vertical transition ticks
    const ribbonH = 6 * (window.devicePixelRatio || 1);
    const ribbonY = top + pH - ribbonH;
    for (let i = 0; i < regArr.length; i += 1) {
      const x0 = u.valToPos(tArr[i], "x", true);
      const x1 = i + 1 < tArr.length ? u.valToPos(tArr[i + 1], "x", true) : left + pW;
      ctx.fillStyle = regArr[i] === "NO_MEMORY" ? "#1C222B" : regimeColor(regArr[i]);
      ctx.fillRect(x0, ribbonY, Math.max(1, x1 - x0), ribbonH);

      if (i > 0 && regArr[i] !== regArr[i - 1]) {
        const col = regimeColor(regArr[i]);
        ctx.strokeStyle = col;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x0, top);
        ctx.lineTo(x0, ribbonY);
        ctx.stroke();

        // Transition ▲ marker above ribbon
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.moveTo(x0, ribbonY - 6);
        ctx.lineTo(x0 - 3.5, ribbonY - 1);
        ctx.lineTo(x0 + 3.5, ribbonY - 1);
        ctx.closePath();
        ctx.fill();
      }
    }

    ctx.restore();
  };

  const opts = {
    width,
    height,
    padding: [8, 8, 4, 4],
    cursor: { drag: { x: false, y: false } },
    legend: { show: true },
    scales: {
      x: { time: true },
      y: { auto: false, range: [yMin, yMax] },
    },
    axes: [
      {
        stroke: PALETTE.textMuted,
        grid: { stroke: "#161B22", width: 1 },
        ticks: { stroke: PALETTE.border, width: 1 },
        font: "10px monospace",
      },
      {
        stroke: PALETTE.textMuted,
        grid: { stroke: "#161B22", width: 1 },
        ticks: { stroke: PALETTE.border, width: 1 },
        font: "10px monospace",
        size: 40,
        values: (_u, vals) => vals.map((v) => v.toFixed(2)),
      },
    ],
    bands: showCiBand
      ? [{ series: [2, 3], fill: "rgba(92, 102, 117, 0.14)" }]
      : [],
    series: [
      { label: "Date" },
      {
        label: "H*(DFA)",
        stroke: PALETTE.textPrimary,
        width: 1.6,
        spanGaps: false,
        value: (_u, v) => (v === null ? "—" : v.toFixed(3)),
      },
      {
        label: "+1.96σ0",
        stroke: "rgba(92, 102, 117, 0.35)",
        width: 1,
        show: showCiBand,
        value: (_u, v) => (v === null ? "—" : v.toFixed(3)),
      },
      {
        label: "-1.96σ0",
        stroke: "rgba(92, 102, 117, 0.35)",
        width: 1,
        show: showCiBand,
        value: (_u, v) => (v === null ? "—" : v.toFixed(3)),
      },
    ],
    hooks: {
      draw: [drawOverlayHook],
    },
  };

  activeChart = new uPlot(opts, [tArr, hArr, hiArr, loArr], containerEl);
}

export function resizeRollingChart(containerEl) {
  if (!activeChart || !containerEl) return;
  const w = Math.max(280, Math.floor(containerEl.clientWidth - 2));
  activeChart.setSize({ width: w, height: 215 });
}
