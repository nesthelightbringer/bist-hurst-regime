/**
 * SVG log10-log10 DFA F(s) vs s diagnostic scatter + OLS fit + slope-0.5 reference line.
 * All colors are literal hex for standalone GRAB export.
 */

import { PALETTE, clear, h, regimeColor, s } from "../dom.js";

export function renderLogLogChart(containerEl, tfPayload) {
  clear(containerEl);

  const fit = tfPayload && tfPayload.fit ? tfPayload.fit : null;
  const sig = tfPayload && tfPayload.signal ? tfPayload.signal : null;

  const points = [];
  if (fit && Array.isArray(fit.scales) && Array.isArray(fit.fluct)) {
    for (let i = 0; i < Math.min(fit.scales.length, fit.fluct.length); i += 1) {
      const sc = fit.scales[i];
      const fl = fit.fluct[i];
      if (sc > 0 && fl !== null && Number.isFinite(fl) && fl > 0) {
        points.push({ s: sc, f: fl, lx: Math.log10(sc), ly: Math.log10(fl) });
      }
    }
  }

  if (points.length < 3) {
    containerEl.appendChild(h("div", { class: "empty-box" }, "FIT UNAVAILABLE"));
    return null;
  }

  const width = Math.max(280, Math.floor(containerEl.clientWidth - 4) || 360);
  const height = 170;
  const m = { top: 20, right: 14, bottom: 26, left: 44 };
  const pW = width - m.left - m.right;
  const pH = height - m.top - m.bottom;

  const xs = points.map((p) => p.lx);
  const ys = points.map((p) => p.ly);
  const minX = Math.min(...xs) - 0.08;
  const maxX = Math.max(...xs) + 0.08;
  const minY = Math.min(...ys) - 0.12;
  const maxY = Math.max(...ys) + 0.12;

  const sx = (lx) => m.left + ((lx - minX) / (maxX - minX)) * pW;
  const sy = (ly) => m.top + pH - ((ly - minY) / (maxY - minY)) * pH;

  const svg = s("svg", {
    width,
    height,
    viewBox: `0 0 ${width} ${height}`,
    xmlns: "http://www.w3.org/2000/svg",
  });

  // Solid background for standalone SVG export
  svg.appendChild(s("rect", { x: 0, y: 0, width, height, fill: PALETTE.canvas }));

  // Frame
  svg.appendChild(
    s("rect", {
      x: m.left,
      y: m.top,
      width: pW,
      height: pH,
      fill: PALETTE.panel,
      stroke: PALETTE.border,
      "stroke-width": 1,
    })
  );

  // X ticks (scales)
  const tickIndices = [0, Math.floor(points.length / 2), points.length - 1];
  for (const idx of new Set(tickIndices)) {
    const pt = points[idx];
    const x = sx(pt.lx);
    svg.appendChild(s("line", { x1: x, y1: m.top, x2: x, y2: m.top + pH, stroke: "#161B22", "stroke-width": 1 }));
    svg.appendChild(
      s(
        "text",
        {
          x,
          y: m.top + pH + 12,
          fill: PALETTE.textMuted,
          "font-size": 9,
          "font-family": "monospace",
          "text-anchor": "middle",
        },
        String(pt.s)
      )
    );
  }

  // Y ticks (log10 F)
  for (let i = 0; i <= 2; i += 1) {
    const ly = minY + (i / 2) * (maxY - minY);
    const y = sy(ly);
    svg.appendChild(s("line", { x1: m.left, y1: y, x2: m.left + pW, y2: y, stroke: "#161B22", "stroke-width": 1 }));
    svg.appendChild(
      s(
        "text",
        {
          x: m.left - 4,
          y: y + 3,
          fill: PALETTE.textMuted,
          "font-size": 9,
          "font-family": "monospace",
          "text-anchor": "end",
        },
        `1e${ly.toFixed(1)}`
      )
    );
  }

  // Slope-0.5 reference line through data centroid
  const meanLx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const meanLy = ys.reduce((a, b) => a + b, 0) / ys.length;
  const refY0 = meanLy + 0.5 * (minX - meanLx);
  const refY1 = meanLy + 0.5 * (maxX - meanLx);
  svg.appendChild(
    s("line", {
      x1: sx(minX),
      y1: sy(refY0),
      x2: sx(maxX),
      y2: sy(refY1),
      stroke: PALETTE.textMuted,
      "stroke-width": 1,
      "stroke-dasharray": "4,3",
    })
  );

  // OLS fit line (slope in ln == slope in log10; intercept_log10 = intercept_ln / ln(10))
  const regCol = sig ? regimeColor(sig.regime) : PALETTE.pers;
  const lineCol = sig && sig.regime === "NO_MEMORY" ? PALETTE.steel : regCol;
  if (fit.slope !== null && fit.intercept !== null) {
    const ic10 = fit.intercept / Math.LN10;
    const fitY0 = ic10 + fit.slope * minX;
    const fitY1 = ic10 + fit.slope * maxX;
    svg.appendChild(
      s("line", {
        x1: sx(minX),
        y1: sy(fitY0),
        x2: sx(maxX),
        y2: sy(fitY1),
        stroke: lineCol,
        "stroke-width": 1.6,
      })
    );
  }

  // Scatter points
  for (const pt of points) {
    svg.appendChild(
      s("circle", {
        cx: sx(pt.lx),
        cy: sy(pt.ly),
        r: 2.5,
        fill: PALETTE.textPrimary,
        stroke: PALETTE.canvas,
        "stroke-width": 0.7,
      })
    );
  }

  // Header annotation: alpha, H*, R^2, k
  const alphaStr = fit.slope !== null ? fit.slope.toFixed(3) : "—";
  const hStarStr = sig && sig.h !== null ? sig.h.toFixed(3) : "—";
  const r2Str = fit.r2 !== null ? fit.r2.toFixed(3) : "—";
  svg.appendChild(
    s(
      "text",
      {
        x: m.left,
        y: 13,
        fill: PALETTE.textSecondary,
        "font-size": 9.5,
        "font-family": "monospace",
      },
      `α=${alphaStr}  H*=${hStarStr}  R²=${r2Str}  k=${points.length}  (dashed: H=0.50)`
    )
  );

  svg.appendChild(
    s(
      "text",
      {
        x: m.left + pW / 2,
        y: height - 3,
        fill: PALETTE.textMuted,
        "font-size": 9,
        "font-family": "monospace",
        "text-anchor": "middle",
      },
      "scale s (log10)"
    )
  );

  containerEl.appendChild(svg);
  return svg;
}
