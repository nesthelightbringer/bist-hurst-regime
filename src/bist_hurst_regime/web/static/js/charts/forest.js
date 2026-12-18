/** SVG Top-25 ranked horizontal 95% CI Forest Plot with R/S* & GHE2 diamond markers. */

import { PALETTE, clear, h, regimeColor, s } from "../dom.js";
import { fmtNum } from "../format.js";

export function renderForestPlot(containerEl, rows, tf, { onSelectSymbol }) {
  clear(containerEl);
  const valid = (rows || [])
    .map((row) => ({ row, cell: row.tf && row.tf[tf] }))
    .filter((x) => x.cell && x.cell.h !== null && Number.isFinite(x.cell.h))
    .sort((a, b) => Math.abs(b.cell.z || 0) - Math.abs(a.cell.z || 0))
    .slice(0, 25);

  if (valid.length === 0) {
    containerEl.appendChild(h("div", { class: "empty-box" }, "NO DATA FOR FOREST PLOT"));
    return null;
  }

  const anyActive = valid.some((x) => x.cell.regime === "PERSISTENT" || x.cell.regime === "ANTI_PERSISTENT");
  const rowH = 16;
  const width = Math.max(440, Math.floor(containerEl.clientWidth - 20) || 580);
  const m = { top: 24, right: 68, bottom: 24, left: 64 };
  const height = m.top + valid.length * rowH + m.bottom;
  const pW = width - m.left - m.right;

  const minX = 0.05;
  const maxX = 0.95;
  const sx = (v) => m.left + ((Math.max(minX, Math.min(maxX, v)) - minX) / (maxX - minX)) * pW;

  const svg = s("svg", {
    width,
    height,
    viewBox: `0 0 ${width} ${height}`,
    xmlns: "http://www.w3.org/2000/svg",
  });
  svg.appendChild(s("rect", { x: 0, y: 0, width, height, fill: PALETTE.canvas }));

  // Null corridor shading from first item's sigma0
  const sigma0 = valid[0].cell.sigma0 || 0.08;
  const xLoN = sx(0.5 - 1.96 * sigma0);
  const xHiN = sx(0.5 + 1.96 * sigma0);
  svg.appendChild(
    s("rect", {
      x: xLoN,
      y: m.top,
      width: Math.max(0, xHiN - xLoN),
      height: valid.length * rowH,
      fill: PALETTE.nomem,
      opacity: 0.12,
    })
  );

  // H=0.50 hairline
  const x50 = sx(0.50);
  svg.appendChild(s("line", { x1: x50, y1: m.top, x2: x50, y2: m.top + valid.length * rowH, stroke: PALETTE.borderStrong, "stroke-width": 1 }));

  // Header
  svg.appendChild(
    s(
      "text",
      { x: m.left, y: 14, fill: PALETTE.textSecondary, "font-size": 9.5, "font-family": "monospace" },
      `TOP-25 BY |z| (${tf}) · ● DFA* ± 95% CI · ◆ R/S* · ◇ GHE2${anyActive ? "" : " · (none significant)"}`
    )
  );

  for (let i = 0; i < valid.length; i += 1) {
    const { row, cell } = valid[i];
    const y = m.top + i * rowH + rowH / 2;
    const col = regimeColor(cell.regime);

    const g = s("g", { class: "svg-click" });
    g.appendChild(s("rect", { x: 0, y: y - rowH / 2, width, height: rowH, fill: "transparent" }));
    g.appendChild(
      s("text", { x: m.left - 6, y: y + 3, fill: PALETTE.textPrimary, "font-size": 9.5, "font-family": "monospace", "text-anchor": "end" }, row.symbol)
    );

    if (cell.ci_lo !== null && cell.ci_hi !== null) {
      g.appendChild(s("line", { x1: sx(cell.ci_lo), y1: y, x2: sx(cell.ci_hi), y2: y, stroke: col, "stroke-width": 1.4, opacity: 0.85 }));
    }
    g.appendChild(s("circle", { cx: sx(cell.h), cy: y, r: 2.8, fill: col }));

    // R/S* diamond
    if (cell.h_rs !== null && Number.isFinite(cell.h_rs)) {
      const xr = sx(cell.h_rs);
      g.appendChild(s("polygon", { points: `${xr},${y - 2.5} ${xr + 2.5},${y} ${xr},${y + 2.5} ${xr - 2.5},${y}`, fill: PALETTE.steel }));
    }
    // GHE2 hollow diamond
    if (cell.ghe2 !== null && Number.isFinite(cell.ghe2)) {
      const xg = sx(cell.ghe2);
      g.appendChild(s("polygon", { points: `${xg},${y - 2.5} ${xg + 2.5},${y} ${xg},${y + 2.5} ${xg - 2.5},${y}`, fill: "none", stroke: PALETTE.textSecondary, "stroke-width": 1 }));
    }

    g.appendChild(
      s("text", { x: width - 6, y: y + 3, fill: col, "font-size": 9, "font-family": "monospace", "text-anchor": "end" }, `z=${fmtNum(cell.z, 2, true)}`)
    );
    g.addEventListener("click", () => onSelectSymbol(row.symbol));
    svg.appendChild(g);
  }

  // Bottom ticks
  for (const tv of [0.2, 0.35, 0.5, 0.65, 0.8]) {
    svg.appendChild(
      s("text", { x: sx(tv), y: height - 6, fill: PALETTE.textMuted, "font-size": 9, "font-family": "monospace", "text-anchor": "middle" }, tv.toFixed(2))
    );
  }

  containerEl.appendChild(svg);
  return svg;
}
