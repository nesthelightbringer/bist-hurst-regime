/**
 * SVG Cross-Sectional Volcano Plot:
 *   x = H* - 0.50 (symmetric ±max(0.25, max|x|))
 *   y = |z_dfa| (default, with empirical BH line) OR -log10(p_used) (exact bh_p_star line).
 */

import { PALETTE, clear, h, regimeColor, s } from "../dom.js";
import { fmtNum, fmtP } from "../format.js";

export function renderVolcanoPlot(
  containerEl,
  rows,
  tf,
  meta,
  { yMode = "z", onSelectSymbol }
) {
  clear(containerEl);
  const pts = [];
  for (const row of rows || []) {
    const cell = row.tf && row.tf[tf];
    if (!cell || cell.h === null || !Number.isFinite(cell.h)) continue;
    const xVal = cell.h - 0.5;
    const pClamped = cell.p_used !== null && Number.isFinite(cell.p_used) ? Math.max(cell.p_used, 1e-4) : 1.0;
    const yVal = yMode === "neglogp" ? -Math.log10(pClamped) : Math.abs(cell.z || 0);
    pts.push({ row, cell, xVal, yVal });
  }

  if (pts.length === 0) {
    containerEl.appendChild(h("div", { class: "empty-box" }, "NO DATA FOR VOLCANO PLOT"));
    return null;
  }

  const width = Math.max(440, Math.floor(containerEl.clientWidth - 20) || 580);
  const height = Math.max(360, Math.floor(containerEl.clientHeight - 20) || 440);
  const m = { top: 24, right: 20, bottom: 32, left: 46 };
  const pW = width - m.left - m.right;
  const pH = height - m.top - m.bottom;

  const maxAbsX = Math.max(0.25, ...pts.map((p) => Math.abs(p.xVal))) * 1.08;
  const maxYRaw = Math.max(yMode === "neglogp" ? 2.5 : 3.5, ...pts.map((p) => p.yVal));
  const maxY = maxYRaw * 1.12;

  const sx = (xv) => m.left + ((xv + maxAbsX) / (2 * maxAbsX)) * pW;
  const sy = (yv) => m.top + pH - (yv / maxY) * pH;

  const svg = s("svg", {
    width,
    height,
    viewBox: `0 0 ${width} ${height}`,
    xmlns: "http://www.w3.org/2000/svg",
  });
  svg.appendChild(s("rect", { x: 0, y: 0, width, height, fill: PALETTE.canvas }));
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

  // Center x=0 hairline & ±0.05 effect floor dashed lines
  const x0 = sx(0);
  svg.appendChild(s("line", { x1: x0, y1: m.top, x2: x0, y2: m.top + pH, stroke: PALETTE.borderStrong, "stroke-width": 1 }));
  for (const eff of [-0.05, 0.05]) {
    const xe = sx(eff);
    svg.appendChild(
      s("line", {
        x1: xe,
        y1: m.top,
        x2: xe,
        y2: m.top + pH,
        stroke: PALETTE.borderStrong,
        "stroke-width": 1,
        "stroke-dasharray": "3,3",
      })
    );
  }

  // Horizontal threshold lines
  if (yMode === "z") {
    const y2 = sy(2.0);
    svg.appendChild(
      s("line", {
        x1: m.left,
        y1: y2,
        x2: m.left + pW,
        y2: y2,
        stroke: PALETTE.textMuted,
        "stroke-width": 1,
        "stroke-dasharray": "4,3",
      })
    );
    svg.appendChild(
      s("text", { x: m.left + 4, y: y2 - 3, fill: PALETTE.textMuted, "font-size": 9, "font-family": "monospace" }, "|z| = 2.0 (enter DFA)")
    );
    if (meta && meta.bh_z_empirical !== null && meta.bh_z_empirical <= maxY) {
      const yBh = sy(meta.bh_z_empirical);
      svg.appendChild(
        s("line", { x1: m.left, y1: yBh, x2: m.left + pW, y2: yBh, stroke: PALETTE.pers, "stroke-width": 1, "stroke-dasharray": "5,3" })
      );
      svg.appendChild(
        s("text", { x: m.left + pW - 4, y: yBh - 3, fill: PALETTE.pers, "font-size": 9, "font-family": "monospace", "text-anchor": "end" }, "BH q=0.10 (empirical)")
      );
    }
  } else if (meta && meta.bh_p_star !== null && meta.bh_p_star > 0) {
    const yStar = sy(-Math.log10(Math.max(meta.bh_p_star, 1e-4)));
    if (yStar >= m.top && yStar <= m.top + pH) {
      svg.appendChild(
        s("line", { x1: m.left, y1: yStar, x2: m.left + pW, y2: yStar, stroke: PALETTE.pers, "stroke-width": 1.2, "stroke-dasharray": "5,3" })
      );
      svg.appendChild(
        s(
          "text",
          { x: m.left + pW - 4, y: yStar - 3, fill: PALETTE.pers, "font-size": 9, "font-family": "monospace", "text-anchor": "end" },
          `BH q=0.10 exact (p*=${fmtP(meta.bh_p_star)})`
        )
      );
    }
  }

  // Axis ticks
  for (const xv of [-0.2, -0.1, 0, 0.1, 0.2]) {
    if (Math.abs(xv) > maxAbsX) continue;
    const xp = sx(xv);
    svg.appendChild(
      s("text", { x: xp, y: m.top + pH + 12, fill: PALETTE.textMuted, "font-size": 9, "font-family": "monospace", "text-anchor": "middle" }, (0.5 + xv).toFixed(2))
    );
  }
  for (let i = 0; i <= 4; i += 1) {
    const yv = (i / 4) * maxY;
    const yp = sy(yv);
    svg.appendChild(
      s("text", { x: m.left - 5, y: yp + 3, fill: PALETTE.textMuted, "font-size": 9, "font-family": "monospace", "text-anchor": "end" }, yv.toFixed(1))
    );
  }

  // Points with simple greedy label collision nudge
  const placedLabels = [];
  for (const p of pts) {
    const { row, cell } = p;
    const cx = sx(p.xVal);
    const cy = sy(p.yVal);
    const col = regimeColor(cell.regime);
    const isNull = cell.regime === "NO_MEMORY";
    const isDq = cell.dq === "low";

    const g = s("g", { class: "svg-click" });
    g.appendChild(
      s("title", null, `${row.symbol} | H*=${fmtNum(cell.h)} | z=${fmtNum(cell.z, 2, true)} | p=${fmtP(cell.p_used)} | ${cell.regime}`)
    );

    if (isDq) {
      g.appendChild(s("line", { x1: cx - 3, y1: cy - 3, x2: cx + 3, y2: cy + 3, stroke: PALETTE.dqWarn, "stroke-width": 1.3 }));
      g.appendChild(s("line", { x1: cx - 3, y1: cy + 3, x2: cx + 3, y2: cy - 3, stroke: PALETTE.dqWarn, "stroke-width": 1.3 }));
    } else {
      g.appendChild(
        s("circle", {
          cx,
          cy,
          r: cell.fdr ? 4.2 : isNull ? 2.4 : 3.6,
          fill: cell.fdr || cell.agree ? col : PALETTE.canvas,
          stroke: col,
          "stroke-width": isNull ? 1 : 1.5,
          opacity: isNull ? 0.45 : 0.95,
        })
      );
    }

    if (!isNull || Math.abs(cell.z || 0) >= 1.75) {
      let lx = cx + 5;
      let ly = cy + 3;
      for (const prev of placedLabels) {
        if (Math.abs(lx - prev.x) < 38 && Math.abs(ly - prev.y) < 10) {
          ly = prev.y + 10;
        }
      }
      placedLabels.push({ x: lx, y: ly });
      g.appendChild(
        s(
          "text",
          {
            x: lx,
            y: ly,
            fill: isNull ? PALETTE.textMuted : PALETTE.textPrimary,
            "font-size": 8.5,
            "font-family": "monospace",
          },
          row.symbol
        )
      );
    }

    g.addEventListener("click", () => onSelectSymbol(row.symbol));
    svg.appendChild(g);
  }

  // Header & axis labels
  svg.appendChild(
    s(
      "text",
      { x: m.left, y: 14, fill: PALETTE.textSecondary, "font-size": 9.5, "font-family": "monospace" },
      `VOLCANO (${tf}) · Solid=Agree/FDR · Ring=Split · ×=DQ`
    )
  );
  svg.appendChild(
    s("text", { x: m.left + pW / 2, y: height - 5, fill: PALETTE.textMuted, "font-size": 9, "font-family": "monospace", "text-anchor": "middle" }, "H*(DFA-1)  [Anti-Persistent < 0.50 < Persistent]")
  );
  svg.appendChild(
    s(
      "text",
      {
        x: 12,
        y: m.top + pH / 2,
        fill: PALETTE.textMuted,
        "font-size": 9,
        "font-family": "monospace",
        "text-anchor": "middle",
        transform: `rotate(-90 12 ${m.top + pH / 2})`,
      },
      yMode === "neglogp" ? "-log10(p_used)" : "|z_dfa|"
    )
  );

  containerEl.appendChild(svg);
  return svg;
}
