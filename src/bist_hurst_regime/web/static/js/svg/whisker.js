/**
 * 72px inline SVG 95% CI whisker plotted on fixed [0.20, 0.80] scale against 0.50 hairline.
 * All colors are literal hex for standalone SVG export fidelity.
 */

import { PALETTE, regimeColor, s } from "../dom.js";

const DOMAIN_MIN = 0.20;
const DOMAIN_MAX = 0.80;

function mapX(val, width, pad) {
  const clamped = Math.max(DOMAIN_MIN, Math.min(DOMAIN_MAX, val));
  return pad + ((clamped - DOMAIN_MIN) / (DOMAIN_MAX - DOMAIN_MIN)) * (width - 2 * pad);
}

export function renderWhisker(cell, { width = 72, height = 14 } = {}) {
  if (!cell || cell.h === null || !Number.isFinite(cell.h)) {
    return null;
  }

  const pad = 4;
  const midY = height / 2;
  const x50 = mapX(0.50, width, pad);
  const svg = s("svg", {
    width,
    height,
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": `H*=${cell.h.toFixed(3)}`,
  });

  if (cell.dq === "low") {
    const defs = s("defs");
    const pat = s("pattern", {
      id: "bhr-dq-hatch",
      width: 4,
      height: 4,
      patternUnits: "userSpaceOnUse",
      patternTransform: "rotate(45)",
    });
    pat.appendChild(s("line", { x1: 0, y1: 0, x2: 0, y2: 4, stroke: PALETTE.dqWarn, "stroke-width": 1.2 }));
    defs.appendChild(pat);
    svg.appendChild(defs);
    svg.appendChild(
      s("rect", {
        x: pad,
        y: 2,
        width: width - 2 * pad,
        height: height - 4,
        fill: "url(#bhr-dq-hatch)",
        opacity: 0.45,
      })
    );
  }

  // Horizontal baseline track
  svg.appendChild(
    s("line", {
      x1: pad,
      y1: midY,
      x2: width - pad,
      y2: midY,
      stroke: PALETTE.border,
      "stroke-width": 1,
    })
  );

  // H = 0.50 vertical reference hairline
  svg.appendChild(
    s("line", {
      x1: x50,
      y1: 1,
      x2: x50,
      y2: height - 1,
      stroke: PALETTE.borderStrong,
      "stroke-width": 1,
    })
  );

  const color = regimeColor(cell.regime);
  const lo = cell.ci_lo !== null && Number.isFinite(cell.ci_lo) ? cell.ci_lo : cell.h;
  const hi = cell.ci_hi !== null && Number.isFinite(cell.ci_hi) ? cell.ci_hi : cell.h;

  const xLo = mapX(lo, width, pad);
  const xHi = mapX(hi, width, pad);
  const xH = mapX(cell.h, width, pad);

  // CI horizontal bar + end ticks
  svg.appendChild(
    s("line", {
      x1: xLo,
      y1: midY,
      x2: xHi,
      y2: midY,
      stroke: color,
      "stroke-width": 1.5,
      opacity: cell.regime === "NO_MEMORY" ? 0.65 : 0.95,
    })
  );
  svg.appendChild(s("line", { x1: xLo, y1: midY - 2.5, x2: xLo, y2: midY + 2.5, stroke: color, "stroke-width": 1 }));
  svg.appendChild(s("line", { x1: xHi, y1: midY - 2.5, x2: xHi, y2: midY + 2.5, stroke: color, "stroke-width": 1 }));

  // H* point marker (solid if FDR significant or active, ring if null)
  svg.appendChild(
    s("circle", {
      cx: xH,
      cy: midY,
      r: cell.fdr ? 3 : 2.3,
      fill: cell.regime === "NO_MEMORY" ? PALETTE.canvas : color,
      stroke: color,
      "stroke-width": 1.4,
    })
  );

  // Out-of-domain chevrons
  if (cell.h < DOMAIN_MIN || lo < DOMAIN_MIN) {
    svg.appendChild(
      s(
        "text",
        { x: 0.5, y: midY + 3, fill: color, "font-size": 8, "font-family": "monospace" },
        "‹"
      )
    );
  }
  if (cell.h > DOMAIN_MAX || hi > DOMAIN_MAX) {
    svg.appendChild(
      s(
        "text",
        { x: width - 4.5, y: midY + 3, fill: color, "font-size": 8, "font-family": "monospace" },
        "›"
      )
    );
  }

  return svg;
}
