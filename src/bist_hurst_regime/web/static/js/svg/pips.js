/** 3-estimator agreement pips [DFA*, R/S*, GHE2] as inline SVG with literal hex. */

import { PALETTE, regimeColor, s } from "../dom.js";

export function renderPips(cell) {
  const width = 26;
  const height = 10;
  const svg = s("svg", {
    width,
    height,
    viewBox: `0 0 ${width} ${height}`,
  });

  const pips = cell && Array.isArray(cell.pips) ? cell.pips : [null, null, null];
  const activeColor =
    cell && (cell.regime === "PERSISTENT" || cell.regime === "ANTI_PERSISTENT")
      ? regimeColor(cell.regime)
      : PALETTE.textSecondary;

  for (let i = 0; i < 3; i += 1) {
    const val = pips[i];
    const x = 1 + i * 8;
    const isMatch = val === true;
    svg.appendChild(
      s("rect", {
        x,
        y: 2,
        width: 6,
        height: 6,
        fill: isMatch ? activeColor : "none",
        stroke: val === null ? PALETTE.borderStrong : activeColor,
        "stroke-width": 1,
        opacity: cell && cell.regime === "NO_MEMORY" ? 0.65 : 1,
      })
    );
  }
  return svg;
}
