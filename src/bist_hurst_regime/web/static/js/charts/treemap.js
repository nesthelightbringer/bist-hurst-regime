/**
 * Squarified SVG BIST Sector Treemap (main_sector -> sub_sector -> symbol, equal-weighted).
 * All colors are literal hex for standalone GRAB export.
 */

import { PALETTE, clear, h, regimeColor, s } from "../dom.js";
import { fmtNum } from "../format.js";

function squarifyRow(items, x, y, w, hBox, out) {
  if (items.length === 0 || w <= 0 || hBox <= 0) return;
  const total = items.reduce((acc, it) => acc + it.weight, 0);
  if (total <= 0) return;

  if (items.length === 1) {
    out.push({ ...items[0], x, y, w, h: hBox });
    return;
  }

  // Binary slice-and-dice / balanced partition minimizing aspect ratio
  const horizontal = w >= hBox;
  let running = 0;
  let splitIdx = 1;
  const half = total / 2;
  for (let i = 0; i < items.length - 1; i += 1) {
    running += items[i].weight;
    splitIdx = i + 1;
    if (running >= half) break;
  }

  const leftItems = items.slice(0, splitIdx);
  const rightItems = items.slice(splitIdx);
  const leftWeight = leftItems.reduce((a, b) => a + b.weight, 0);
  const frac = leftWeight / total;

  if (horizontal) {
    const w1 = w * frac;
    squarifyRow(leftItems, x, y, w1, hBox, out);
    squarifyRow(rightItems, x + w1, y, w - w1, hBox, out);
  } else {
    const h1 = hBox * frac;
    squarifyRow(leftItems, x, y, w, h1, out);
    squarifyRow(rightItems, x, y + h1, w, hBox - h1, out);
  }
}

export function renderSectorTreemap(containerEl, rows, tf, { onSelectSymbol }) {
  clear(containerEl);
  if (!rows || rows.length === 0) {
    containerEl.appendChild(h("div", { class: "empty-box" }, "NO SCAN DATA"));
    return null;
  }

  const width = Math.max(460, Math.floor(containerEl.clientWidth - 20) || 620);
  const height = Math.max(380, Math.floor(containerEl.clientHeight - 20) || 460);

  const svg = s("svg", {
    width,
    height,
    viewBox: `0 0 ${width} ${height}`,
    xmlns: "http://www.w3.org/2000/svg",
  });

  // Hatch pattern for DQ-low tiles
  const defs = s("defs");
  const pat = s("pattern", {
    id: "bhr-tm-dq",
    width: 6,
    height: 6,
    patternUnits: "userSpaceOnUse",
    patternTransform: "rotate(45)",
  });
  pat.appendChild(s("rect", { width: 6, height: 6, fill: "#1B1610" }));
  pat.appendChild(s("line", { x1: 0, y1: 0, x2: 0, y2: 6, stroke: PALETTE.dqWarn, "stroke-width": 1.2, opacity: 0.55 }));
  defs.appendChild(pat);
  svg.appendChild(defs);
  svg.appendChild(s("rect", { x: 0, y: 0, width, height, fill: PALETTE.canvas }));

  // Group: main_sector -> sub_sector -> rows
  const mainMap = new Map();
  let activeCount = 0;
  for (const row of rows) {
    const cell = row.tf && row.tf[tf];
    if (!cell) continue;
    if (cell.regime === "PERSISTENT" || cell.regime === "ANTI_PERSISTENT") activeCount += 1;
    const mSec = row.main_sector || "OTHER";
    const sSec = row.sub_sector || mSec;
    if (!mainMap.has(mSec)) mainMap.set(mSec, new Map());
    const subMap = mainMap.get(mSec);
    if (!subMap.has(sSec)) subMap.set(sSec, []);
    subMap.get(sSec).push({ row, cell });
  }

  const mainItems = Array.from(mainMap.entries())
    .map(([name, subMap]) => {
      let count = 0;
      let act = 0;
      for (const arr of subMap.values()) {
        count += arr.length;
        act += arr.filter((x) => x.cell.regime === "PERSISTENT" || x.cell.regime === "ANTI_PERSISTENT").length;
      }
      return { name, subMap, weight: count, act };
    })
    .sort((a, b) => b.weight - a.weight);

  const mainRects = [];
  squarifyRow(mainItems, 4, 20, width - 8, height - 24, mainRects);

  // Top note (honest equal weighting)
  svg.appendChild(
    s(
      "text",
      { x: 6, y: 13, fill: PALETTE.textMuted, "font-size": 9.5, "font-family": "monospace" },
      `BIST SECTORS (Main -> Sub -> Ticker · Equal-Weight 1/ticker · TF=${tf} · Active=${activeCount})`
    )
  );

  for (const mr of mainRects) {
    const pad = 2;
    const headerH = 14;
    svg.appendChild(
      s("rect", {
        x: mr.x + pad,
        y: mr.y + pad,
        width: Math.max(0, mr.w - 2 * pad),
        height: Math.max(0, mr.h - 2 * pad),
        fill: PALETTE.panel,
        stroke: PALETTE.borderStrong,
        "stroke-width": 1,
      })
    );
    const secHeaderText = mr.w >= 86 ? `${mr.name} (${mr.act}/${mr.weight})` : mr.name;
    svg.appendChild(
      s(
        "text",
        {
          x: mr.x + pad + 4,
          y: mr.y + pad + 10,
          fill: PALETTE.textSecondary,
          "font-size": 9,
          "font-weight": 700,
          "font-family": "monospace",
        },
        secHeaderText
      )
    );

    const subItems = Array.from(mr.subMap.entries())
      .map(([subName, arr]) => ({ subName, arr, weight: arr.length }))
      .sort((a, b) => b.weight - a.weight);

    const subRects = [];
    squarifyRow(
      subItems,
      mr.x + pad + 1,
      mr.y + pad + headerH,
      Math.max(0, mr.w - 2 * pad - 2),
      Math.max(0, mr.h - 2 * pad - headerH - 1),
      subRects
    );

    for (const sr of subRects) {
      const tileItems = sr.arr
        .slice()
        .sort((a, b) => Math.abs(b.cell.z || 0) - Math.abs(a.cell.z || 0))
        .map((it) => ({ ...it, weight: 1 }));

      const tileRects = [];
      squarifyRow(tileItems, sr.x, sr.y, sr.w, sr.h, tileRects);

      for (const tr of tileRects) {
        const { row, cell } = tr;
        const isPers = cell.regime === "PERSISTENT";
        const isAnti = cell.regime === "ANTI_PERSISTENT";
        const isDq = cell.dq === "low" || cell.regime === "INSUFFICIENT";

        let fill = "#141920";
        let fillOp = 1;
        let stroke = PALETTE.border;
        let textCol = PALETTE.textMuted;

        if (isDq) {
          fill = "url(#bhr-tm-dq)";
          stroke = PALETTE.dqWarn;
          textCol = PALETTE.dqWarn;
        } else if (isPers || isAnti) {
          fill = regimeColor(cell.regime);
          const absZ = Math.abs(cell.z || 2);
          fillOp = Math.min(1.0, Math.max(0.45, 0.45 + ((absZ - 2.0) / 2.0) * 0.55));
          stroke = fill;
          textCol = "#0A0C0F";
        }

        const g = s("g", { class: "svg-click" });
        const titleEl = s(
          "title",
          null,
          `${row.symbol} (${sr.subName}) | H*=${fmtNum(cell.h)} | z=${fmtNum(cell.z, 2, true)} | ${cell.regime} | DQ=${cell.dq}`
        );
        g.appendChild(titleEl);
        g.appendChild(
          s("rect", {
            x: tr.x + 0.5,
            y: tr.y + 0.5,
            width: Math.max(0, tr.w - 1),
            height: Math.max(0, tr.h - 1),
            fill,
            "fill-opacity": fillOp,
            stroke,
            "stroke-width": 0.75,
          })
        );

        // Show label only on tiles >= 34x14 px
        if (tr.w >= 34 && tr.h >= 14) {
          g.appendChild(
            s(
              "text",
              {
                x: tr.x + tr.w / 2,
                y: tr.y + tr.h / 2 + (tr.h >= 26 ? -1 : 3),
                fill: textCol,
                "font-size": 9,
                "font-weight": isPers || isAnti ? 700 : 500,
                "font-family": "monospace",
                "text-anchor": "middle",
              },
              row.symbol
            )
          );
          if (tr.h >= 26 && cell.h !== null) {
            g.appendChild(
              s(
                "text",
                {
                  x: tr.x + tr.w / 2,
                  y: tr.y + tr.h / 2 + 9,
                  fill: textCol,
                  "font-size": 8,
                  "font-family": "monospace",
                  "text-anchor": "middle",
                  opacity: 0.85,
                },
                cell.h.toFixed(2)
              )
            );
          }
        }

        g.addEventListener("click", () => onSelectSymbol(row.symbol));
        svg.appendChild(g);
      }
    }
  }

  if (activeCount === 0) {
    svg.appendChild(
      s("rect", {
        x: width / 2 - 90,
        y: height / 2 - 14,
        width: 180,
        height: 28,
        fill: "#0A0C0F",
        "fill-opacity": 0.88,
        stroke: PALETTE.borderStrong,
        "stroke-width": 1,
      })
    );
    svg.appendChild(
      s(
        "text",
        {
          x: width / 2,
          y: height / 2 + 4,
          fill: PALETTE.textSecondary,
          "font-size": 10.5,
          "font-family": "monospace",
          "text-anchor": "middle",
        },
        "0 ACTIVE @ q=0.10"
      )
    );
  }

  containerEl.appendChild(svg);
  return svg;
}
