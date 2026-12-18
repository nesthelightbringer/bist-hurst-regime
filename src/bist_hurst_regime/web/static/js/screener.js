/**
 * EQS Dual-TF High-Density Screener (24px rows, inline 72px CI whiskers, 3-pip agreement,
 * NO_MEMORY cutoff divider, sector/3-3/DQ filters).
 */

import { clear, h, regimeBadgeClass, regimeShort } from "./dom.js";
import { dirGlyph, fmtNum, fmtP } from "./format.js";
import { setState, state } from "./state.js";
import { renderPips } from "./svg/pips.js";
import { renderWhisker } from "./svg/whisker.js";

function sortKey(row, tf, col) {
  const cell = row.tf ? row.tf[tf] : null;
  if (col === "symbol") return row.symbol;
  if (!cell) return null;
  if (col === "abs_z") return cell.z !== null ? Math.abs(cell.z) : null;
  if (col === "h") return cell.h;
  if (col === "q") return cell.q !== null ? -cell.q : null;
  return null;
}

export function getFilteredSortedRows() {
  if (!state.results || !Array.isArray(state.results.rows)) return [];
  const tf = state.sortTf || "D";
  let rows = state.results.rows.slice();

  if (state.sectorFilter) {
    const sec = state.sectorFilter.toUpperCase();
    rows = rows.filter((r) => r.main_sector === sec || r.sub_sector === sec);
  }
  if (state.agreeOnly) {
    rows = rows.filter((r) => {
      const c = r.tf && r.tf[tf];
      return Boolean(c && c.agree);
    });
  }
  if (state.hideDq) {
    rows = rows.filter((r) => !r.has_dq_low);
  }
  if (state.activeOnly) {
    rows = rows.filter((r) => r.is_active);
  }

  rows.sort((a, b) => {
    // Active rows always precede NO_MEMORY unless sorting by symbol
    if (state.sortCol !== "symbol" && a.is_active !== b.is_active) {
      return a.is_active ? -1 : 1;
    }
    const ka = sortKey(a, tf, state.sortCol);
    const kb = sortKey(b, tf, state.sortCol);
    if (ka === null && kb === null) return a.symbol.localeCompare(b.symbol);
    if (ka === null) return 1;
    if (kb === null) return -1;
    if (typeof ka === "string" && typeof kb === "string") {
      return state.sortAsc ? ka.localeCompare(kb) : kb.localeCompare(ka);
    }
    const diff = Number(ka) - Number(kb);
    if (diff !== 0) return state.sortAsc ? diff : -diff;
    return a.symbol.localeCompare(b.symbol);
  });

  return rows;
}

function buildTfCells(cell, sepClass) {
  if (!cell) {
    return [
      h("td", { class: `num mono val-muted ${sepClass}` }, "—"),
      h("td", { class: "center" }, "—"),
      h("td", { class: "num mono val-muted" }, "—"),
      h("td", { class: "num mono val-muted" }, "—"),
      h("td", { class: "center" }, "—"),
      h("td", { class: "center" }, "—"),
    ];
  }

  const hCls =
    cell.regime === "PERSISTENT"
      ? "num mono val-pers"
      : cell.regime === "ANTI_PERSISTENT"
        ? "num mono val-anti"
        : "num mono";

  const whisk = renderWhisker(cell);
  const whiskerTd = h("td", { class: "center" }, whisk || "—");

  const regSpan = h("span", { class: regimeBadgeClass(cell.regime) }, regimeShort(cell.regime));
  const regWrap = cell.fdr
    ? h("span", null, regSpan, " ", h("span", { class: "badge badge-fdr", title: "BH-FDR significant" }, "*"))
    : regSpan;

  const pipTd = h(
    "td",
    {
      class: "center",
      title: `DFA*=${fmtNum(cell.h)} | R/S*=${fmtNum(cell.h_rs)} | GHE1=${fmtNum(cell.ghe1)} | GHE2=${fmtNum(cell.ghe2)}`,
    },
    renderPips(cell)
  );

  return [
    h("td", { class: `${hCls} ${sepClass}` }, fmtNum(cell.h, 3)),
    whiskerTd,
    h("td", { class: hCls }, fmtNum(cell.z, 2, true)),
    h("td", { class: "num mono val-muted", title: `p_used=${fmtP(cell.p_used)}` }, fmtP(cell.q)),
    pipTd,
    h("td", { class: "center" }, regWrap),
  ];
}

export function renderScreener(containerEl, { onSelectSymbol, onStartScan }) {
  clear(containerEl);

  // Sector options from universe
  const sectorOptions = [h("option", { value: "" }, "ALL SECTORS")];
  if (state.universe && state.universe.sectors) {
    for (const [mainSec, subs] of Object.entries(state.universe.sectors).sort()) {
      sectorOptions.push(h("option", { value: mainSec }, `${mainSec} (Main)`));
      for (const subSec of Object.keys(subs).sort()) {
        if (subSec !== "OTHER") {
          sectorOptions.push(h("option", { value: subSec }, `  └ ${subSec}`));
        }
      }
    }
  }
  const secSelect = h("select", { class: "select-ctrl", "aria-label": "Sector filter" }, sectorOptions);
  secSelect.value = state.sectorFilter;
  secSelect.addEventListener("change", () => setState({ sectorFilter: secSelect.value }, "screener"));

  const btnActive = h(
    "button",
    { class: `btn ${state.activeOnly ? "btn-active" : ""}`, title: "Toggle Active Only (A)" },
    state.activeOnly ? "ACTIVE ONLY [A]" : "ALL 100 [A]"
  );
  btnActive.addEventListener("click", () => setState({ activeOnly: !state.activeOnly }, "screener"));

  const btnAgree = h(
    "button",
    { class: `btn ${state.agreeOnly ? "btn-active" : ""}`, title: "Filter 3/3 Estimator Agreement (F)" },
    "3/3 AGREE [F]"
  );
  btnAgree.addEventListener("click", () => setState({ agreeOnly: !state.agreeOnly }, "screener"));

  const btnDq = h(
    "button",
    { class: `btn ${state.hideDq ? "btn-active" : ""}`, title: "Hide DQ-Low rows (Q)" },
    "HIDE DQ [Q]"
  );
  btnDq.addEventListener("click", () => setState({ hideDq: !state.hideDq }, "screener"));

  const btnSortTf = h(
    "button",
    { class: "btn", title: "Toggle Sort Timeframe D/W (S)" },
    `SORT: ${state.sortTf} [S]`
  );
  btnSortTf.addEventListener("click", () =>
    setState({ sortTf: state.sortTf === "D" ? "W" : "D" }, "screener")
  );

  const toolbar = h(
    "div",
    { class: "pane-toolbar" },
    h("span", { class: "pane-title" }, "EQS · BIST100"),
    secSelect,
    btnActive,
    btnAgree,
    btnDq,
    btnSortTf
  );
  containerEl.appendChild(toolbar);

  const scrollBox = h("div", { class: "table-scroll" });
  containerEl.appendChild(scrollBox);

  if (!state.results) {
    const btnScan = h("button", { class: "btn btn-accent" }, "RUN BIST100 SCAN [Shift+S]");
    btnScan.addEventListener("click", () => onStartScan());
    scrollBox.appendChild(
      h(
        "div",
        { class: "empty-box" },
        h("strong", null, "NO SCAN IN LOCAL STORE"),
        "Press Shift+S or click below to run a closed-bar BIST100 (D + W) scan.",
        h("div", { style: { marginTop: "10px" } }, btnScan)
      )
    );
    return;
  }

  const rows = getFilteredSortedRows();
  if (rows.length === 0) {
    const msg = state.activeOnly
      ? "NO ACTIVE REGIMES — Press A to show all 100 tickers"
      : "No tickers match current filters";
    const showAllBtn = h("button", { class: "btn btn-accent" }, "SHOW ALL 100 [A]");
    showAllBtn.addEventListener("click", () =>
      setState({ activeOnly: false, sectorFilter: "", agreeOnly: false, hideDq: false }, "screener")
    );
    scrollBox.appendChild(
      h(
        "div",
        { class: "empty-box" },
        h("strong", null, "0 ROWS VISIBLE"),
        msg,
        h("div", { style: { marginTop: "10px" } }, showAllBtn)
      )
    );
    return;
  }

  const makeSortTh = (label, colKey, extraCls = "") => {
    const arrow = state.sortCol === colKey ? (state.sortAsc ? " ↑" : " ↓") : "";
    const th = h("th", { class: `sortable ${extraCls}` }, `${label}${arrow}`);
    th.addEventListener("click", () => {
      const asc = state.sortCol === colKey ? !state.sortAsc : colKey === "symbol";
      setState({ sortCol: colKey, sortAsc: asc }, "screener");
    });
    return th;
  };

  const thead = h(
    "thead",
    null,
    h(
      "tr",
      null,
      makeSortTh("SYM", "symbol", ""),
      h("th", { class: "col-sector" }, "SEC"),
      makeSortTh("D: H*", "h", "num tf-sep"),
      h("th", { class: "center" }, "95% CI"),
      makeSortTh("z", "abs_z", "num"),
      makeSortTh("q", "q", "num"),
      h("th", { class: "center" }, "3E"),
      h("th", { class: "center" }, "REG"),
      h("th", { class: "num tf-sep" }, "W: H*"),
      h("th", { class: "center" }, "95% CI"),
      h("th", { class: "num" }, "z"),
      h("th", { class: "num" }, "q"),
      h("th", { class: "center" }, "3E"),
      h("th", { class: "center" }, "REG"),
      h("th", { class: "center tf-sep" }, "REL"),
      h("th", { class: "center" }, "DQ")
    )
  );

  const colgroup = h(
    "colgroup",
    null,
    h("col", { style: { width: "58px" } }),
    h("col", { class: "col-sector", style: { width: "50px" } }),
    h("col", { style: { width: "48px" } }),
    h("col", { style: { width: "76px" } }),
    h("col", { style: { width: "46px" } }),
    h("col", { style: { width: "50px" } }),
    h("col", { style: { width: "32px" } }),
    h("col", { style: { width: "56px" } }),
    h("col", { style: { width: "48px" } }),
    h("col", { style: { width: "76px" } }),
    h("col", { style: { width: "46px" } }),
    h("col", { style: { width: "50px" } }),
    h("col", { style: { width: "32px" } }),
    h("col", { style: { width: "56px" } }),
    h("col", { style: { width: "30px" } }),
    h("col", { style: { width: "38px" } })
  );

  const tbody = h("tbody");
  const frag = document.createDocumentFragment();
  let insertedCutoff = false;
  const hasAnyActive = rows.some((r) => r.is_active);
  const nullCount = rows.filter((r) => !r.is_active).length;

  for (const row of rows) {
    if (hasAnyActive && !insertedCutoff && !row.is_active && state.sortCol !== "symbol") {
      insertedCutoff = true;
      frag.appendChild(
        h(
          "tr",
          { class: "cutoff-row" },
          h("td", { colspan: "16" }, `── NO_MEMORY / NULL (${nullCount}) · |z| < 2.0 ──`)
        )
      );
    }

    const dCell = row.tf ? row.tf.D : null;
    const wCell = row.tf ? row.tf.W : null;
    const refCell = dCell || wCell;
    const rel = dirGlyph(refCell ? refCell.rel_sign : null);

    let dqEl = h("span", { class: "val-muted mono" }, "·");
    if (row.has_dq_low) {
      const flags = [
        ...(dCell ? dCell.dq_flags : []),
        ...(wCell ? wCell.dq_flags : []),
      ];
      const tag = flags.includes("suspected_unadjusted_corporate_action") ? "CA" : "DQ";
      dqEl = h("span", { class: "badge badge-dq", title: flags.join(", ") }, tag);
    } else if ((dCell && dCell.dq === "warn") || (wCell && wCell.dq === "warn")) {
      dqEl = h("span", { style: { color: "#D99B26" }, title: "gaps warning" }, "•");
    }

    const trClasses = [];
    if (row.symbol === state.selectedSymbol) trClasses.push("selected");
    if (!row.is_active) trClasses.push("row-nomem");
    if (row.has_dq_low) trClasses.push("row-dq-low");

    const tr = h(
      "tr",
      { class: trClasses.join(" "), "data-sym": row.symbol },
      h("td", { class: "sym-cell", title: row.name }, row.symbol),
      h("td", { class: "sec-cell col-sector" }, row.sub_sector || row.main_sector || "—"),
      ...buildTfCells(dCell, "tf-sep"),
      ...buildTfCells(wCell, "tf-sep"),
      h("td", { class: "center tf-sep" }, h("span", { class: rel.cls }, rel.text)),
      h("td", { class: "center" }, dqEl)
    );

    tr.addEventListener("click", () => onSelectSymbol(row.symbol));
    frag.appendChild(tr);
  }

  tbody.appendChild(frag);
  scrollBox.appendChild(h("table", { class: "desk-table" }, colgroup, thead, tbody));
}
