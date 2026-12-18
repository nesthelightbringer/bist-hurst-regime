/** Tab 3: Bar-dated SQLite Schmitt transitions log + DQ Quarantine Audit panel. */

import { clear, h, regimeBadgeClass, regimeShort } from "./dom.js";
import { fmtNum } from "./format.js";
import { state } from "./state.js";

export function renderTransitionsTab(containerEl, { onSelectSymbol }) {
  clear(containerEl);

  // Left pane: transitions table
  const leftPane = h("div", { class: "pane" });
  leftPane.appendChild(
    h("div", { class: "pane-toolbar" }, h("span", { class: "pane-title" }, "SCHMITT REGIME TRANSITIONS (BAR-DATED · SQLITE)"))
  );
  const leftScroll = h("div", { class: "table-scroll" });
  leftPane.appendChild(leftScroll);

  const transitions =
    state.history && Array.isArray(state.history.transitions)
      ? state.history.transitions
      : state.results && Array.isArray(state.results.transitions)
        ? state.results.transitions
        : [];

  if (transitions.length === 0) {
    leftScroll.appendChild(
      h(
        "div",
        { class: "empty-box" },
        h("strong", null, "NO RECORDED TRANSITIONS"),
        "Transitions appear here when a ticker crosses Schmitt confirmation rails on closed bars."
      )
    );
  } else {
    const thead = h(
      "thead",
      null,
      h(
        "tr",
        null,
        h("th", null, "BAR DATE"),
        h("th", null, "SYM"),
        h("th", { class: "center" }, "TF"),
        h("th", { class: "center" }, "FROM"),
        h("th", { class: "center" }, "TO"),
        h("th", { class: "num" }, "H*"),
        h("th", { class: "num" }, "z"),
        h("th", { class: "center" }, "CONF")
      )
    );
    const tbody = h("tbody");
    for (const t of transitions) {
      const tr = h(
        "tr",
        null,
        h("td", { class: "mono val-muted" }, t.bar_date),
        h("td", { class: "sym-cell" }, t.symbol),
        h("td", { class: "center mono" }, t.timeframe),
        h("td", { class: "center" }, h("span", { class: regimeBadgeClass(t.previous_regime) }, regimeShort(t.previous_regime))),
        h("td", { class: "center" }, h("span", { class: regimeBadgeClass(t.new_regime) }, regimeShort(t.new_regime))),
        h("td", { class: "num mono" }, fmtNum(t.h_dfa_corrected, 3)),
        h("td", { class: "num mono" }, fmtNum(t.z_dfa, 2, true)),
        h("td", { class: "center mono" }, t.confidence || "—")
      );
      tr.addEventListener("click", () => onSelectSymbol(t.symbol, t.timeframe));
      tbody.appendChild(tr);
    }
    leftScroll.appendChild(h("table", { class: "desk-table" }, thead, tbody));
  }

  // Right pane: DQ Quarantine audit + Scan history
  const rightPane = h("div", { class: "pane" });
  rightPane.appendChild(
    h("div", { class: "pane-toolbar" }, h("span", { class: "pane-title" }, "DQ QUARANTINE & SCAN AUDIT"))
  );
  const rightScroll = h("div", { class: "table-scroll" });
  rightPane.appendChild(rightScroll);

  const dqRows = [];
  if (state.results && Array.isArray(state.results.rows)) {
    for (const r of state.results.rows) {
      for (const [tf, c] of Object.entries(r.tf || {})) {
        if (c.dq !== "good") {
          dqRows.push({ symbol: r.symbol, tf, level: c.dq, flags: c.dq_flags || [], bar_date: c.bar_date });
        }
      }
    }
  }

  if (dqRows.length === 0) {
    rightScroll.appendChild(h("div", { class: "empty-box" }, "No DQ warnings or quarantined tickers in latest scan."));
  } else {
    const colgroup = h(
      "colgroup",
      null,
      h("col", { style: { width: "62px" } }),
      h("col", { style: { width: "36px" } }),
      h("col", { style: { width: "54px" } }),
      h("col", null)
    );
    const thead = h(
      "thead",
      null,
      h("tr", null, h("th", null, "SYM"), h("th", { class: "center" }, "TF"), h("th", { class: "center" }, "DQ"), h("th", null, "FLAGS"))
    );
    const tbody = h("tbody");
    for (const d of dqRows) {
      const prettyFlags = d.flags.map((f) =>
        f === "suspected_unadjusted_corporate_action" ? "unadjusted_corp_action" : f
      );
      const tr = h(
        "tr",
        null,
        h("td", { class: "sym-cell" }, d.symbol),
        h("td", { class: "center mono" }, d.tf),
        h("td", { class: "center" }, h("span", { class: d.level === "low" ? "badge badge-insuff" : "badge badge-dq" }, d.level.toUpperCase())),
        h("td", { class: "mono val-muted", title: d.flags.join(", ") }, prettyFlags.join(", "))
      );
      tr.addEventListener("click", () => onSelectSymbol(d.symbol, d.tf));
      tbody.appendChild(tr);
    }
    rightScroll.appendChild(h("table", { class: "desk-table" }, colgroup, thead, tbody));
  }

  containerEl.appendChild(leftPane);
  containerEl.appendChild(rightPane);
}
