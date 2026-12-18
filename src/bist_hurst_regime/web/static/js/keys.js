/** Global Bloomberg-style keyboard handler (disabled whenever an input/select is focused). */

import { focusCommandBar } from "./cmdbar.js";
import { clear, h } from "./dom.js";
import { getFilteredSortedRows } from "./screener.js";
import { setState, state } from "./state.js";

const SHORTCUTS = [
  ["/  or  Ctrl+K", "Focus terminal command bar (Esc closes)"],
  ["↑ / ↓  or  j / k", "Move selection & update Split Inspector (debounced)"],
  ["1 / 2 / 3", "Switch tabs: EQS Screener / MAP & Volcano / Transitions"],
  ["D / W / M / H", "Switch Inspector timeframe (H requires experimental)"],
  ["A", "Toggle Active Only ⇄ All 100 tickers"],
  ["F", "Toggle 3/3 Estimator Agreement filter"],
  ["Q", "Toggle Hide DQ-Low rows"],
  ["S", "Toggle Sort Timeframe (D ⇄ W)"],
  ["Shift + S", "Run live BIST100 closed-bar scan"],
  ["L / C", "Toggle Log-Log fit panel / Rolling ±1.96σ0 CI band"],
  ["Y", "Toggle Volcano Y-axis (|z_dfa| ⇄ -log10 p_used)"],
  ["G", "GRAB snapshot (JSON / PNG / Standalone SVG)"],
  ["?", "Toggle this shortcut reference"],
];

export function renderHelpModal(modalEl) {
  clear(modalEl);
  if (!state.helpOpen) {
    modalEl.classList.add("hidden");
    return;
  }
  modalEl.classList.remove("hidden");
  const closeBtn = h("button", { class: "btn" }, "ESC");
  closeBtn.addEventListener("click", () => setState({ helpOpen: false }, "help"));

  const rows = [];
  for (const [key, desc] of SHORTCUTS) {
    rows.push(h("span", { style: { color: "#E59A2B" } }, key));
    rows.push(h("span", { style: { color: "#E6EAF0" } }, desc));
  }

  modalEl.appendChild(
    h(
      "div",
      { class: "modal-card" },
      h("div", { class: "modal-title" }, h("span", null, "KEYBOARD SHORTCUTS · OBSIDIAN DESK"), closeBtn),
      h("div", { class: "help-grid" }, ...rows)
    )
  );
}

export function bindKeyboard({ onSelectSymbol, onSelectTf, onStartScan, onGrab }) {
  document.addEventListener("keydown", (ev) => {
    const target = ev.target;
    const isInput =
      target &&
      (target.tagName === "INPUT" ||
        target.tagName === "TEXTAREA" ||
        target.tagName === "SELECT" ||
        target.isContentEditable);

    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
      ev.preventDefault();
      focusCommandBar();
      return;
    }

    if (ev.key === "Escape" && state.helpOpen) {
      ev.preventDefault();
      setState({ helpOpen: false }, "help");
      return;
    }

    if (isInput) return;

    if (ev.key === "/") {
      ev.preventDefault();
      focusCommandBar();
      return;
    }

    if (ev.key === "?") {
      ev.preventDefault();
      setState({ helpOpen: !state.helpOpen }, "help");
      return;
    }

    if (ev.key === "1") { setState({ tab: "eqs" }, "tab"); return; }
    if (ev.key === "2") { setState({ tab: "map" }, "tab"); return; }
    if (ev.key === "3") { setState({ tab: "transitions" }, "tab"); return; }

    if (ev.key === "ArrowDown" || ev.key === "j") {
      ev.preventDefault();
      const rows = getFilteredSortedRows();
      if (rows.length === 0) return;
      const curIdx = rows.findIndex((r) => r.symbol === state.selectedSymbol);
      const nextIdx = curIdx < 0 ? 0 : Math.min(rows.length - 1, curIdx + 1);
      onSelectSymbol(rows[nextIdx].symbol);
      return;
    }
    if (ev.key === "ArrowUp" || ev.key === "k") {
      ev.preventDefault();
      const rows = getFilteredSortedRows();
      if (rows.length === 0) return;
      const curIdx = rows.findIndex((r) => r.symbol === state.selectedSymbol);
      const prevIdx = curIdx <= 0 ? 0 : curIdx - 1;
      onSelectSymbol(rows[prevIdx].symbol);
      return;
    }

    const low = ev.key.toLowerCase();
    if (ev.shiftKey && low === "s") {
      ev.preventDefault();
      onStartScan();
      return;
    }
    if (low === "a") { setState({ activeOnly: !state.activeOnly }, "screener"); return; }
    if (low === "f") { setState({ agreeOnly: !state.agreeOnly }, "screener"); return; }
    if (low === "q") { setState({ hideDq: !state.hideDq }, "screener"); return; }
    if (low === "s") { setState({ sortTf: state.sortTf === "D" ? "W" : "D" }, "screener"); return; }
    if (low === "l") { setState({ showLogLog: !state.showLogLog }, "inspector"); return; }
    if (low === "c") { setState({ showCiBand: !state.showCiBand }, "inspector"); return; }
    if (low === "y" && state.tab === "map") {
      setState({ volcanoYMode: state.volcanoYMode === "z" ? "neglogp" : "z" }, "map");
      return;
    }
    if (low === "g") { onGrab(); return; }

    if (low === "d") { onSelectTf("D"); return; }
    if (low === "w") { onSelectTf("W"); return; }
    if (low === "m") { onSelectTf("M"); return; }
    if (low === "h" && state.experimental) { onSelectTf("1H"); return; }
  });
}
