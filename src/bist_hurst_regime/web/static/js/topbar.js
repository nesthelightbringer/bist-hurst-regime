/** Global 30px topbar: brand, tab switches, live BIST funnel, XU100 snapshot, SCAN & GRAB. */

import { clear, h } from "./dom.js";
import { fmtPct } from "./format.js";
import { setState, state } from "./state.js";

export function renderTopbar(containerEl, { onStartScan, onGrab }) {
  clear(containerEl);

  const tabDefs = [
    { id: "eqs", key: "1", label: "EQS SCREENER" },
    { id: "map", key: "2", label: "MAP & VOLCANO" },
    { id: "transitions", key: "3", label: "TRANSITIONS" },
  ];
  const tabs = h(
    "nav",
    { class: "nav-tabs" },
    ...tabDefs.map((t) => {
      const btn = h(
        "button",
        { class: `tab-btn ${state.tab === t.id ? "active" : ""}`, "data-tab": t.id },
        h("span", { class: "kbd" }, t.key),
        t.label
      );
      btn.addEventListener("click", () => setState({ tab: t.id }, "tab"));
      return btn;
    })
  );

  const left = h(
    "div",
    { class: "topbar-group" },
    h("span", { class: "brand" }, "BIST·HURST"),
    h("span", { class: "vsep" }),
    tabs
  );

  // Funnel strip & cached XU100 snapshot
  const counts = state.results ? state.results.counts : null;
  const meta = state.results ? state.results.meta : null;
  const market = state.results ? state.results.market : null;

  const midNodes = [];
  if (counts) {
    midNodes.push(
      h(
        "div",
        { class: "funnel-strip" },
        h("span", { class: "funnel-val" }, `${counts.total}`),
        " BIST → ",
        h("span", { class: "funnel-val pers" }, `${counts.active}`),
        " ACT → ",
        h("span", { class: "funnel-val anti" }, `${counts.fdr}`),
        " FDR* → ",
        h("span", { class: "funnel-val dq" }, `${counts.dq}`),
        " DQ"
      )
    );
  } else {
    midNodes.push(h("span", { class: "mono val-muted", style: { fontSize: "10px" } }, "NO SCAN · PRESS Shift+S"));
  }

  if (meta && meta.stale) {
    midNodes.push(h("span", { class: "badge badge-stale", title: "Latest bar is older than most recent BIST session" }, "STALE"));
  }

  const uni = state.universe;
  if (uni && (uni.stale_warning || uni.refresh_due)) {
    const uniTitle =
      uni.stale_warning ||
      `Universe list (as_of=${uni.as_of || "unknown"}) is due for refresh; run SCAN or bist-hurst universe update`;
    midNodes.push(h("span", { class: "badge badge-stale", title: uniTitle }, "UNIVERSE STALE"));
  }

  if (market && market.xu100_close !== null) {
    const chgCls = market.chg_pct > 0 ? "dir-up" : market.chg_pct < 0 ? "dir-down" : "dir-flat";
    midNodes.push(
      h("span", { class: "vsep" }),
      h(
        "div",
        { class: "market-pill", title: `Cached XU100 (${market.bar_date})` },
        h("span", null, "XU100"),
        h("span", { class: "funnel-val" }, String(market.xu100_close)),
        market.chg_pct !== null ? h("span", { class: chgCls }, fmtPct(market.chg_pct)) : null
      )
    );
  }

  const running = state.activeJob && (state.activeJob.state === "queued" || state.activeJob.state === "running");
  const btnScan = h(
    "button",
    { class: "btn btn-accent", disabled: Boolean(running), title: "Start BIST100 Scan (Shift+S)" },
    running ? "SCANNING…" : "SCAN [⇧S]"
  );
  btnScan.addEventListener("click", () => onStartScan());

  const btnGrab = h("button", { class: "btn", title: "GRAB Snapshot (G)" }, "GRAB [G]");
  btnGrab.addEventListener("click", () => onGrab());

  const btnHelp = h("button", { class: "btn", title: "Keyboard Shortcuts (?)" }, "?");
  btnHelp.addEventListener("click", () => setState({ helpOpen: !state.helpOpen }, "help"));

  const right = h("div", { class: "topbar-group" }, ...midNodes, h("span", { class: "vsep" }), btnScan, btnGrab, btnHelp);

  containerEl.appendChild(left);
  containerEl.appendChild(right);
}
