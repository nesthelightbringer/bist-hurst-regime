/**
 * Bloomberg-style command bar (/ or Ctrl+K) with ticker/sector autocomplete and strict grammar:
 *   THYAO [D|W|M] | XBANK / XUMAL | ALL | ACTIVE | SCAN [XU030|XU050|XU100] [D,W] | GRAB | HELP
 */

import { clear, h } from "./dom.js";
import { setState, state } from "./state.js";

let inputEl = null;

export function focusCommandBar() {
  if (inputEl) {
    inputEl.focus();
    inputEl.select();
  }
}

export function renderCmdbar(containerEl, { onSelectSymbol, onStartScan, onCancelJob, onGrab }) {
  clear(containerEl);

  const promptEl = h("span", { class: "cmd-prompt" }, ">");
  const inp = h("input", {
    id: "cmd-input",
    class: "cmd-input",
    type: "text",
    placeholder: "THYAO W · XBANK · ALL · ACTIVE · SCAN XU030 D,W · GRAB · HELP  [/]",
    autocomplete: "off",
    spellcheck: "false",
    "aria-label": "Terminal command bar",
  });
  inputEl = inp;

  const feedbackEl = h("span", { class: "cmd-feedback" }, "");
  const suggestEl = h("div", { class: "cmd-suggest hidden" });

  const setFeedback = (msg, isErr = false) => {
    feedbackEl.textContent = msg;
    feedbackEl.className = isErr ? "cmd-feedback err" : "cmd-feedback";
  };

  const getSymbols = () =>
    state.universe && Array.isArray(state.universe.constituents)
      ? state.universe.constituents
      : [];

  const getSectors = () => {
    const out = new Set();
    if (state.universe && state.universe.sectors) {
      for (const [m, subs] of Object.entries(state.universe.sectors)) {
        out.add(m);
        for (const s of Object.keys(subs)) {
          if (s !== "OTHER") out.add(s);
        }
      }
    }
    return out;
  };

  const hideSuggest = () => suggestEl.classList.add("hidden");

  const updateSuggest = () => {
    const q = inp.value.trim().toUpperCase();
    clear(suggestEl);
    if (!q || q.includes(" ")) {
      hideSuggest();
      return;
    }
    const matches = getSymbols()
      .filter((c) => c.symbol.startsWith(q) || c.name.toUpperCase().includes(q))
      .slice(0, 8);
    if (matches.length === 0) {
      hideSuggest();
      return;
    }
    for (const m of matches) {
      const item = h(
        "div",
        { class: "cmd-suggest-item" },
        h("span", null, m.symbol),
        h("span", { class: "val-muted" }, m.sub_sector || m.main_sector || m.name.slice(0, 18))
      );
      item.addEventListener("mousedown", (ev) => {
        ev.preventDefault();
        inp.value = "";
        hideSuggest();
        onSelectSymbol(m.symbol);
        inp.blur();
      });
      suggestEl.appendChild(item);
    }
    suggestEl.classList.remove("hidden");
  };

  const execute = (raw) => {
    const parts = raw.trim().toUpperCase().split(/\s+/).filter(Boolean);
    if (parts.length === 0) return;

    const cmd = parts[0];
    if (cmd === "HELP") {
      setState({ helpOpen: true }, "help");
      setFeedback("Opened help");
      return;
    }
    if (cmd === "GRAB") {
      onGrab();
      setFeedback("Snapshot exported");
      return;
    }
    if (cmd === "ALL") {
      setState({ activeOnly: false, sectorFilter: "", agreeOnly: false, hideDq: false, tab: "eqs" }, "all");
      setFeedback("Showing all 100 tickers");
      return;
    }
    if (cmd === "ACTIVE") {
      setState({ activeOnly: true, tab: "eqs" }, "all");
      setFeedback("Filtered to active regimes");
      return;
    }
    if (cmd === "MAP") {
      setState({ tab: "map" }, "tab");
      return;
    }
    if (cmd === "SCAN") {
      const idx = parts[1] && ["XU100", "XU050", "XU030"].includes(parts[1]) ? parts[1] : "XU100";
      const tfArg = parts[2] || (parts[1] && !["XU100", "XU050", "XU030"].includes(parts[1]) ? parts[1] : "D,W");
      const tfs = tfArg.split(",").filter((x) => ["D", "W", "M"].includes(x));
      if (tfs.length === 0) {
        setFeedback(`Invalid SCAN timeframes: ${tfArg}`, true);
        return;
      }
      onStartScan({ index: idx, timeframes: tfs });
      setFeedback(`Submitted SCAN ${idx} ${tfs.join(",")}`);
      return;
    }

    const sectors = getSectors();
    if (sectors.has(cmd)) {
      setState({ sectorFilter: cmd, tab: "eqs" }, "all");
      setFeedback(`Filtered sector: ${cmd}`);
      return;
    }

    const cleanSym = cmd.endsWith(".IS") ? cmd.slice(0, -3) : cmd;
    const known = new Set(getSymbols().map((c) => c.symbol));
    known.add("XU100");
    if (known.has(cleanSym)) {
      const tf = parts[1] && ["D", "W", "M", "1H"].includes(parts[1]) ? parts[1] : null;
      if (tf === "1H" && !state.experimental) {
        setFeedback("1H requires experimental mode", true);
        return;
      }
      onSelectSymbol(cleanSym, tf);
      setFeedback(`Loaded ${cleanSym}${tf ? ` (${tf})` : ""}`);
      return;
    }

    setFeedback(`Unknown command or symbol: ${cmd}`, true);
  };

  inp.addEventListener("input", updateSuggest);
  inp.addEventListener("blur", () => setTimeout(hideSuggest, 120));
  inp.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      hideSuggest();
      inp.blur();
      ev.preventDefault();
    } else if (ev.key === "Enter") {
      hideSuggest();
      execute(inp.value);
      inp.value = "";
      inp.blur();
      ev.preventDefault();
    }
  });

  containerEl.appendChild(promptEl);
  containerEl.appendChild(inp);
  containerEl.appendChild(feedbackEl);
  containerEl.appendChild(suggestEl);

  // Live background scan progress strip
  if (state.activeJob) {
    const j = state.activeJob;
    const running = j.state === "queued" || j.state === "running";
    const pct = j.total > 0 ? Math.min(100, Math.round((j.done / j.total) * 100)) : 0;
    const fill = h("div", { class: "progress-fill", style: { width: `${pct}%` } });
    const label = running
      ? `${j.phase} (${j.done}/${j.total}) · ${j.elapsed_s}s`
      : j.state === "done"
        ? `Scan done (${j.elapsed_s}s)`
        : j.state === "failed"
          ? `Scan failed: ${j.error || "error"}`
          : `Scan ${j.state}`;

    const jobStrip = h("div", { class: "job-strip" }, h("span", null, label));
    if (running) {
      jobStrip.appendChild(h("div", { class: "progress-track" }, fill));
      const cancelBtn = h("button", { class: "btn btn-danger" }, "CANCEL");
      cancelBtn.addEventListener("click", () => onCancelJob(j.job_id));
      jobStrip.appendChild(cancelBtn);
    }
    containerEl.appendChild(jobStrip);
  }
}
