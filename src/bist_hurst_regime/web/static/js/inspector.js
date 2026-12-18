/**
 * Split Inspector pane: hero KPI strip, TF switcher [D][W][M][1H], DQ quarantine banner,
 * uPlot rolling H*(t) chart, 3-estimator concordance ruler, collapsible SVG log-log fit,
 * and recent bar-dated Schmitt transitions.
 */

import { renderLogLogChart } from "./charts/loglog.js";
import { destroyRollingChart, renderRollingChart, resizeRollingChart } from "./charts/rolling.js";
import { clear, h, regimeBadgeClass } from "./dom.js";
import { dirGlyph, fmtNum, fmtP } from "./format.js";
import { setState, state } from "./state.js";

let lastRollingBox = null;
let lastLogLogSvg = null;

export function getLastLogLogSvg() {
  return lastLogLogSvg;
}

export function resizeInspectorCharts() {
  if (lastRollingBox) {
    resizeRollingChart(lastRollingBox);
  }
}

export function renderInspector(containerEl, { onSelectTf }) {
  destroyRollingChart();
  clear(containerEl);
  lastRollingBox = null;
  lastLogLogSvg = null;

  const tfs = state.experimental ? ["D", "W", "M", "1H"] : ["D", "W", "M"];
  const tfBtns = tfs.map((tf) => {
    const active = state.inspectorTf === tf;
    const btn = h(
      "button",
      { class: `btn ${active ? "btn-active" : ""}` },
      tf === "1H" ? "1H · EXP" : tf
    );
    btn.addEventListener("click", () => onSelectTf(tf));
    return btn;
  });

  const btnCi = h(
    "button",
    { class: `btn ${state.showCiBand ? "btn-active" : ""}`, title: "Toggle ±1.96σ0 Null Band (C)" },
    "CI [C]"
  );
  btnCi.addEventListener("click", () => setState({ showCiBand: !state.showCiBand }, "inspector"));

  const btnLog = h(
    "button",
    { class: `btn ${state.showLogLog ? "btn-active" : ""}`, title: "Toggle Log-Log Fit (L)" },
    "LOG-LOG [L]"
  );
  btnLog.addEventListener("click", () => setState({ showLogLog: !state.showLogLog }, "inspector"));

  containerEl.appendChild(
    h(
      "div",
      { class: "pane-toolbar" },
      h("span", { class: "pane-title" }, "INSPECTOR"),
      ...tfBtns,
      h("span", { class: "vsep" }),
      btnCi,
      btnLog
    )
  );

  const body = h("div", { class: "inspector-body" });
  containerEl.appendChild(body);

  if (!state.selectedSymbol) {
    body.appendChild(
      h(
        "div",
        { class: "empty-box" },
        h("strong", null, "NO SYMBOL SELECTED"),
        "Click a row, use ↑/↓ keys, or press / and type a ticker (e.g. THYAO)."
      )
    );
    return;
  }

  if (state.inspectorLoading) {
    body.appendChild(
      h("div", { class: "empty-box" }, `Loading ${state.selectedSymbol} (${state.inspectorTf})…`)
    );
    return;
  }

  if (state.inspectorError) {
    body.appendChild(
      h(
        "div",
        { class: "empty-box" },
        h("strong", null, `ERROR · ${state.selectedSymbol}`),
        state.inspectorError
      )
    );
    return;
  }

  const data = state.inspectorData;
  if (!data || data.symbol !== state.selectedSymbol) {
    body.appendChild(h("div", { class: "empty-box" }, `Awaiting data for ${state.selectedSymbol}…`));
    return;
  }

  const tfPayload = data.timeframes ? data.timeframes[state.inspectorTf] : null;
  const sig = tfPayload ? tfPayload.signal : null;

  // Hero header
  const sectorLabel = [data.main_sector, data.sub_sector].filter(Boolean).join(" / ") || "BIST";
  const regBadge = sig
    ? h("span", { class: regimeBadgeClass(sig.regime) }, `${sig.regime} · ${sig.conf}`)
    : h("span", { class: "badge badge-insuff" }, "NO DATA");

  const head = h(
    "div",
    { class: "inspector-head" },
    h(
      "div",
      { class: "inspector-title-row" },
      h(
        "div",
        null,
        h("span", { class: "hero-sym" }, data.symbol),
        h("span", { class: "hero-name" }, data.name)
      ),
      regBadge
    ),
    h(
      "div",
      { class: "inspector-title-row mono", style: { fontSize: "10px", color: "#9BA4B0" } },
      h("span", null, `${sectorLabel} · TF=${state.inspectorTf} · Bar=${sig ? sig.bar_date : "—"} · N=${sig ? sig.n : "—"}`),
      sig && sig.fdr ? h("span", { class: "badge badge-fdr" }, "FDR*") : null
    )
  );
  body.appendChild(head);

  // DQ quarantine banner
  if (tfPayload && tfPayload.dq && tfPayload.dq.level !== "good") {
    const isLow = tfPayload.dq.level === "low";
    body.appendChild(
      h(
        "div",
        { class: `dq-banner ${isLow ? "low" : ""}` },
        h("strong", null, isLow ? "[! DQ QUARANTINE]" : "[! DQ WARN]"),
        h("span", null, (tfPayload.dq.flags || []).join(", ") || tfPayload.dq.level)
      )
    );
  }

  if (!tfPayload || !sig) {
    body.appendChild(
      h(
        "div",
        { class: "empty-box" },
        h("strong", null, "INSUFFICIENT CLOSED BARS"),
        `No valid ${state.inspectorTf} series available for ${data.symbol}.`
      )
    );
    return;
  }

  // 4-KPI strip
  const nom = dirGlyph(sig.nom_sign);
  const rel = dirGlyph(sig.rel_sign);
  body.appendChild(
    h(
      "div",
      { class: "kpi-grid" },
      h(
        "div",
        { class: "kpi-cell" },
        h("div", { class: "kpi-label" }, "H* (DFA-1)"),
        h("div", { class: "kpi-value" }, fmtNum(sig.h, 3)),
        h("div", { class: "mono val-muted", style: { fontSize: "9px" } }, `[${fmtNum(sig.ci_lo, 2)}, ${fmtNum(sig.ci_hi, 2)}]`)
      ),
      h(
        "div",
        { class: "kpi-cell" },
        h("div", { class: "kpi-label" }, "z-score / p_wild"),
        h("div", { class: "kpi-value" }, fmtNum(sig.z, 2, true)),
        h("div", { class: "mono val-muted", style: { fontSize: "9px" } }, `pw=${fmtP(sig.p_wild)} · pg=${fmtP(sig.p_gauss)}`)
      ),
      h(
        "div",
        { class: "kpi-cell" },
        h("div", { class: "kpi-label" }, "R/S* · GHE2"),
        h("div", { class: "kpi-value" }, `${fmtNum(sig.h_rs, 2)} / ${fmtNum(sig.ghe2, 2)}`),
        h("div", { class: "mono val-muted", style: { fontSize: "9px" } }, sig.agree ? "3/3 ALIGNED" : "ESTIMATORS SPLIT")
      ),
      h(
        "div",
        { class: "kpi-cell" },
        h("div", { class: "kpi-label" }, "Direction (Nom / Rel)"),
        h(
          "div",
          { class: "kpi-value" },
          h("span", { class: nom.cls }, `${nom.text} `),
          h("span", { class: "val-muted" }, "/ "),
          h("span", { class: rel.cls }, rel.text)
        ),
        h("div", { class: "mono val-muted", style: { fontSize: "9px" } }, `vs XU100 (${sig.rel_sign || "—"})`)
      )
    )
  );

  // Rolling H*(t) uPlot section
  const rollingBox = h("div", { class: "chart-box" });
  lastRollingBox = rollingBox;
  body.appendChild(
    h(
      "div",
      { class: "section-block" },
      h(
        "div",
        { class: "section-head" },
        h("span", { class: "section-title" }, `ROLLING H*(t) · ±1.96σ0 NULL BAND & SCHMITT HYSTERESIS`),
        h("span", { class: "mono val-muted", style: { fontSize: "9px" } }, `σ0=${fmtNum(tfPayload.bands.sigma0, 3)} · k=${tfPayload.bands.k_confirm}`)
      ),
      rollingBox
    )
  );
  // Defer uPlot mount until attached to layout
  requestAnimationFrame(() => {
    if (rollingBox.isConnected) {
      renderRollingChart(rollingBox, tfPayload, { showCiBand: state.showCiBand });
    }
  });

  // Collapsible Log-Log F(s) vs s section
  if (state.showLogLog) {
    const logBox = h("div", { class: "chart-box", style: { minHeight: "172px" } });
    body.appendChild(
      h(
        "div",
        { class: "section-block" },
        h(
          "div",
          { class: "section-head" },
          h("span", { class: "section-title" }, "DFA-1 LOG-LOG POWER LAW · F(s) vs s"),
          h("span", { class: "mono val-muted", style: { fontSize: "9px" } }, `R²=${fmtNum(sig.r2, 3)}`)
        ),
        logBox
      )
    );
    requestAnimationFrame(() => {
      if (logBox.isConnected) {
        lastLogLogSvg = renderLogLogChart(logBox, tfPayload);
      }
    });
  }

  // 3-Estimator concordance table
  const est = tfPayload.estimators || {};
  body.appendChild(
    h(
      "div",
      { class: "section-block" },
      h("div", { class: "section-head" }, h("span", { class: "section-title" }, "ESTIMATOR CONCORDANCE")),
      h("div", { class: "est-ruler-row" }, h("span", null, "DFA-1 (bias-corr / raw)"), h("span", { class: "num" }, `${fmtNum(est.h_dfa, 4)} / ${fmtNum(est.h_dfa_raw, 4)}`)),
      h("div", { class: "est-ruler-row" }, h("span", null, "Anis-Lloyd R/S (H* / z)"), h("span", { class: "num" }, `${fmtNum(est.h_rs, 4)} / ${fmtNum(est.z_rs, 2, true)}`)),
      h("div", { class: "est-ruler-row" }, h("span", null, "GHE demeaned (q=1 / q=2)"), h("span", { class: "num" }, `${fmtNum(est.ghe1, 4)} / ${fmtNum(est.ghe2, 4)}`))
    )
  );

  // Recent transitions in rolling history
  const trans = tfPayload.transitions || [];
  const transNodes =
    trans.length > 0
      ? trans.slice(0, 8).map((tr) =>
          h(
            "div",
            { class: "trans-mini-row" },
            h("span", { class: "val-muted" }, tr.bar_date),
            h("span", null, `${tr.from} → ${tr.to}`),
            h("span", null, `H*=${fmtNum(tr.h, 3)} z=${fmtNum(tr.z, 2, true)}`)
          )
        )
      : [h("div", { class: "mono val-muted", style: { fontSize: "10px" } }, "No Schmitt regime transitions in window.")];

  body.appendChild(
    h(
      "div",
      { class: "section-block" },
      h("div", { class: "section-head" }, h("span", { class: "section-title" }, `SCHMITT TRANSITIONS (${trans.length})`)),
      ...transNodes
    )
  );

  // Warnings / notes if present
  const notes = [...(sig.conf_notes || []), ...(sig.warnings || [])];
  if (notes.length > 0) {
    body.appendChild(
      h(
        "div",
        { class: "section-block" },
        h("div", { class: "section-head" }, h("span", { class: "section-title" }, "DIAGNOSTIC NOTES")),
        h("div", { class: "mono val-muted", style: { fontSize: "10px" } }, notes.join(" · "))
      )
    );
  }
}
