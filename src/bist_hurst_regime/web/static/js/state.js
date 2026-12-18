/** Central observable desk state. */

const listeners = new Set();

export const state = {
  tab: "eqs",                // "eqs" | "map" | "transitions"
  universe: null,            // /api/universe payload
  results: null,             // /api/results payload (null if 204)
  history: null,             // /api/history payload
  selectedSymbol: null,
  inspectorTf: "D",
  inspectorData: null,       // /api/tickers/{sym} payload
  inspectorLoading: false,
  inspectorError: null,

  // EQS filters & sorting
  activeOnly: false,         // default false on 0-active days; auto-adjusted on load
  sectorFilter: "",
  agreeOnly: false,
  hideDq: false,
  sortTf: "D",
  sortCol: "abs_z",          // "abs_z" | "h" | "q" | "symbol"
  sortAsc: false,
  showLogLog: true,
  showCiBand: true,
  experimental: false,

  // MAP tab controls
  mapTf: "D",
  mapRightMode: "volcano",   // "volcano" | "forest"
  volcanoYMode: "z",         // "z" | "neglogp"

  // Scan job state
  activeJob: null,           // {job_id, state, done, total, phase, elapsed_s, ...}
  helpOpen: false,
  statusMsg: "Ready — press / for command bar or ? for keyboard shortcuts",
};

export function subscribe(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function emit(topic = "all") {
  for (const fn of listeners) {
    fn(topic, state);
  }
}

export function setState(patch, topic = "all") {
  Object.assign(state, patch);
  emit(topic);
}
