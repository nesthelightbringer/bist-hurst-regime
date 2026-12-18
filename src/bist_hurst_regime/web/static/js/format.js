/** Strict tabular numeric & domain string formatters. */

export function fmtNum(val, digits = 3, signed = false) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  const str = val.toFixed(digits);
  if (signed && val > 0) return `+${str}`;
  return str;
}

export function fmtP(val) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  if (val < 0.001) return "<.001";
  return val.toFixed(3);
}

export function fmtPct(val) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  const sign = val > 0 ? "+" : "";
  return `${sign}${val.toFixed(2)}%`;
}

export function dirGlyph(sign) {
  if (sign === "UP") return { text: "▲", cls: "dir-up" };
  if (sign === "DOWN") return { text: "▼", cls: "dir-down" };
  if (sign === "FLAT") return { text: "·", cls: "dir-flat" };
  return { text: "—", cls: "dir-flat" };
}

export function formatBarDate(iso) {
  if (!iso) return "—";
  return String(iso).slice(0, 10);
}
