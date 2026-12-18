/**
 * Safe DOM & SVG construction utilities (ZERO innerHTML / ZERO inline handlers).
 * All SVG colors use literal hex values so GRAB-exported SVGs render identically standalone.
 */

export const SVG_NS = "http://www.w3.org/2000/svg";

export const PALETTE = Object.freeze({
  canvas: "#0A0C0F",
  panel: "#101318",
  header: "#161B22",
  border: "#222933",
  borderStrong: "#303947",
  textPrimary: "#E6EAF0",
  textSecondary: "#9BA4B0",
  textMuted: "#5C6675",
  pers: "#E59A2B",
  persBg: "#2E210C",
  anti: "#38BDF8",
  antiBg: "#0E2534",
  nomem: "#5C6675",
  dirUp: "#22C58B",
  dirDown: "#E5484D",
  dqLow: "#E5484D",
  dqWarn: "#D99B26",
  steel: "#4C8EDA",
});

const ALLOWED_HTML_ATTRS = new Set([
  "id",
  "class",
  "title",
  "type",
  "value",
  "placeholder",
  "disabled",
  "role",
  "tabindex",
  "colspan",
  "autocomplete",
  "spellcheck",
  "aria-label",
  "aria-orientation",
  "aria-modal",
  "aria-selected",
  "data-sym",
  "data-tf",
  "data-tab",
  "data-sort",
]);

export function clear(el) {
  while (el.firstChild) {
    el.removeChild(el.firstChild);
  }
  return el;
}

export function h(tag, attrs = null, ...children) {
  const el = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k.startsWith("on")) {
        throw new Error(`Inline event attribute forbidden: ${k}`);
      }
      if (k === "style" && typeof v === "object") {
        for (const [sk, sv] of Object.entries(v)) {
          el.style[sk] = String(sv);
        }
        continue;
      }
      if (k === "dataset" && typeof v === "object") {
        for (const [dk, dv] of Object.entries(v)) {
          el.dataset[dk] = String(dv);
        }
        continue;
      }
      if (!ALLOWED_HTML_ATTRS.has(k) && !k.startsWith("data-")) {
        continue;
      }
      if (v === true) {
        el.setAttribute(k, "");
      } else {
        el.setAttribute(k, String(v));
      }
    }
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    if (child instanceof Node) {
      el.appendChild(child);
    } else {
      el.appendChild(document.createTextNode(String(child)));
    }
  }
  return el;
}

export function s(tag, attrs = null, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined) continue;
      if (k.startsWith("on")) {
        throw new Error(`Inline SVG handler forbidden: ${k}`);
      }
      el.setAttribute(k, String(v));
    }
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    if (child instanceof Node) {
      el.appendChild(child);
    } else {
      el.appendChild(document.createTextNode(String(child)));
    }
  }
  return el;
}

export function regimeColor(regime) {
  if (regime === "PERSISTENT") return PALETTE.pers;
  if (regime === "ANTI_PERSISTENT") return PALETTE.anti;
  if (regime === "INSUFFICIENT") return PALETTE.dqLow;
  return PALETTE.nomem;
}

export function regimeBadgeClass(regime) {
  if (regime === "PERSISTENT") return "badge badge-pers";
  if (regime === "ANTI_PERSISTENT") return "badge badge-anti";
  if (regime === "INSUFFICIENT") return "badge badge-insuff";
  return "badge badge-nomem";
}

export function regimeShort(regime) {
  if (regime === "PERSISTENT") return "PERS";
  if (regime === "ANTI_PERSISTENT") return "ANTI";
  if (regime === "INSUFFICIENT") return "INSUF";
  return "NULL";
}
