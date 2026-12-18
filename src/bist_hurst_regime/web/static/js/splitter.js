/** Zero-dependency pointer-event CSS Grid splitter with localStorage persistence. */

const STORAGE_KEY = "bhr_split_pct";

export function initSplitter(containerEl, gutterEl, onResize) {
  const saved = Number(window.localStorage.getItem(STORAGE_KEY));
  if (Number.isFinite(saved) && saved >= 30 && saved <= 80) {
    containerEl.style.setProperty("--split", `${saved}%`);
  }

  let dragging = false;

  gutterEl.addEventListener("pointerdown", (ev) => {
    dragging = true;
    gutterEl.classList.add("dragging");
    gutterEl.setPointerCapture(ev.pointerId);
    ev.preventDefault();
  });

  gutterEl.addEventListener("pointermove", (ev) => {
    if (!dragging) return;
    const rect = containerEl.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.min(80, Math.max(30, ((ev.clientX - rect.left) / rect.width) * 100));
    const rounded = Math.round(pct * 10) / 10;
    containerEl.style.setProperty("--split", `${rounded}%`);
    window.localStorage.setItem(STORAGE_KEY, String(rounded));
    if (onResize) onResize();
  });

  const endDrag = () => {
    if (!dragging) return;
    dragging = false;
    gutterEl.classList.remove("dragging");
    if (onResize) onResize();
  };

  gutterEl.addEventListener("pointerup", endDrag);
  gutterEl.addEventListener("pointercancel", endDrag);
}
