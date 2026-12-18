/** Same-origin REST API client with AbortController support. */

async function requestJson(url, options = {}) {
  const resp = await fetch(url, options);
  if (resp.status === 204) return null;
  const text = await resp.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }
  if (!resp.ok) {
    const detail =
      data && typeof data.detail === "string"
        ? data.detail
        : data && data.detail && data.detail.error
          ? data.detail.error
          : `HTTP ${resp.status}`;
    const err = new Error(detail);
    err.status = resp.status;
    err.payload = data;
    throw err;
  }
  return data;
}

export function fetchUniverse() {
  return requestJson("/api/universe");
}

export function fetchResults(scanId = "latest") {
  return requestJson(`/api/results?scan_id=${encodeURIComponent(scanId)}`);
}

export function fetchHistory(limit = 50, symbol = null) {
  let url = `/api/history?limit=${encodeURIComponent(String(limit))}`;
  if (symbol) url += `&symbol=${encodeURIComponent(symbol)}`;
  return requestJson(url);
}

export function fetchTicker(symbol, { tf = "D,W,M", bars = 500, experimental = false, signal } = {}) {
  const qs = new URLSearchParams({
    tf,
    bars: String(bars),
    experimental: experimental ? "true" : "false",
  });
  return requestJson(`/api/tickers/${encodeURIComponent(symbol)}?${qs.toString()}`, { signal });
}

export function startScanJob(body) {
  return requestJson("/api/scans", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export function fetchScanJob(jobId) {
  return requestJson(`/api/scans/${encodeURIComponent(jobId)}`);
}

export function cancelScanJob(jobId) {
  return requestJson(`/api/scans/${encodeURIComponent(jobId)}`, {
    method: "DELETE",
  });
}
