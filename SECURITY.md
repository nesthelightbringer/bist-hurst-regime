# Security Policy

## Local-First Design

`bist-hurst serve` is designed strictly as a **local single-user research dashboard**:

- Default bind host is `127.0.0.1` (loopback only). Binding to non-loopback addresses requires explicitly passing `--allow-remote` and prints a warning because no authentication layer is provided.
- **No CORS headers** are emitted.
- `TrustedHostMiddleware` defends against DNS rebinding (`127.0.0.1`, `localhost`, `[::1]`).
- State-mutating endpoints (`POST`, `DELETE`) enforce `Content-Type: application/json` and reject cross-origin `Origin` headers (`403`).
- Strict Content Security Policy: `default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'`.
- Zero external CDN or font requests; vendored `uPlot` integrity is pinned via SHA-256 in `src/bist_hurst_regime/web/static/vendor/uplot/VENDOR.md` and verified in CI.
- All frontend DOM rendering uses `textContent` and `createElementNS` (no `innerHTML` / `eval`), enforced by an automated static sink test (`tests/web/test_security_and_static.py`).

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories rather than opening a public issue.
