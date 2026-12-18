"""Security, CSP, CSRF, static XSS sink audit, and vendored uPlot SHA-256 tests."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

STATIC_DIR = Path(__file__).resolve().parents[2] / "src" / "bist_hurst_regime" / "web" / "static"


def test_security_headers_and_no_cors(web_client: TestClient) -> None:
    resp = web_client.get("/")
    assert resp.status_code == 200
    assert "default-src 'self'" in resp.headers.get("content-security-policy", "")
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("referrer-policy") == "no-referrer"
    assert "access-control-allow-origin" not in {k.lower() for k in resp.headers}


def test_trusted_host_rejects_evil_host(web_client: TestClient) -> None:
    resp = web_client.get("/api/universe", headers={"Host": "evil.com"})
    assert resp.status_code == 400


def test_csrf_blocks_cross_origin_and_non_json_post(web_client: TestClient) -> None:
    # Cross-origin POST -> 403
    r_orig = web_client.post(
        "/api/scans",
        json={"index": "XU100", "timeframes": ["D"]},
        headers={"Origin": "https://evil.example"},
    )
    assert r_orig.status_code == 403

    # Form-encoded POST -> 415
    r_form = web_client.post(
        "/api/scans",
        content="index=XU100",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert r_form.status_code == 415


@pytest.mark.parametrize(
    "bad_sym",
    ["..", "A<script>", "THYAO;DROP", "TOOLONGSYMBOL", "X", "bad%00sym"],
)
def test_symbol_regex_rejects_malicious_inputs(web_client: TestClient, bad_sym: str) -> None:
    resp = web_client.get(f"/api/tickers/{bad_sym}")
    assert resp.status_code in (400, 404, 422)


def test_unknown_symbol_returns_404_and_bounds_return_422(web_client: TestClient) -> None:
    assert web_client.get("/api/tickers/ZZZZ").status_code == 404
    assert web_client.get("/api/tickers/THYAO?tf=1H").status_code == 422

    r_boot = web_client.post("/api/scans", json={"n_boot": 10})
    assert r_boot.status_code == 422
    r_win = web_client.post("/api/scans", json={"window": 12})
    assert r_win.status_code == 422


def test_static_js_has_no_forbidden_xss_sinks() -> None:
    forbidden = re.compile(
        r"\b(innerHTML|outerHTML|insertAdjacentHTML|eval)\b|document\.write|new\s+Function|\bon[a-z]+\s*="
    )
    js_files = [
        p for p in STATIC_DIR.rglob("*.js") if "vendor" not in p.parts
    ]
    assert len(js_files) >= 10
    violations: list[str] = []
    for path in js_files:
        text = path.read_text(encoding="utf-8")
        for line_no, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("//") or stripped.startswith("*"):
                continue
            if forbidden.search(line):
                violations.append(f"{path.relative_to(STATIC_DIR)}:{line_no}: {stripped}")
    assert not violations, "Forbidden XSS sinks found:\n" + "\n".join(violations)


def test_vendored_uplot_sha256_matches_manifest() -> None:
    uplot_dir = STATIC_DIR / "vendor" / "uplot"
    manifest = (uplot_dir / "VENDOR.md").read_text(encoding="utf-8")
    pattern = re.compile(r"\|\s*`([^`]+)`\s*\|\s*(\d+)\s*\|\s*`([a-f0-9]{64})`\s*\|")
    entries = pattern.findall(manifest)
    assert len(entries) == 3
    for fname, size_str, expected_sha in entries:
        data = (uplot_dir / fname).read_bytes()
        assert len(data) == int(size_str)
        actual_sha = hashlib.sha256(data).hexdigest()
        assert actual_sha == expected_sha, f"SHA-256 mismatch for {fname}"
