# Contributing

Contributions that strengthen statistical rigor, BIST data-quality handling, or offline test coverage are welcome.

## Development Setup

```bash
git clone https://github.com/nesthelightbringer/bist-hurst-regime.git
cd bist-hurst-regime
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev,cli,web,yahoo]"
```

## Quality Gates

Every pull request must pass all offline checks:

```bash
ruff check src tests scripts
mypy src
pytest -m "not network and not slow"
```

When modifying estimators, null tables, or hysteresis parameters, also run the Monte Carlo synthetic validation suite:

```bash
pytest -m slow
bist-hurst validate --n 250 --m 500
```

## Guidelines

- Keep `src/bist_hurst_regime/core/` pure NumPy with zero I/O or network dependencies.
- Never commit raw Yahoo Finance price fixtures to the repository; use `synthetic.py` generators for tests.
- Keep `src/bist_hurst_regime/web/static/` zero-build, zero-CDN, and free of `innerHTML` / inline event handlers (verified by `tests/web/test_security_and_static.py`).
