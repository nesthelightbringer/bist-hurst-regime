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

## Automated Universe Updates

`.github/workflows/update-universe.yml` runs on a schedule during Borsa İstanbul's quarterly index review windows (days 1–5 of Jan, Apr, Jul, Oct) and on the 15th of each month for interim changes, as well as via manual `workflow_dispatch`.

- **Force-pushed bot branch:** When packaged constituent data changes, the workflow commits the updated files under `src/bist_hurst_regime/universe/data` and **force-pushes** to `automation/universe-update`, opening or updating a single pull request. Do not base manual feature branches on `automation/universe-update`.
- **60-day schedule inactivity pause:** GitHub automatically disables scheduled workflows in public repositories after 60 days without repository activity. If the repository is quiet for two months, re-enable the workflow in **Actions → Update BIST universe** (or trigger `workflow_dispatch` manually) before the next quarterly rollover.
