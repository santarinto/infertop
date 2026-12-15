# Contributing

Thanks for helping improve infertop.

1. Open an issue or discussion for large changes before writing code.
2. Keep the read-only invariants intact: the monitor must never start, stop, signal, lock or write into a run directory. Do not execute or source run scripts.
3. Keep the core free of personal paths, hostnames, IPs, secrets and project-specific names. Project-specific formats belong in a profile under `src/infertop/profiles/`.
4. Add or update tests in `tests/` for behavior changes and update golden frames only when a layout change is intentional.
5. Run the checks before opening a pull request:

```bash
pip install -e ".[dev]"
ruff check .
mypy --check-untyped-defs src/infertop
python -m unittest discover -s tests -v
```

6. Write commit messages and code comments/docstrings in English. User-facing strings should be English by default and, when locale-specific, have a matching entry in `src/infertop/locales/`.
7. Never commit credentials, private logs, database files or machine-specific paths.

By contributing you agree that your contributions are licensed under the Apache License 2.0.
