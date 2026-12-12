# Design decisions

A running log: what was decided, why, and what else was considered.

---

## Phase 0: Setup

### D-001 `src/` layout
- **What:** code lives in `src/agent/`; it is installed into the venv in editable mode (`pip install -e .`).
- **Why:** with a flat layout, `import agent` in tests can pick up the local folder even if
  packaging is broken. With `src/`, tests import the *installed* package, so packaging
  bugs show up early.
- **Alternatives:** flat layout (simpler, but hides packaging mistakes).

### D-002 pip + venv instead of uv/poetry
- **What:** plain `python -m venv` and `pip`, with dependencies declared in `pyproject.toml`.
- **Why:** nothing extra to install; every reviewer already has it. The project is small.
- **Alternatives:** `uv` (much faster, real lockfile; worth revisiting for Docker in Phase 6),
  `poetry` (heavier, own config format).
- **Trade-off:** no lockfile, so installs are less reproducible. Mitigated by lower-bound pins
  now; a pinned `requirements.lock` can be added for Docker.

### D-003 Ruff for linting and formatting
- **What:** ruff with rule sets `E, F, I, B, UP`, line length 100; `ruff format` as formatter.
- **Why:** one fast tool replaces flake8 + isort + black. `B` (bugbear) catches real bugs
  such as mutable default arguments; `UP` keeps syntax modern for Python 3.11.
- **Alternatives:** flake8 + black + isort (three tools, three configs); stricter sets
  like `ALL` (too noisy for the value they add).

### D-004 GNU Make as the task runner (including on Windows)
- **What:** a `Makefile` with `setup / test / lint / format / run / eval / eval-holdout`;
  it detects Windows and uses `.venv\Scripts\python.exe` vs `.venv/bin/python`.
- **Why:** `make` is the convention reviewers expect, and it also works inside Docker/CI.
  Development machine is Windows, so GNU Make 4.4.1 is installed there via
  `winget install ezwinports.make` (chosen over `GnuWin32.Make` 3.81 from 2006: newer,
  and winget adds it to PATH automatically).
- **Alternatives:** a PowerShell `tasks.ps1` (Windows-only), `invoke`/`nox`/`just`
  (an extra dependency for little gain).

### D-005 Python 3.11 as the minimum and development version
- **What:** `requires-python = ">=3.11"`; the dev venv is created with Python 3.11.
- **Why:** developing on the *lowest* supported version means we cannot accidentally
  use newer-only features.

### D-006 Block network access in tests, in code
- **What:** an autouse pytest fixture in `tests/conftest.py` makes any socket connection
  raise an error.
- **Why:** the rule "tests never call real LLMs or APIs" is enforced automatically instead of
  relying on discipline. Tests stay fast, free and deterministic, and a missing fake
  fails loudly.
- **Alternatives:** `pytest-socket` plugin (same idea, but an extra dependency for ~10 lines
  of code); no guard (easy to leak a real API call into CI).

### D-007 LF line endings everywhere (`.gitattributes`)
- **What:** `* text=auto eol=lf`; only `.bat/.cmd/.ps1` keep CRLF; images/PDFs marked binary.
- **Why:** development is on Windows, where git would otherwise check files out with CRLF.
  A Makefile or shell script with CRLF breaks inside a Linux Docker container (Phase 6).
  A `.gitattributes` file is committed, so the rule applies to every clone, unlike each
  developer's own `core.autocrlf` setting.
- **Alternatives:** rely on `core.autocrlf` (per-machine, easy to get wrong).
