# Works on Windows (GnuWin32 / cmd.exe) and on Linux/macOS.
# The venv layout differs per OS, so we pick the right paths once here.

ifeq ($(OS),Windows_NT)
    BOOTSTRAP_PY := py -3.11
    # Forward slashes + quotes: works whether make runs the line via cmd.exe or Git's sh.exe
    # (sh would treat backslashes as escapes: .venv\Scripts -> .venvScripts).
    PY := ".venv/Scripts/python.exe"
else
    BOOTSTRAP_PY := python3.11
    PY := .venv/bin/python
endif

.PHONY: setup test lint format smoke-llm run eval eval-holdout

setup:
	$(BOOTSTRAP_PY) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

# Manual check against the real LLM API(s): needs keys in .env and network access.
smoke-llm:
	$(PY) scripts/llm_smoke.py

run:
	@echo "Not implemented yet (Phase 3)."

eval:
	@echo "Not implemented yet (Phase 5)."

eval-holdout:
	@echo "Not implemented yet (Phase 5)."
