# Progress Log: Solar Flare Forecast Prototype

This file documents the step-by-step progress, decisions, verified interface names, and human-action items following the format specified in `AGENTS.md`.

---

## T0: Scaffold (2026-10-01)
- What was done:
  - Created repository structure: `configs/`, `data/` (raw, interim, processed), `artifacts/`, `src/solarflare/` (data, models, training, evaluation, serving, ui), `scripts/`, `tests/`.
  - Configured project dependencies in `pyproject.toml` including PyTorch, torchvision, SunPy, drms, Astropy, XGBoost, Streamlit, FastAPI, Pydantic v2, pytest, and ruff.
  - Implemented Makefile with targets: `setup`, `data`, `baseline`, `deep`, `eval`, `api`, `ui`, `test`, `lint`.
  - Added `.gitignore` ignoring virtual environments, `data/`, `artifacts/`, `.env`, and Python caches.
  - Added `.env.example` defining environment variables (`JSOC_EMAIL`, port, log levels).
  - Implemented typed configuration loaders in `src/solarflare/config.py` using Pydantic v2 with strict unknown key forbidding (`extra='forbid'`).
  - Implemented logging utility in `src/solarflare/logging_utils.py`.
  - Created initial configurations: `configs/data.yaml`, `configs/baseline.yaml`, `configs/deep.yaml`.
  - Added config validation test suite in `tests/test_config.py`.
  - Ran `make setup`, `make lint`, and `make test`.
- Commands run and outcomes:
  - `uv venv --python 3.11 .venv`: Created Python 3.11 virtual environment.
  - `make setup`: Successfully resolved and installed 152 packages (including PyTorch, SunPy, Astropy, etc.).
  - `make lint`: All ruff lint and import checks passed.
  - `make test`: All 5 test cases passed.
- Verified/corrected external names (series, keywords, endpoints):
  - Initial configuration established `hmi.sharp_cea_720s` and candidate SHARP parameters list to be validated against JSOC in T1.
- Decisions taken (and defaults used):
  - Used Python 3.11 with `uv` for package management and virtual environment.
- Blockers needing human action:
  - None at this stage. (In T1, JSOC email registration will be checked).
- Next task:
  - T1: Data access smoke test (`jsoc.py` and `goes.py`).

