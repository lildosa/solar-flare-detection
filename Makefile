VENV ?= .venv
PYTHON ?= $(VENV)/bin/python
UVP ?= $(shell which uv 2>/dev/null || echo $(HOME)/.local/bin/uv)

.PHONY: setup data baseline deep eval api ui test lint clean

setup:
	@if [ ! -d "$(VENV)" ]; then \
		$(UVP) venv --python 3.11 $(VENV); \
	fi
	$(UVP) pip install --python $(PYTHON) -e ".[dev]"

data:
	$(PYTHON) scripts/build_dataset.py --config configs/data.yaml

baseline:
	$(PYTHON) scripts/train_baseline.py --config configs/baseline.yaml

deep:
	$(PYTHON) scripts/train_deep.py --config configs/deep.yaml

eval:
	$(PYTHON) scripts/evaluate.py --model $(MODEL)

api:
	$(VENV)/bin/uvicorn solarflare.serving.api:app --reload

ui:
	$(VENV)/bin/streamlit run src/solarflare/ui/app.py

test:
	$(VENV)/bin/pytest -q

lint:
	$(VENV)/bin/ruff check .

clean:
	rm -rf __pycache__ .pytest_cache .ruff_cache build dist *.egg-info
