PYTHON := .venv/bin/python

.PHONY: setup test

setup:
	uv python install 3.12
	uv venv --managed-python --python 3.12 --seed .venv
	uv pip install --python $(PYTHON) -e ".[dev]"

# Re-sync first: an editable install does not pick up a dependency added to pyproject.toml.
test:
	uv pip install -q --python $(PYTHON) -e ".[dev]"
	$(PYTHON) -m pytest -q
