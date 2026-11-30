PYTHON ?= python

.PHONY: test lint format-check check

test:
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) -m pytest -v

lint:
	ruff check hypergrad tests

format-check:
	ruff format --check hypergrad tests

check: lint format-check test
