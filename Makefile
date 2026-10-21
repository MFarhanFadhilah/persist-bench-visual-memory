# Developer shortcuts. The pod's environment is built by scripts/pod_setup.sh instead.
PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

.PHONY: help setup test lint format submodules rehearse

help:
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

setup: submodules ## local dev environment (no GPU): vmem + PersistBench + lint/test tools
	test -d $(VENV) || $(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -U pip
	$(BIN)/pip install -e extern/PersistBench -e ".[dev,metrics]"

test: ## run the test suite
	$(BIN)/pytest -q

lint: ## ruff lint (what CI runs)
	$(BIN)/ruff check .

format: ## fix what ruff can fix (formatting is per-file, not repo-wide)
	$(BIN)/ruff check --fix .

submodules: ## fetch the pinned extern needed for development
	git submodule update --init extern/PersistBench

rehearse: ## the whole sweep on this machine, with the weightless stand-in (no GPU, no weights)
	$(BIN)/python scripts/make_synthetic_case.py --out /tmp/vmem-rehearsal
	$(BIN)/python -m vmem.experiments.run --config configs/rehearse.yaml --yes
	$(BIN)/python -m vmem.analysis.ablation --config configs/rehearse.yaml
