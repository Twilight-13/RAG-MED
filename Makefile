ifeq ($(OS),Windows_NT)
	SYS_PYTHON ?= python
	VENV_PYTHON := .venv/Scripts/python.exe
else
	SYS_PYTHON ?= python3
	VENV_PYTHON := .venv/bin/python
endif

.PHONY: install lint test ingest-sample ingest-full corpus-report

install:
	$(SYS_PYTHON) -c "import pathlib, venv; pathlib.Path('.venv').exists() or venv.create('.venv', with_pip=True)"
	"$(VENV_PYTHON)" -m pip install --upgrade pip
	"$(VENV_PYTHON)" -m pip install -e ".[dev]"

lint:
	"$(VENV_PYTHON)" -m ruff check .
	"$(VENV_PYTHON)" -m ruff format --check .

test:
	"$(VENV_PYTHON)" -m pytest -v

ingest-sample:
	"$(VENV_PYTHON)" -m evidence_desk ingest --config configs/medical.yaml --limit 20

ingest-full:
	"$(VENV_PYTHON)" -m evidence_desk ingest --config configs/medical.yaml

corpus-report:
	"$(VENV_PYTHON)" -m evidence_desk report --config configs/medical.yaml
