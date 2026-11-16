.PHONY: all env data analysis figures test lint

RUN = uv run

all: env data analysis figures test

env:
	uv sync

data:
	$(RUN) python scripts/01_data.py
	$(RUN) python scripts/01b_plausible_rho.py

analysis: data

figures: analysis

test:
	$(RUN) pytest

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .
