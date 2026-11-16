.PHONY: all env data analysis figures docs report test lint

RUN = PYTHONPATH=src uv run

all: env data analysis figures docs test

env:
	uv sync

data:
	$(RUN) python scripts/01_data.py
	$(RUN) python scripts/01b_plausible_rho.py

analysis: data
	$(RUN) python scripts/02_level1.py
	$(RUN) python scripts/02b_forest.py
	$(RUN) python scripts/03_simulation.py
	$(RUN) python scripts/03b_simulation_continuous.py
	$(RUN) python scripts/04_level2.py

figures: analysis
	$(RUN) python scripts/05_figures.py

# README.md and report/report.tex, filled with the numbers in results/.
docs: figures
	$(RUN) python scripts/06_report.py

# The PDF report; needs tectonic (https://tectonic-typesetting.github.io).
report: docs
	cd report && tectonic report.tex

test:
	$(RUN) pytest

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .
