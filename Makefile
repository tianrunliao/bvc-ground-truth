PYTHON ?= python
# Set e.g. TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu to install CPU-only torch first.
TORCH_INDEX_URL ?=
CODE := src tests scripts

.PHONY: install lint format typecheck test check verify reproduce train data clean

install:  ## Install the package with development tools
ifneq ($(TORCH_INDEX_URL),)
	$(PYTHON) -m pip install torch --index-url $(TORCH_INDEX_URL)
endif
	$(PYTHON) -m pip install -e ".[dev]"

lint:  ## Ruff lint and format check
	$(PYTHON) -m ruff check $(CODE)
	$(PYTHON) -m ruff format --check $(CODE)

format:  ## Apply ruff fixes and formatting
	$(PYTHON) -m ruff check --fix $(CODE)
	$(PYTHON) -m ruff format $(CODE)

typecheck:  ## Static type checking
	$(PYTHON) -m mypy

test:  ## Run the unit tests
	$(PYTHON) -m pytest

check: lint typecheck test verify  ## Everything CI runs

verify:  ## Render every paper table from the stored result files and compare with paper/tables
	$(PYTHON) scripts/verify_outputs.py

reproduce:  ## Steps 7-14: result files and figures from the data and the per-bar predictions, then verify
	$(PYTHON) -m orderflow.report
	$(PYTHON) -m orderflow.report2
	$(PYTHON) -m orderflow.report3
	$(PYTHON) -m orderflow.report4 A9 A10 A11 A13 A14 A12 A16 A18 A19 A20 A21
	$(PYTHON) -m orderflow.report5
	$(PYTHON) -m orderflow.report6 C1 C3 C4 C5
	$(PYTHON) -m orderflow.report7
	$(PYTHON) -m orderflow.report8
	$(PYTHON) -m orderflow.jfm_figures
	$(PYTHON) -m orderflow.frl_figures
	$(PYTHON) scripts/verify_outputs.py

train:  ## Steps 2-6: training and per-bar predictions (needs the data)
	$(PYTHON) -m orderflow.run train
	$(PYTHON) -m orderflow.run select_df
	$(PYTHON) -m orderflow.run predict
	$(PYTHON) -m orderflow.run train2
	$(PYTHON) -m orderflow.run predict2

data:  ## Step 1: about 13 GB from data.binance.vision (the REST spot klines are separate: README, Data)
	$(PYTHON) scripts/broad_universe_data.py download --file-threads 4 --rate 8
	$(PYTHON) scripts/broad_universe_data.py build
	$(PYTHON) scripts/minute_universe_data.py plan --top-n 30
	$(PYTHON) scripts/minute_universe_data.py download --top-n 30 --file-threads 4 --rate 8
	$(PYTHON) scripts/spot_minute_data.py
	$(PYTHON) scripts/aggtrades_check.py

clean:  ## Remove caches and build artefacts
	rm -rf build dist src/*.egg-info .pytest_cache .mypy_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
