PY ?= python3
BIN := .venv/bin

.PHONY: setup check serve data train export evaluate gif

setup: $(BIN)/trees            ## Create the environment

$(BIN)/trees: pyproject.toml
	$(PY) -m venv .venv
	$(BIN)/pip install -q -e '.[dev]'
	touch $@

check: setup                   ## Lint and tests
	$(BIN)/ruff format --check .
	$(BIN)/ruff check .
	$(BIN)/python -m pytest
	node --test tests/*.test.mjs

serve: setup                   ## Open the demo at http://localhost:8000
	$(BIN)/python -m http.server --directory demo 8000

data: setup                    ## Fetch the photos on the list
	$(BIN)/trees download

evaluate: setup                ## Measure the network in the demo on the test photos
	$(BIN)/trees download test
	$(BIN)/trees evaluate

train: data                    ## Train the five recipes, choose one and convert it
	$(BIN)/pip install -q -e '.[train]'
	$(BIN)/trees train "frozen"
	$(BIN)/trees train "fine-tuned"
	$(BIN)/trees train "growing"
	$(BIN)/trees train "growing + mixup"
	$(BIN)/trees train "growing, twice the photos"
	$(BIN)/trees export

gif:                           ## Record the demo with headless Chrome
	cd scripts && npm ci --silent
	node scripts/record_demo.mjs
