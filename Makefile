.PHONY: test run bench stress clean

PYTHON ?= python

test:
	$(PYTHON) -m pytest -v

run:
	$(PYTHON) -m pytest -v && $(PYTHON) -m src.cli run-all

bench:
	$(PYTHON) -m src.cli bench --ticks 10000 --seed 42

stress:
	$(PYTHON) -m src.cli stress --config data/tournament_stress.json

clean:
	rm -rf .pytest_cache __pycache__ src/__pycache__ src/mm_engine/__pycache__ tests/__pycache__ .coverage
