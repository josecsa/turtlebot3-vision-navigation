.PHONY: install test lint evaluate demo

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

# 20 random-start runs of 10 simulated minutes, final controller and two ablations
evaluate:
	colour-nav evaluate --runs 20 --minutes 10 --out results

demo:
	colour-nav animate --minutes 3 --out docs/demo.gif
