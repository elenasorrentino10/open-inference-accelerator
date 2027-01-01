# open-inference-accelerator
PY ?= python

.PHONY: install test lint figures demo-gif all clean

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests

figures:            ## regenerate docs/img/*.png and docs/results.json (fixed seed)
	$(PY) -m oia.figures > /dev/null

demo-gif: figures   ## needs Chrome + Node 22+; writes docs/img/demo.gif and the still diagram
	node demo/gif.mjs build/frames
	$(PY) demo/gif.py build/frames docs/img/demo.gif

all: lint test figures

clean:
	rm -rf build .pytest_cache
