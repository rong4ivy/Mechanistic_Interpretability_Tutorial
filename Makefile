PY ?= python
DECKS := $(wildcard slides/[0-9][0-9]_*.md)

.PHONY: test lint-slides slides notebooks links
test:
	$(PY) -m pytest -m "not slow"
	$(PY) -m pytest -m slow
lint-slides:
	$(PY) scripts/check_slides.py slides/
slides: lint-slides
	$(PY) scripts/build_slides.py $(DECKS)
notebooks:
	$(PY) -m pytest --nbmake --nbmake-timeout=900 notebooks/*/core.ipynb notebooks/*/solutions.ipynb

links:
	$(PY) scripts/check_links.py
