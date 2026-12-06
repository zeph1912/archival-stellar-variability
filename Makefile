PYTHON ?= python3
.PHONY: all figures
all:
	$(PYTHON) reproduce.py
figures:
	$(PYTHON) reproduce.py --figures-only
