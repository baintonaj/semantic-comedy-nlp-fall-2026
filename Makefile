# Shortcuts for the Python version of the project. Run "make" to see them.
PYTHON := .venv/bin/python

.PHONY: help all setup download run notes retrain

help:   ## list the commands
	@grep -E '^[a-z-]+:.*## ' Makefile | sed 's/:.*## /\t/'

all: setup download run notes   ## set up, download HateBERT, run everything, copy results to ../result_notes/

setup:   ## make .venv and install the packages
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt

download:   ## download HateBERT once (about 440 MB)
	$(PYTHON) data/hatebert/download_hatebert.py

run:   ## run everything and write every table and chart to results/
	$(PYTHON) main.py

notes:   ## copy results/ into ../result_notes/ (one folder per topic)
	cd ../result_notes && ../semantic-comedy-nlp-fall-2026/$(PYTHON) extract_figures_and_tables.py

retrain:   ## delete every saved model and cross-validation result, then run (about 1 hour)
	rm -r cache
	$(PYTHON) main.py
