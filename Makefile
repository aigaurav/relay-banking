PYTHON ?= .venv/bin/python
.PHONY: install train evaluate audit benchmark track test run all
install:
	python3.11 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt
train:
	$(PYTHON) baseline.py
	$(PYTHON) minilm.py
evaluate:
	$(PYTHON) evaluate.py
audit:
	$(PYTHON) calibrate.py
benchmark:
	$(PYTHON) benchmark.py
track:
	$(PYTHON) track.py
test:
	$(PYTHON) -m unittest -v
run:
	$(PYTHON) -m uvicorn app:app --host 127.0.0.1 --port 8787
all: train evaluate audit benchmark track test
.NOTPARALLEL:
