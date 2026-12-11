PYTHON ?= .venv/bin/python

.PHONY: setup data train evaluate run clean

setup:
	python3.12 -m venv .venv
	.venv/bin/pip install -r requirements.txt

data:
	$(PYTHON) prepare_dataset.py

train:
	$(PYTHON) train.py

evaluate:
	$(PYTHON) evaluate.py

run: data train evaluate

clean:
	rm -rf data/train data/val data/test data/labels.csv artifacts
