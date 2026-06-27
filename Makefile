# Convenience targets. Run `make help` for the list.
.DEFAULT_GOAL := help
PY ?= python

.PHONY: help install install-all data baseline train ranker evaluate tune \
        serve demo screen autopilot report slides grade test lint docker clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
	awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Install package (core deps) in editable mode
	pip install -r requirements.txt && pip install -e .

install-all: ## Install with all optional extras
	pip install -e ".[all,dev]"

data: ## Download + prepare datasets
	$(PY) -m resume_screener.cli data --task all

baseline: ## Train the TF-IDF baseline
	$(PY) -m resume_screener.cli train-baseline --config configs/train.yaml

train: ## Fine-tune the transformer classifier
	$(PY) -m resume_screener.cli train --config configs/train.yaml

ranker: ## Fine-tune the bi-encoder ranker
	$(PY) -m resume_screener.cli train-ranker --config configs/train.yaml

evaluate: ## Baseline vs transformer comparison
	$(PY) -m resume_screener.cli evaluate --config configs/train.yaml --split test

tune: ## Hyperparameter tuning (baseline)
	$(PY) -m resume_screener.cli tune --config configs/train.yaml --target baseline

serve: ## Start the FastAPI server (port 8000)
	$(PY) -m resume_screener.cli serve --config configs/infer.yaml --host 0.0.0.0 --port 8000

demo: ## Launch the Gradio demo (port 7860)
	$(PY) app/gradio_app.py

screen: ## Demo the agent on built-in samples
	$(PY) -m resume_screener.cli demo-agent --config configs/infer.yaml

autopilot: ## One button: train -> eval -> analysis -> report + slides
	$(PY) -m resume_screener.cli autopilot --config configs/train.yaml

report: ## Generate the PDF report
	$(PY) -m resume_screener.cli generate-report --config configs/train.yaml

slides: ## Generate the PPTX slide deck
	$(PY) -m resume_screener.cli generate-slides --config configs/train.yaml

grade: ## Rubric completeness self-check
	$(PY) -m resume_screener.cli grade

test: ## Run the test suite
	pytest -q

lint: ## Lint with ruff
	ruff check src tests

docker: ## Build the Docker image
	docker build -t resume-screener:1.0.0 .

clean: ## Remove caches + build artifacts
	rm -rf .pytest_cache .ruff_cache **/__pycache__ build dist *.egg-info
