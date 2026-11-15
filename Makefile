# Airline Sales Intelligence Copilot - common tasks
PY ?= python
MODEL ?= qwen2.5:7b-instruct

.PHONY: setup data pipeline gold train app eval eval-oracle test clean

setup:            ## install the package + dev deps
	$(PY) -m pip install -e ".[dev]"

data:             ## download public BTS files (DB1B Market + On-Time) into data/raw
	$(PY) scripts/download_data.py

pipeline:         ## bronze -> silver -> gold -> features -> DQ -> train -> monitor -> docs
	$(PY) -m asic.pipeline

gold:             ## rebuild from silver onward (after code changes)
	$(PY) -m asic.pipeline --from silver

train:            ## retrain + rescore + monitoring + docs
	$(PY) -m asic.pipeline --from train

app:              ## launch the Streamlit app (needs `ollama serve` for the copilot tab)
	streamlit run app/streamlit_app.py

eval:             ## run the golden eval set against a local Ollama model
	ASIC_MODEL=$(MODEL) $(PY) -m asic.evals --model $(MODEL)

eval-oracle:      ## validate the harness/compiler with reference plans (no LLM)
	$(PY) -m asic.evals --oracle

test:
	$(PY) -m pytest -q

mlflow:           ## browse experiments, runs, registered model, eval runs
	mlflow ui --backend-store-uri sqlite:///mlruns.db

clean:            ## remove the lakehouse (raw files are kept)
	rm -rf data/lakehouse artifacts mlruns.db mlartifacts
