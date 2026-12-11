.PHONY: install pipeline ui dbt-build train uplift dashboard lint test ci

install:      ## Install all dependencies
	pip install -r requirements.txt

pipeline:     ## Run the full pipeline headless (simulate -> bronze -> dbt -> checks)
	dagster job execute -m orchestration.definitions -j payg_daily_pipeline

ui:           ## Open the Dagster UI with the asset lineage graph
	dagster dev -m orchestration.definitions

dbt-build:    ## Build and test only the dbt models
	dbt build --project-dir dbt --profiles-dir dbt

train:        ## Retrain the PAR30 roll model and rescore the live book
	python ml/train.py

uplift:       ## Re-run the collections uplift analysis (needs `make train` first)
	python ml/uplift.py

dashboard:    ## Open the portfolio & collections dashboard at localhost:8501
	streamlit run dashboard/app.py

lint:         ## Static checks
	ruff check .

test:         ## Unit + end-to-end tests (run `make pipeline` first for the end-to-end ones)
	pytest

ci: lint pipeline test   ## What GitHub Actions runs on every push
