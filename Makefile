.PHONY: install pipeline ui dbt-build test

install:      ## Install all dependencies
	pip install -r requirements.txt

pipeline:     ## Run the full pipeline headless (simulate -> bronze -> dbt -> checks)
	dagster job execute -m orchestration.definitions -j payg_daily_pipeline

ui:           ## Open the Dagster UI with the asset lineage graph
	dagster dev -m orchestration.definitions

dbt-build:    ## Build and test only the dbt models
	dbt build --project-dir dbt --profiles-dir dbt
