# Makefile for the California housing price analysis.
# Run inside the container:  docker compose run --rm analysis-env make all

.PHONY: all clean publish

# Run the whole analysis, render the report and publish it to docs/
all: publish

# Download the raw California housing data
data/raw/california_housing_raw.csv: scripts/01_download_data.py
	uv run python scripts/01_download_data.py \
		--url https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv \
		--write-to data/raw/california_housing_raw.csv

# Validate the raw data and save the validated copy
data/processed/housing_validated.csv: data/raw/california_housing_raw.csv scripts/02_validate_data.py
	uv run python scripts/02_validate_data.py \
		--input-path data/raw/california_housing_raw.csv \
		--output-path data/processed/housing_validated.csv

# Clean the data, add bedrooms per household, and split into train and test sets
data/processed/housing_train.csv data/processed/housing_test.csv data/processed/housing_final.csv &: data/processed/housing_validated.csv scripts/03_clean_split.py src/add_bedrooms_per_household.py
	uv run python scripts/03_clean_split.py \
		--input-path data/processed/housing_validated.csv \
		--train-output data/processed/housing_train.csv \
		--test-output data/processed/housing_test.csv \
		--final-output data/processed/housing_final.csv \
		--seed 522

# Create the EDA tables and figures from the training data
results/tables/eda_summary_stats.csv results/tables/eda_ocean_proximity_counts.csv results/figures/eda_house_value_distribution.png results/figures/eda_income_vs_value.png results/figures/eda_bedrooms_vs_value.png results/figures/eda_value_by_proximity.png &: data/processed/housing_train.csv scripts/04_eda.py src/plot_scatter.py
	uv run python scripts/04_eda.py \
		--training-data data/processed/housing_train.csv \
		--plot-to results/figures \
		--table-to results/tables

# Fit and compare the models, then evaluate the selected model on the test set
results/models/best_model.pickle results/tables/test_scores.csv results/figures/predicted_vs_actual.png &: data/processed/housing_train.csv data/processed/housing_test.csv scripts/05_fit_evaluate.py src/evaluate_models.py
	uv run python scripts/05_fit_evaluate.py \
		--train-data data/processed/housing_train.csv \
		--test-data data/processed/housing_test.csv \
		--model-output results/models/best_model.pickle \
		--scores-output results/tables/test_scores.csv \
		--plot-output results/figures/predicted_vs_actual.png \
		--seed 522

# Render the report from the .qmd and every table and figure it shows
analysis/california-housing-prediction.html: analysis/california-housing-prediction.qmd analysis/references.bib data/processed/housing_train.csv \
		results/tables/eda_summary_stats.csv results/tables/eda_ocean_proximity_counts.csv \
		results/figures/eda_house_value_distribution.png results/figures/eda_income_vs_value.png \
		results/figures/eda_bedrooms_vs_value.png results/figures/eda_value_by_proximity.png \
		results/tables/test_scores.csv results/figures/predicted_vs_actual.png
	uv run quarto render analysis/california-housing-prediction.qmd

# Copy the rendered report to docs/ for GitHub Pages
docs/index.html: analysis/california-housing-prediction.html
	mkdir -p docs
	cp analysis/california-housing-prediction.html docs/index.html

# Publish the report to GitHub Pages
publish: docs/index.html

# Delete everything the pipeline made, but keep docs/ for GitHub Pages
clean:
	rm -f data/raw/california_housing_raw.csv
	rm -f data/processed/housing_validated.csv
	rm -f data/processed/housing_train.csv data/processed/housing_test.csv data/processed/housing_final.csv
	rm -f results/tables/*.csv
	rm -f results/figures/*.png
	rm -f results/models/*.pickle
	rm -f analysis/california-housing-prediction.html analysis/california-housing-prediction.pdf
	rm -rf analysis/california-housing-prediction_files