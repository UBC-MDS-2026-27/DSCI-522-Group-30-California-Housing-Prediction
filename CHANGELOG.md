# Changelog

## Milestone 4 fixes

This file records fixes made in response to TA feedback and peer reviews.

Each entry identifies the feedback source, which Milestone, describes the change, and links to the pull request that implemented it.

- **Peer review (reviewer: @sw-Chris):** tracked processed data files did not match the current cleaning script.
  Added ignore rules for generated raw and processed CSV files and removed the stale tracked outputs. ([#98](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-30-California-Housing-Prediction/pull/98))

- **Peer review (reviewer: @sw-Chris):** `scripts/05_fit_evaluate.py` evaluated the test set for every candidate model before model selection.
  Changed the workflow to select the best model using cross-validation RMSE first and evaluate the held-out test set only once for that model. ([#100](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-30-California-Housing-Prediction/pull/100))

- **Milestone 4 function requirement:** moved model comparison and selected-model evaluation into the reusable `src/evaluate_models.py` function and added tests for normal, edge, and invalid inputs. ([#102](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-30-California-Housing-Prediction/pull/102))
