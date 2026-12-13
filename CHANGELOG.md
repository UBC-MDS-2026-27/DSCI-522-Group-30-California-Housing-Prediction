# Changelog

## Milestone 4 fixes

This file records fixes made in response to TA feedback and peer reviews.

Each entry identifies the feedback source, which Milestone, describes the change, and links to the pull request that implemented it.

- **Peer review (reviewer: @sw-Chris):** tracked processed data files did not match the current cleaning script.
  Added ignore rules for generated raw and processed CSV files and removed the stale tracked outputs. ([#98](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-30-California-Housing-Prediction/pull/98))

- **Peer review (reviewer: @sw-Chris):** `scripts/05_fit_evaluate.py` evaluated the test set for every candidate model before model selection.
  Changed the workflow to select the best model using cross-validation RMSE first and evaluate the held-out test set only once for that model. ([#100](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-30-California-Housing-Prediction/pull/100))

- **TA feedback (Milestone 2):** Python version was pinned with `>=` instead of `==`.
  Pinned Python to 3.14.4 in `pyproject.toml` and `.python-version`. ([#94](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-30-California-Housing-Prediction/pull/94))

- **TA feedback (Milestone 2):** the project version in `pyproject.toml` was not updated after major changes.
  Bumped the version to 3.0.0. ([#94](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-30-California-Housing-Prediction/pull/94))

- **TA feedback (Milestone 2):** not all team members were listed as authors in `pyproject.toml`.
  All three members are now listed as authors. ([#94](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-30-California-Housing-Prediction/pull/94))

- **Peer review (reviewer: @sw-Chris):** the README said to run "four" analysis scripts when there were five, and did not explain how to publish the rendered report to `docs/index.html` for GitHub Pages.
  Replaced the script-by-script commands with `make all` and `make clean`, explained that `make all` renders the report and copies it to `docs/index.html` for GitHub Pages, and added instructions for running the tests. ([#105](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-30-California-Housing-Prediction/pull/105))
  
- **TA feedback (Milestone 2):** the "Other Formats" link on the GitHub Pages report gave a 404.
  The report now renders to HTML only, so there is no broken link, and the new Makefile copies the rendered report to `docs/index.html` so the published version stays up to date. ([#104](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-30-California-Housing-Prediction/pull/104))

- **Peer review (reviewer: @trnghia24):** the committed HTML and PDF reports in `analysis/` showed an older version of the analysis than `docs/index.html`.
  Removed the outdated report files and stopped tracking generated reports. ([#104](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-30-California-Housing-Prediction/pull/104))
  
- **Peer review (reviewer: @sw-Chris):** the report did not include the authors' affiliations, and Reference 7 did not clearly identify the cited publication or give a DOI.
  Added each author's affiliation, updated the reference to the published American Economic Review article with its DOI, and moved all references to `references.bib`. ([#112](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-30-California-Housing-Prediction/pull/112))
  
- **TA feedback (given verbally in class):** tables and figures needed to appear in order, each with a descriptive heading, and tables needed to be referenced by number.
  Ordered the tables and figures, gave each a descriptive caption, and referred to tables by number using cross-references. ([#99](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-30-California-Housing-Prediction/pull/99))
