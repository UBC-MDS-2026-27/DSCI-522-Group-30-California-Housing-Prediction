# 04_eda.py
# author: Lise Gong
# date: 2026-12-03
"""Create exploratory tables and figures from the California housing training data.

Saves two tables (.csv) and four figures (.png) for the report.

Example:
    python scripts/04_eda.py \
        --training-data data/processed/housing_train.csv \
        --plot-to results/figures \
        --table-to results/tables
"""
import os
import sys
from pathlib import Path

import click
import matplotlib

matplotlib.use("Agg")  # save figures without a display (needed in Docker)
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.plot_scatter import plot_scatter  # noqa: E402


@click.command()
@click.option(
    "--training-data",
    type=str,
    required=True,
    help="Path to the training data CSV, e.g. data/processed/housing_train.csv.",
)
@click.option(
    "--plot-to",
    type=str,
    required=True,
    help="Folder where the figures (.png) will be saved, e.g. results/figures.",
)
@click.option(
    "--table-to",
    type=str,
    required=True,
    help="Folder where the tables (.csv) will be saved, e.g. results/tables.",
)
def main(training_data, plot_to, table_to):
    """Save EDA tables and figures from TRAINING_DATA."""
    plot_dir = Path(plot_to)
    table_dir = Path(table_to)
    plot_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    housing_train = pd.read_csv(training_data)

    # Table 1: summary statistics of numeric variables
    housing_train.describe().round(2).to_csv(table_dir / "eda_summary_stats.csv")

    # Table 2: counts of each ocean proximity category
    (
        housing_train["ocean_proximity"]
        .value_counts()
        .rename_axis("ocean_proximity")
        .reset_index(name="count")
        .to_csv(table_dir / "eda_ocean_proximity_counts.csv", index=False)
    )

    # Figure 1: distribution of median house value
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(housing_train["median_house_value"], bins=50)
    ax.set_xlabel("Median house value (USD)")
    ax.set_ylabel("Number of districts")
    fig.savefig(plot_dir / "eda_house_value_distribution.png", dpi=300)
    plt.close(fig)

    # Figure 2: median house value against median income
    fig = plot_scatter(
        housing_train,
        "median_income",
        "median_house_value",
        "Median income (tens of thousands of USD)",
        "Median house value (USD)",
    )
    fig.savefig(plot_dir / "eda_income_vs_value.png", dpi=300)
    plt.close(fig)

    # Figure 3: median house value against bedrooms per household
    fig = plot_scatter(
        housing_train,
        "bedrooms_per_household",
        "median_house_value",
        "Bedrooms per household",
        "Median house value (USD)",
        x_upper=housing_train["bedrooms_per_household"].quantile(0.99),
    )
    fig.savefig(plot_dir / "eda_bedrooms_vs_value.png", dpi=300)
    plt.close(fig)

    # Figure 4: median house value by ocean proximity
    order = (
        housing_train.groupby("ocean_proximity")["median_house_value"]
        .median()
        .sort_values()
        .index
    )
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(
        data=housing_train,
        x="ocean_proximity",
        y="median_house_value",
        order=order,
        ax=ax,
    )
    ax.set_xlabel("Ocean proximity")
    ax.set_ylabel("Median house value (USD)")
    fig.savefig(plot_dir / "eda_value_by_proximity.png", dpi=300)
    plt.close(fig)

    click.echo(f"Saved EDA tables to {table_dir} and figures to {plot_dir}")


if __name__ == "__main__":
    main()
