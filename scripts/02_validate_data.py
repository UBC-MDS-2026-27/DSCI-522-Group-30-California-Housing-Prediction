# author: Delaney
# date: 2026-12-04
"""Validate the raw California Housing dataset.

This script checks the dataset for data quality issues before cleaning.

Example:
    uv run python scripts/02_validate_data.py \
        --input-path data/raw/california_housing_raw.csv \
        --output-path data/processed/housing_validated.csv
"""

from pathlib import Path

import click
import pandas as pd
import pandera.pandas as pa

REQUIRED_COLUMNS = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
    "median_house_value",
    "ocean_proximity",
]

OCEAN_CATEGORIES = [
    "<1H OCEAN",
    "INLAND",
    "NEAR OCEAN",
    "NEAR BAY",
    "ISLAND",
]


def build_schema():
    """Build the Pandera schema for the California Housing dataset."""

    return pa.DataFrameSchema(
        {
            "longitude": pa.Column(
                float,
                checks=pa.Check.in_range(-125, -113),
            ),
            "latitude": pa.Column(
                float,
                checks=pa.Check.in_range(32, 43),
            ),
            "housing_median_age": pa.Column(
                float,
                checks=pa.Check.in_range(1, 52),
            ),
            "total_rooms": pa.Column(
                float,
                checks=pa.Check.gt(0),
            ),
            "total_bedrooms": pa.Column(
                float,
                checks=[
                    pa.Check.gt(0),
                    pa.Check(
                        lambda series: series.isna().mean() <= 0.02,
                        ignore_na=False,
                        error="More than 2% of bedroom values are missing.",
                    ),
                ],
                nullable=True,
            ),
            "population": pa.Column(
                float,
                checks=pa.Check.gt(0),
            ),
            "households": pa.Column(
                float,
                checks=pa.Check.gt(0),
            ),
            "median_income": pa.Column(
                float,
                checks=pa.Check.in_range(0, 15.0001),
            ),
            "median_house_value": pa.Column(
                float,
                checks=pa.Check.in_range(14999, 500001),
            ),
            "ocean_proximity": pa.Column(
                str,
                checks=pa.Check.isin(OCEAN_CATEGORIES),
            ),
        },
        strict=True,
        coerce=False,
    )


@click.command()
@click.option(
    "--input-path",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Path to the raw California Housing CSV file.",
)
@click.option(
    "--output-path",
    required=True,
    type=click.Path(path_type=Path),
    help="Path where the validated dataset will be saved.",
)
def main(input_path, output_path):
    """Validate raw housing data and save it if all checks pass."""

    # Check 1: Correct file format
    if input_path.suffix.lower() != ".csv":
        raise ValueError("Input file must be a CSV.")

    data = pd.read_csv(input_path)

    # Check 2: Correct column names
    if set(data.columns) != set(REQUIRED_COLUMNS):
        raise ValueError("Dataset has unexpected column names.")

    # Check 3: No completely empty observations
    if data.isna().all(axis=1).any():
        raise ValueError("Dataset contains completely empty rows.")

    # Check 4-8: Covers column names, missingness, types, outliers and categories
    schema = build_schema()
    validated_data = schema.validate(data)

    if validated_data["ocean_proximity"].nunique() < 2:
        raise ValueError("ocean_proximity has only one category.")

    # Check 6: No duplicate observations
    if validated_data.duplicated().any():
        raise ValueError("Dataset contains duplicate observations.")

    # Check 9: Target distribution
    target = validated_data["median_house_value"]

    if target.nunique() < 2:
        raise ValueError("Target variable has insufficient variation.")

    if not 100000 <= target.median() <= 300000:
        raise ValueError("Target median is outside the expected range.")

    # Save validated data
    output_path.parent.mkdir(parents=True, exist_ok=True)
    validated_data.to_csv(output_path, index=False)

    click.echo("All raw data validation checks passed!")
    click.echo(f"Validated data saved to {output_path}")


if __name__ == "__main__":
    main()
