# author: Delaney
# date: 2026-12-04
"""Clean the California Housing data and create training and test sets.

This script cleans the validated dataset, splits it into training
and test sets, and checks correlations using training data only.

Example:
    uv run python scripts/03_clean_split.py \
        --input-path data/processed/housing_validated.csv \
        --train-output data/processed/housing_train.csv \
        --test-output data/processed/housing_test.csv \
        --final-output data/processed/housing_final.csv \
        --seed 123
"""

from pathlib import Path

import click
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_COLUMN = "median_house_value"

TEST_SIZE = 0.2

CORRELATION_THRESHOLD = 0.9


def check_correlations(train_data):
    """Check feature-target and feature-feature correlations.

    Args:
        train_data: The training dataset.

    Returns:
        None. Prints warnings for correlations above the threshold.
    """

    # Select numeric predictor columns only
    numeric_features = train_data.select_dtypes(
        include="number"
    ).drop(columns=[TARGET_COLUMN])

    # Check 1: Feature-target correlations
    target_correlations = numeric_features.corrwith(
        train_data[TARGET_COLUMN]
    )

    high_target_correlations = target_correlations[
        target_correlations.abs() > CORRELATION_THRESHOLD
    ]

    if not high_target_correlations.empty:
        click.echo(
            "WARNING: High feature-target correlations detected:"
        )
        click.echo(high_target_correlations.to_string())
    else:
        click.echo("Feature-target correlation check passed.")

    # Check 2: Feature-feature correlations
    feature_correlations = numeric_features.corr()
    high_feature_correlations = []

    for column in feature_correlations.columns:
        for other_column in feature_correlations.columns:
            if column < other_column:
                correlation = feature_correlations.loc[
                    column, other_column
                ]

                if abs(correlation) > CORRELATION_THRESHOLD:
                    high_feature_correlations.append(
                        (column, other_column, correlation)
                    )

    if high_feature_correlations:
        click.echo("WARNING: Highly correlated features detected:")
        for first, second, correlation in high_feature_correlations:
            click.echo(
                f"{first} and {second}: {correlation:.3f}"
            )
    else:
        click.echo("Feature-feature correlation check passed.")


def clean_and_split(data, seed):
    """Clean the housing data and create training and test datasets.

    Args:
        data: Validated raw California Housing dataset.
        seed: Random seed for reproducible train/test splitting.

    Returns:
        A tuple containing the cleaned full dataset,
        training dataset, and test dataset.
    """

    # Select the five variables used in our analysis
    housing_final = data[
        [
            "median_house_value",
            "median_income",
            "total_bedrooms",
            "households",
            "ocean_proximity",
        ]
    ].copy()

    # Convert ocean proximity into a categorical variable
    housing_final["ocean_proximity"] = housing_final[
        "ocean_proximity"
    ].astype("category")

    if (housing_final["households"] <= 0).any():
        raise ValueError("Households must be greater than zero.")
        
    # Create bedrooms per household
    housing_final["bedrooms_per_household"] = (
        housing_final["total_bedrooms"]
        / housing_final["households"]
    )

    # Remove the original bedroom and household columns
    housing_final = housing_final.drop(
        columns=["total_bedrooms", "households"]
    )

    # Split into training and testing datasets
    train_data, test_data = train_test_split(
        housing_final,
        test_size=TEST_SIZE,
        random_state=seed,
    )

    # Check correlations using training data only
    check_correlations(train_data)

    return housing_final, train_data, test_data


@click.command()
@click.option(
    "--input-path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to the validated raw housing CSV file.",
)
@click.option(
    "--train-output",
    type=click.Path(path_type=Path),
    required=True,
    help="Path where the training dataset will be saved.",
)
@click.option(
    "--test-output",
    type=click.Path(path_type=Path),
    required=True,
    help="Path where the test dataset will be saved.",
)
@click.option(
    "--final-output",
    type=click.Path(path_type=Path),
    required=True,
    help="Path where the full cleaned dataset will be saved.",
)
@click.option(
    "--seed",
    type=int,
    default=522,
    show_default=True,
    help="Random seed for reproducible train/test splitting.",
)
def main(input_path, train_output, test_output, final_output, seed):
    """Clean housing data, create datasets, and check correlations."""

    data = pd.read_csv(input_path)

    housing_final, train_data, test_data = clean_and_split(
        data, seed
    )

    # Create output directories
    for output_path in [train_output, test_output, final_output]:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save datasets
    housing_final.to_csv(final_output, index=False)
    train_data.to_csv(train_output, index=False)
    test_data.to_csv(test_output, index=False)

    click.echo(f"Full cleaned dataset saved to {final_output}")
    click.echo(f"Training dataset saved to {train_output}")
    click.echo(f"Test dataset saved to {test_output}")
    click.echo("Cleaning and splitting completed successfully.")


if __name__ == "__main__":
    main()