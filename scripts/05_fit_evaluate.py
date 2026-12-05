"""Fit and evaluate regression models for California housing prices."""

from pathlib import Path
import pickle

import click
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = ["median_income", "bedrooms_per_household"]
CATEGORICAL_FEATURES = ["ocean_proximity"]
TARGET = "median_house_value"


def build_pipeline(model):
    """Build a preprocessing and regression pipeline."""

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


@click.command()
@click.option(
    "--train-data",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to the training dataset.",
)
@click.option(
    "--test-data",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to the test dataset.",
)
@click.option(
    "--model-output",
    type=click.Path(path_type=Path),
    required=True,
    help="Path where the selected model will be saved.",
)
@click.option(
    "--scores-output",
    type=click.Path(path_type=Path),
    required=True,
    help="Path where model scores will be saved as a CSV file.",
)
@click.option(
    "--seed",
    type=int,
    default=522,
    show_default=True,
    help="Random seed used for cross-validation.",
)
def main(train_data, test_data, model_output, scores_output, seed):
    """Fit models, compare cross-validation RMSE, and evaluate on test data."""

    train = pd.read_csv(train_data)
    test = pd.read_csv(test_data)

    x_train = train[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_train = train[TARGET]

    x_test = test[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_test = test[TARGET]

    models = {
        "DummyRegressor": DummyRegressor(strategy="mean"),
        "LinearRegression": LinearRegression(),
        "Ridge_alpha_0.1": Ridge(alpha=0.1),
        "Ridge_alpha_1.0": Ridge(alpha=1.0),
        "Ridge_alpha_10.0": Ridge(alpha=10.0),
    }

    cross_validation = KFold(
        n_splits=5,
        shuffle=True,
        random_state=seed,
    )

    results = []

    for model_name, model in models.items():
        pipeline = build_pipeline(model)

        cv_scores = cross_val_score(
            pipeline,
            x_train,
            y_train,
            cv=cross_validation,
            scoring="neg_root_mean_squared_error",
        )

        cv_rmse = -cv_scores.mean()

        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        test_rmse = np.sqrt(mean_squared_error(y_test, predictions))

        results.append(
            {
                "model": model_name,
                "cv_rmse": cv_rmse,
                "test_rmse": test_rmse,
            }
        )

    scores = pd.DataFrame(results).sort_values("cv_rmse")
    best_model_name = scores.iloc[0]["model"]

    best_pipeline = build_pipeline(models[best_model_name])
    best_pipeline.fit(x_train, y_train)

    model_output.parent.mkdir(parents=True, exist_ok=True)
    scores_output.parent.mkdir(parents=True, exist_ok=True)

    with model_output.open("wb") as file:
        pickle.dump(best_pipeline, file)

    scores.to_csv(scores_output, index=False)

    click.echo(f"Best model: {best_model_name}")
    click.echo(f"Scores saved to {scores_output}")
    click.echo(f"Model saved to {model_output}")


if __name__ == "__main__":
    main()