import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from src.evaluate_models import evaluate_models


def make_data():
    """Create a small dataset large enough for five-fold CV."""
    x_train = pd.DataFrame(
        {
            "median_income": np.arange(10, dtype=float),
            "bedrooms_per_household": np.ones(10),
            "ocean_proximity": ["INLAND", "NEAR BAY"] * 5,
        }
    )
    y_train = pd.Series(np.arange(10, dtype=float) * 100)

    x_test = pd.DataFrame(
        {
            "median_income": [2.5, 7.5],
            "bedrooms_per_household": [1.0, 1.0],
            "ocean_proximity": ["INLAND", "NEAR BAY"],
        }
    )
    y_test = pd.Series([250.0, 750.0])

    models = {
        "DummyRegressor": DummyRegressor(strategy="mean"),
        "LinearRegression": LinearRegression(),
    }

    return (
        x_train,
        y_train,
        x_test,
        y_test,
        models,
        ["median_income", "bedrooms_per_household"],
        ["ocean_proximity"],
    )


def test_evaluate_models_returns_scores_and_selected_model():
    """Normal case: models are scored and a best model is selected."""
    data = make_data()
    scores, best_model_name, best_pipeline, predictions = evaluate_models(*data)

    assert len(scores) == 2
    assert best_model_name in data[4]
    assert best_pipeline is not None
    assert len(predictions) == 2


def test_test_rmse_is_reported_only_for_selected_model():
    """Normal case: only the selected model has a test RMSE."""
    data = make_data()
    scores, best_model_name, _, _ = evaluate_models(*data)

    non_missing = scores["test_rmse"].notna()
    assert non_missing.sum() == 1
    assert scores.loc[non_missing, "model"].iloc[0] == best_model_name
    assert scores["n_train"].iloc[0] == len(data[0])
    assert scores["n_test"].iloc[0] == len(data[2])


def test_missing_numeric_value_is_imputed():
    """Edge case: a missing numeric value is handled by the pipeline."""
    data = list(make_data())
    data[0] = data[0].copy()
    data[0].loc[0, "median_income"] = np.nan

    scores, best_model_name, _, _ = evaluate_models(*data)

    assert not scores.empty
    assert best_model_name in data[4]


def test_mismatched_training_lengths_raise_error():
    """Error case: mismatched feature and target lengths raise an error."""
    data = list(make_data())
    data[1] = data[1].iloc[:-1]

    with pytest.raises(ValueError):
        evaluate_models(*data)
