import numpy as np
import pandas as pd
import pytest

from src.add_bedrooms_per_household import add_bedrooms_per_household


def test_ratio_is_correct():
    """Normal case: the ratio is calculated correctly."""
    df = pd.DataFrame({"total_bedrooms": [10.0, 6.0], "households": [5.0, 3.0]})
    result = add_bedrooms_per_household(df)
    assert list(result["bedrooms_per_household"]) == [2.0, 2.0]


def test_source_columns_dropped_and_others_kept():
    """Normal case: source columns are dropped, other columns are kept."""
    df = pd.DataFrame(
        {"median_income": [3.0], "total_bedrooms": [4.0], "households": [2.0]}
    )
    result = add_bedrooms_per_household(df)
    assert list(result.columns) == ["median_income", "bedrooms_per_household"]


def test_missing_bedrooms_gives_nan():
    """Edge case: a missing total_bedrooms value gives a missing ratio."""
    df = pd.DataFrame({"total_bedrooms": [np.nan], "households": [2.0]})
    result = add_bedrooms_per_household(df)
    assert np.isnan(result["bedrooms_per_household"].iloc[0])


def test_zero_households_raises_error():
    """Error case: zero households raises a ValueError."""
    df = pd.DataFrame({"total_bedrooms": [4.0], "households": [0.0]})
    with pytest.raises(ValueError):
        add_bedrooms_per_household(df)
