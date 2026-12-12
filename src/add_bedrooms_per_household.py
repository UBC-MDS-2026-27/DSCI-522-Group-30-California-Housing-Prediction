import pandas as pd


def add_bedrooms_per_household(df):
    """Add a bedrooms_per_household column and drop its source columns.

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain total_bedrooms and households columns.

    Returns
    -------
    pandas.DataFrame
        A copy of df with bedrooms_per_household added and
        total_bedrooms and households removed.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
    ValueError
        If any households value is zero or negative.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if (df["households"] <= 0).any():
        raise ValueError("Households must be greater than zero.")

    out = df.copy()
    out["bedrooms_per_household"] = out["total_bedrooms"] / out["households"]
    return out.drop(columns=["total_bedrooms", "households"])
