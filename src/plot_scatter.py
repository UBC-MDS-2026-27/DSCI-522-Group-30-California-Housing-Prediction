import matplotlib.pyplot as plt
import pandas as pd


def plot_scatter(data, x, y, x_label, y_label, x_upper=None):
    """Create a scatter plot of two numeric columns.

    Parameters
    ----------
    data : pandas.DataFrame
        Data containing the columns to plot.
    x : str
        Name of the column for the x-axis.
    y : str
        Name of the column for the y-axis.
    x_label : str
        Label for the x-axis.
    y_label : str
        Label for the y-axis.
    x_upper : float, optional
        Upper limit of the x-axis. By default, all values are shown.

    Returns
    -------
    matplotlib.figure.Figure
        The figure containing the scatter plot.

    Raises
    ------
    TypeError
        If data is not a pandas DataFrame.
    ValueError
        If data is empty or a column is missing.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if data.empty:
        raise ValueError("data must not be empty")
    missing = [column for column in (x, y) if column not in data.columns]
    if missing:
        raise ValueError(f"data is missing columns: {missing}")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(data[x], data[y], alpha=0.2, s=8)
    if x_upper is not None:
        ax.set_xlim(data[x].min(), x_upper)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    return fig