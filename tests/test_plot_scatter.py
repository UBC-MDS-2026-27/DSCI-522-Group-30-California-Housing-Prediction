import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.plot_scatter import plot_scatter

DATA = pd.DataFrame({"income": [1.0, 2.0, 3.0], "value": [100, 200, 300]})


def test_plots_every_row_with_labels():
    fig = plot_scatter(DATA, "income", "value", "Income", "House value")
    ax = fig.axes[0]
    assert len(ax.collections[0].get_offsets()) == 3
    assert ax.get_xlabel() == "Income"
    assert ax.get_ylabel() == "House value"
    plt.close(fig)


def test_limits_x_axis():
    fig = plot_scatter(DATA, "income", "value", "Income", "Value", x_upper=2.5)
    assert fig.axes[0].get_xlim() == (1.0, 2.5)
    plt.close(fig)


def test_single_row():
    fig = plot_scatter(DATA.head(1), "income", "value", "Income", "Value")
    assert len(fig.axes[0].collections[0].get_offsets()) == 1
    plt.close(fig)


def test_missing_column_raises_error():
    with pytest.raises(ValueError, match="missing columns"):
        plot_scatter(DATA, "rooms", "value", "Rooms", "Value")