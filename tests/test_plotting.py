from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from ctmap.plotting import (
    spatial_plot,
    add_highlight_column,
    make_ctmap_viewer_leaf_color_map,
)

plt = pytest.importorskip("matplotlib.pyplot")
plt.switch_backend("Agg")


def _cells():
    return pd.DataFrame(
        {"x": [1, 2, 3, 4], "y": [2, 4, 1, 3], "k2": [1, 1, 2, 2], "k3": [1, 3, 2, 2]},
        index=list("abcd"),
    )


def test_spatial_plot_table_and_series():
    frame = _cells()
    fig, axes = spatial_plot(
        frame,
        color=["k2", frame["k3"].iloc[::-1]],
        invert_y=True,
        group_colors={1: "blue", 2: "green", 3: "orange"},
    )
    assert len(axes) == 2
    assert all(axis.get_aspect() == 1 and axis.yaxis_inverted() for axis in axes)
    assert [v.get_text() for v in axes[1].get_legend().get_texts()] == ["1", "2", "3"]
    np.testing.assert_array_equal(axes[1].collections[0].get_offsets(), [[1, 2]])
    fig.canvas.draw()
    plt.close(fig)
    with pytest.raises(ValueError, match="match"):
        spatial_plot(frame, color=frame["k2"].iloc[:-1])


def test_annotated_highlight():
    cells = _cells()
    adata = SimpleNamespace(
        obs=cells.copy(), obsm={"spatial": cells[["x", "y"]].values}, uns={}
    )
    _, colors = add_highlight_column(adata, "k2", [2])
    assert list(colors) == ["Other", "2"]
    fig, ax = spatial_plot(adata, "spatial", "k2_highlight", legend_position="bottom")
    assert ax.get_title() == "k2_highlight"
    assert ax.get_legend() is not None
    pd.testing.assert_series_equal(adata.obs["k2"], cells["k2"])
    plt.close(fig)
    assert len(make_ctmap_viewer_leaf_color_map([2, 1, 2])) == 2


def test_continuous_and_highlight_options():
    cells = _cells()
    fig, axis = spatial_plot(cells, color="k3", highlight=[3])
    assert [t.get_text() for t in axis.get_legend().get_texts()] == ["Other", "3"]
    plt.close(fig)
    fig, axis = spatial_plot(cells, color="x", continuous=True)
    assert len(fig.axes) == 2
    plt.close(fig)
