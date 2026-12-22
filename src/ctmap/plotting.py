"""Spatial scatter plots for annotated sections and cell-indexed label tables."""

from __future__ import annotations

from collections.abc import Mapping
from colorsys import hsv_to_rgb
import re

import numpy as np
import pandas as pd


def make_ctmap_viewer_leaf_color_map(leaf_labels):
    """Map the ordered leaf labels to the viewer palette, cycling hue for large trees."""
    labels = list(dict.fromkeys(str(v) for v in leaf_labels))
    palette = [
        "#636EFA",
        "#EF553B",
        "#00CC96",
        "#AB63FA",
        "#FFA15A",
        "#19D3F3",
        "#FF6692",
        "#B6E880",
        "#FF97FF",
        "#FECB52",
        "#1F77B4",
        "#FF7F0E",
        "#2CA02C",
        "#D62728",
        "#9467BD",
        "#8C564B",
        "#E377C2",
        "#7F7F7F",
        "#BCBD22",
        "#17BECF",
    ]
    if len(labels) > len(palette):
        try:
            from plotly.express import colors
        except ImportError:
            pass
        else:
            palettes = colors.qualitative
            palette = (
                palettes.Plotly
                + palettes.D3
                + palettes.Dark24
                + palettes.Light24
                + palettes.Alphabet
            )
    for i in range(len(palette), len(labels)):
        rgb = hsv_to_rgb((i * 0.618033988749895) % 1, 0.62, 0.88)
        palette.append("#" + "".join(f"{int(v * 255):02x}" for v in rgb))
    return dict(zip(labels, palette))


def _colors(labels, palette):
    if palette is None:
        # Use the same order for cuts with consecutive integer labels.
        return list(make_ctmap_viewer_leaf_color_map(range(len(labels))).values())
    if isinstance(palette, Mapping):
        missing = [label for label in labels if label not in palette]
        if missing:
            raise ValueError(f"Missing colors for groups {missing}")
        return [palette[label] for label in labels]
    if isinstance(palette, str):
        from matplotlib import colormaps

        return colormaps[palette](np.linspace(0, 1, len(labels)))
    if len(palette) != len(labels):
        raise ValueError("Provide one color per group")
    return list(palette)


def add_highlight_column(
    adata,
    source_col,
    selected_labels,
    out_col=None,
    other_label="Other",
    other_color="#D3D3D3",
    color_source="scanpy",
    keep_selected_order="source",
    leaf_labels=None,
    leaf_color_map=None,
    print_debug=False,
):
    """Add a categorical highlight column and its palette, returning adata and colors."""
    from matplotlib.colors import to_hex

    out_col = out_col or f"{source_col}_highlight"
    if out_col in adata.obs or f"{out_col}_colors" in adata.uns:
        raise ValueError(f"Choose a new highlight column. {out_col!r} already exists")
    source = adata.obs[source_col].astype("category")
    categories = list(map(str, source.cat.categories))
    selected = list(dict.fromkeys(map(str, selected_labels)))
    if not selected or not set(selected).issubset(categories) or other_label in selected:
        raise ValueError("Choose source labels distinct from the background label")
    viewer = list(map(str, leaf_labels)) if leaf_labels is not None else None
    if color_source == "scanpy":
        palette = _colors(categories, adata.uns.get(f"{source_col}_colors"))
        mapping = dict(zip(categories, palette))
    elif color_source in ("viewer", "ctmap_viewer"):
        if leaf_color_map is None:
            if viewer is None:
                raise ValueError("Supply ordered leaf_labels or a leaf_color_map")
            mapping = make_ctmap_viewer_leaf_color_map(viewer)
        else:
            mapping = {str(k): v for k, v in leaf_color_map.items()}
    else:
        raise ValueError("Choose scanpy or ctmap_viewer for color_source")
    order = {"source": categories, "input": selected, "viewer": viewer}.get(
        keep_selected_order
    )
    if (
        order is None
        or not set(selected).issubset(order)
        or not set(selected).issubset(mapping)
    ):
        raise ValueError("Check the category order and palette for the selected labels")
    color_map = {other_label: other_color}
    color_map.update(
        {key: to_hex(mapping[key], keep_alpha=True) for key in order if key in selected}
    )
    values = source.astype("string")
    adata.obs[out_col] = pd.Categorical(
        values.where(values.isin(selected), other_label),
        categories=list(color_map),
        ordered=True,
    )
    adata.uns[f"{out_col}_colors"] = list(color_map.values())
    if print_debug:
        print(adata.obs[out_col].value_counts(sort=False))
    return adata, color_map


def _panels(obs, color):
    if isinstance(color, pd.DataFrame):
        color = [color[col] for col in color]
    panels = list(color) if isinstance(color, (list, tuple)) else [color]
    if not panels:
        raise ValueError("Provide a label column or indexed Series")
    for panel in panels:
        if isinstance(panel, str):
            yield obs[panel], panel
        elif isinstance(panel, pd.Series):
            if (
                not panel.index.is_unique
                or len(panel) != len(obs)
                or not obs.index.isin(panel.index).all()
            ):
                raise ValueError("Label indices must match the plotted cells")
            yield panel.reindex(obs.index), str(panel.name or "Domain")
        else:
            raise TypeError("color must name a column or supply an indexed label Series")


def _group_plot(axis, xy, values, palette, group_order, highlight, other_color, options):
    labels = values.astype("category")
    observed = labels.cat.remove_unused_categories().cat.categories.tolist()
    if not observed:
        raise ValueError("The label column contains no observed groups")
    order = list(group_order) if group_order is not None else []
    if len(set(order)) != len(order) or not set(order).issubset(observed):
        raise ValueError("group_order must contain unique observed groups")
    order.extend(key for key in observed if key not in order)
    colors = _colors(order, palette)
    selected = set(order) if highlight is None else set(highlight)
    if not selected.issubset(observed):
        raise ValueError("Highlight groups must occur in the plotted column")
    background = ~labels.isin(selected).to_numpy()
    if background.any():
        axis.scatter(*xy[background].T, color=other_color, label="Other", **options)
    for key, color in zip(order, colors):
        if key in selected:
            mask = (labels == key).to_numpy()
            axis.scatter(*xy[mask].T, color=color, label=str(key), **options)


def _legend(axis, title, position, ncol, nrow, order, labels, kwargs):
    handles, names = axis.get_legend_handles_labels()
    if labels is not None:
        if isinstance(labels, Mapping):
            mapping = {str(k): v for k, v in labels.items()}
            names = [mapping.get(key, key) for key in names]
        else:
            if len(labels) != len(names):
                raise ValueError("legend_labels must match the number of groups")
            names = list(labels)
    if order is not None:
        if order not in ("numeric", "numeric_descending"):
            raise ValueError("Choose numeric or numeric_descending for legend_order")

        def key(pair):
            m = re.search(r"\d+", str(pair[1]))
            return int(m[0]) * (-1 if order == "numeric_descending" else 1) if m else np.inf

        handles, names = zip(*sorted(zip(handles, names), key=key))
    places = {
        "right": ("center left", (1.01, 0.5)),
        "left": ("center right", (-0.02, 0.5)),
        "top": ("lower center", (0.5, 1.07)),
        "bottom": ("upper center", (0.5, -0.07)),
        "custom": ("best", None),
    }
    if position not in places:
        raise ValueError("Choose right, left, top, bottom or custom for legend_position")
    loc, anchor = places[position]
    if ncol is None:
        ncol = (
            int(np.ceil(len(names) / nrow))
            if nrow
            else (min(7, len(names)) if position in ("top", "bottom") else 1)
        )
    defaults = dict(
        loc=loc, bbox_to_anchor=anchor, title=title, ncol=ncol, frameon=False, markerscale=1.5
    )
    defaults.update(kwargs or {})
    axis.legend(handles, names, **defaults)


def spatial_plot(
    adata,
    basis="spatial",
    color=None,
    style="default",
    ax=None,
    show=False,
    figsize=None,
    title=None,
    xlabel=None,
    ylabel=None,
    legend_title=None,
    legend_labels=None,
    legend_order=None,
    group_order=None,
    group_colors=None,
    show_legend=True,
    hide_ticks=False,
    hide_axis_labels=False,
    hide_spines=False,
    title_kws=None,
    axis_kws=None,
    tick_kws=None,
    legend_kws=None,
    legend_position=None,
    legend_ncol=None,
    legend_nrow=None,
    *,
    highlight=None,
    other_color="#D3D3D3",
    invert_y=False,
    continuous=None,
    **kwargs,
):
    """Draw spatial scatter panels and return (figure, axis or array of axes).

    Supply an AnnData with obsm[basis] or a DataFrame with x and y columns.
    color accepts an obs column name, indexed Series, DataFrame or a list of
    columns or Series. Integer domain IDs are categorical. Floating-point
    values default to continuous colors. Pass continuous explicitly to override.
    Extra keywords are forwarded to matplotlib's scatter.
    """
    import matplotlib.pyplot as plt

    if isinstance(adata, pd.DataFrame):
        obs = adata
        fields = ["x", "y"] if isinstance(basis, str) and basis == "spatial" else list(basis)
        raw = obs[fields]
    else:
        obs = adata.obs
        raw = adata.obsm[basis]
    xy = np.asarray(raw, dtype=float)
    if (
        xy.ndim != 2
        or xy.shape[0] != len(obs)
        or xy.shape[1] < 2
        or not np.isfinite(xy[:, :2]).all()
    ):
        raise ValueError("Provide two finite coordinates per cell")
    xy = xy[:, :2]
    if not obs.index.is_unique or obs.index.hasnans:
        raise ValueError("Plotting requires unique cell IDs")
    panels = list(_panels(obs, color))
    n = len(panels)
    titles = (
        [name for _, name in panels]
        if title is None
        else ([title] * n if isinstance(title, str) else list(title))
    )
    if len(titles) != n:
        raise ValueError("Provide one title per panel")
    options = dict(kwargs)
    if "palette" in options and group_colors is not None:
        raise ValueError("Supply palette or group_colors, not both")
    palette = options.pop("palette", group_colors)
    options.setdefault("s", options.pop("size", 8))
    options.setdefault("linewidths", 0)
    with plt.style.context(style):
        if ax is None:
            fig, axes = plt.subplots(
                1, n, squeeze=False, figsize=figsize or (5 * n, 4), layout="constrained"
            )
            axes = axes.ravel()
        else:
            axes = np.asarray(ax, dtype=object).ravel()
            if len(axes) != n or len({item.figure for item in axes}) != 1:
                raise ValueError("Provide one axis per panel from the same figure")
            fig = axes[0].figure
        for axis, (values, name), heading in zip(axes, panels, titles):
            numeric = (
                pd.api.types.is_float_dtype(values) if continuous is None else continuous
            )
            if numeric:
                dots = axis.scatter(
                    *xy.T, c=values.to_numpy(dtype=float, na_value=np.nan), **options
                )
                if show_legend:
                    fig.colorbar(dots, ax=axis, label=legend_title or name)
            else:
                colors = palette
                if colors is None and isinstance(values.dtype, pd.CategoricalDtype):
                    saved = getattr(adata, "uns", {}).get(f"{name}_colors")
                    if saved is not None and len(saved) == len(values.cat.categories):
                        colors = dict(zip(values.cat.categories, saved))
                _group_plot(
                    axis, xy, values, colors, group_order, highlight, other_color, options
                )
                if show_legend:
                    _legend(
                        axis,
                        legend_title or name,
                        legend_position or "right",
                        legend_ncol,
                        legend_nrow,
                        legend_order,
                        legend_labels,
                        legend_kws,
                    )
            axis.set_title(heading, **(title_kws or {}))
            axis.set_aspect("equal", adjustable="box")
            if invert_y and not axis.yaxis_inverted():
                axis.invert_yaxis()
            axis.set_xlabel("" if hide_axis_labels else xlabel or "x", **(axis_kws or {}))
            axis.set_ylabel("" if hide_axis_labels else ylabel or "y", **(axis_kws or {}))
            if tick_kws:
                axis.tick_params(**tick_kws)
            if hide_ticks:
                axis.set_xticks([])
                axis.set_yticks([])
            if hide_spines:
                for spine in axis.spines.values():
                    spine.set_visible(False)
        if show:
            plt.show()
    return fig, axes[0] if n == 1 else axes
