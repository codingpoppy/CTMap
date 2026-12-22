import numpy as np
import pandas as pd
import pytest
from ctmap.adata import (
    fit_adata,
    annotate_adata,
    make_ctmap_light_adata,
    make_ctmap_light_adata_from_outputs,
    write_h5ad,
)

ad = pytest.importorskip("anndata")


def _section():
    obs = pd.DataFrame(
        {"type": pd.Categorical(list("aaaabbbb"))}, index=[f"c{i}" for i in range(8)]
    )
    return ad.AnnData(
        X=np.arange(16, dtype=float).reshape(8, 2),
        obs=obs,
        obsm={"xy": np.column_stack((np.arange(8), np.zeros(8)))},
    )


def test_annotate_and_write_by_id(tmp_path):
    data = _section()
    model = fit_adata(
        data,
        "type",
        spatial_key="xy",
        n_components=2,
        n_neighbors=2,
        alpha=0,
        max_iter=3,
        m_step_iter=10,
    )
    assert model.leaf.index.equals(data.obs_names)
    extra = pd.Series(np.arange(8), index=data.obs_names, name="dynamic")
    sliced = data[::-1].copy()
    for light in [False, True]:
        obj = annotate_adata(
            sliced, model, cuts=[1], spatial_key="xy", light=light, extra_labels=extra
        )
        assert "CTMap_leaf" not in sliced.obs and "CTMap" not in sliced.uns
        assert obj.obs_names.equals(sliced.obs_names)
        assert obj.obs["CTMap_k1"].eq(1).all()
        np.testing.assert_array_equal(obj.obs["dynamic"], np.arange(8)[::-1])
        np.testing.assert_array_equal(obj.obs["CTMap_leaf"], model.leaf.iloc[::-1])
        path = write_h5ad(obj, tmp_path / f"{light}.h5ad")
        loaded = ad.read_h5ad(path)
        np.testing.assert_array_equal(loaded.uns["CTMap"]["tree_linkage"], model.linkage)
        np.testing.assert_array_equal(loaded.obsm["xy"], sliced.obsm["xy"])
        assert not loaded.uns["CTMap"]["include_self"]
        if model.distance_matrix is not None:
            np.testing.assert_array_equal(
                loaded.uns["CTMap"]["distance_matrix"], model.distance_matrix
            )
        if light:
            assert loaded.shape == (8, 0)
        else:
            np.testing.assert_array_equal(loaded.X, sliced.X)
        with pytest.raises(FileExistsError):
            write_h5ad(obj, path)
        with pytest.raises(ValueError, match="already exists"):
            annotate_adata(obj, model)
    with pytest.raises(ValueError, match="ID sets"):
        annotate_adata(data, model, extra_labels=extra.iloc[:-1])


def test_light_adata_reconstruction(tmp_path):
    pytest.importorskip("yaml")
    labels = tmp_path / "domains.csv"
    labels.write_text("cell_id,k2\n001,2\n002,1\n")
    xy = tmp_path / "spatial.csv"
    xy.write_text("cell_id,x,y\n002,10,5\n001,20,6\n")
    tree = tmp_path / "tree.csv"
    tree.write_text("left,right,height,leaves\n0,1,0.7,2\n")
    counts = tmp_path / "counts.csv"
    counts.write_text("leaf,A,B\n0,1,0\n1,0,1\n")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("n_clusters: 2\n")
    path = tmp_path / "restored.h5ad"
    make_ctmap_light_adata_from_outputs(
        labels, xy, path, tree_linkage_csv=tree, cluster_counts_csv=counts, config_yaml=cfg
    )
    obj = ad.read_h5ad(path)
    assert list(obj.obs_names) == ["001", "002"]
    np.testing.assert_array_equal(obj.obsm["spatial"], [[20, 6], [10, 5]])
    assert obj.uns["CTMap"]["tree_linkage"].shape == (1, 4)
    assert obj.uns["CTMap"]["config"]["n_clusters"] == 2
    with pytest.raises(FileExistsError):
        make_ctmap_light_adata_from_outputs(labels, xy, path)


def test_light_adata_checks_identifiers():
    with pytest.raises(ValueError, match="unique"):
        make_ctmap_light_adata(pd.DataFrame({"cell_id": ["a", "a"]}))
    with pytest.raises(ValueError, match="ID sets"):
        make_ctmap_light_adata(
            pd.DataFrame(index=["x"]), pd.DataFrame({"x": [1], "y": [2]}, index=["y"])
        )
    with pytest.raises(ValueError, match="row per cell"):
        make_ctmap_light_adata(pd.DataFrame(index=["x"]), np.zeros((3, 2)))
