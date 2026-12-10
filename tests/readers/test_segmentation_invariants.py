"""Contract tests verifying that every segmentation reader leaves input data unchanged.

Each registered reader (Proseg, Baysor, Segger, BIDCell, Cellpose, StarDist) must only add its own
assignment column (``cell_id_<method>``), cell boundaries (``cell_boundaries_<method>``), count table
(``table_<method>``), and optional label image (``cell_labels_<method>``) to an existing
:class:`spatialdata.SpatialData` object, leaving all pre-existing transcripts, genes, images, nuclei,
shapes, tables, and coordinate transformations bit-for-bit unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anndata as ad
import dask.dataframe as dd
import geopandas as gpd
import h5py
import numpy as np
import pandas as pd
import pytest
import tifffile
import xarray as xr
import yaml
from geopandas.testing import assert_geodataframe_equal
from scipy.sparse import csr_matrix, issparse
from shapely import box
from shapely.geometry import mapping
from spatialdata import SpatialData, read_zarr
from spatialdata.models import Image2DModel, Labels2DModel, PointsModel, ShapesModel, TableModel
from spatialdata.transformations import Identity, Scale, get_transformation

from spatialdata_io.experimental import add_segmentation, add_segmentation_labels
from spatialdata_io.readers.segmentation._core import _READERS

PIX = 0.2125  # Xenium microns per pixel
PIXELS_PER_MICRON = 1.0 / PIX
GENES = [f"G{i}" for i in range(6)]
N_TRANSCRIPTS = 600
N_DROPPED = 120


# ---------------------------------------------------------------------------
# Reusable snapshot & invariant checker
# ---------------------------------------------------------------------------


def _snapshot_xarray(element: xr.DataArray | xr.DataTree) -> dict[str, Any]:
    """Deep-copy an image or label element (single-scale or multiscale) and its transformations."""
    if isinstance(element, xr.DataTree):
        scales = {name: _snapshot_xarray(node["image"]) for name, node in element.children.items() if "image" in node}
        return {"kind": "datatree", "scales": scales}
    return {
        "kind": "dataarray",
        "data": np.array(element.data, copy=True),
        "dims": element.dims,
        "coords": {k: np.array(v.values, copy=True) for k, v in element.coords.items()},
        "transformations": get_transformation(element, get_all=True),
    }


def _assert_transformations_equal(actual: dict[str, Any], expected: dict[str, Any], name: str) -> None:
    """Compare coordinate transformation dicts by coordinate-system keys and (x, y) affine matrix."""
    assert set(actual) == set(expected), f"`{name}` coordinate systems changed: {set(actual)} != {set(expected)}"
    for cs, exp_t in expected.items():
        act_m = np.asarray(actual[cs].to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")), dtype=float)
        exp_m = np.asarray(exp_t.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")), dtype=float)
        assert np.allclose(act_m, exp_m), f"`{name}` transformation to `{cs}` changed"


def _assert_xarray_equal(actual: xr.DataArray | xr.DataTree, expected: dict[str, Any], name: str) -> None:
    if expected["kind"] == "datatree":
        assert isinstance(actual, xr.DataTree), f"`{name}` changed from DataTree to {type(actual)}"
        assert set(actual.children) == set(expected["scales"]), f"`{name}` multiscale levels changed"
        for scale, sub_expected in expected["scales"].items():
            _assert_xarray_equal(actual[scale]["image"], sub_expected, f"{name}/{scale}")
        return

    assert isinstance(actual, xr.DataArray), f"`{name}` changed from DataArray to {type(actual)}"
    assert actual.dims == expected["dims"], f"`{name}` dims changed"
    assert np.array_equal(np.asarray(actual.data), expected["data"]), f"`{name}` pixel values changed"
    assert set(actual.coords) == set(expected["coords"]), f"`{name}` coords keys changed"
    for coord_name, coord_vals in expected["coords"].items():
        assert np.array_equal(np.asarray(actual.coords[coord_name].values), coord_vals), (
            f"`{name}` coord `{coord_name}` changed"
        )
    _assert_transformations_equal(get_transformation(actual, get_all=True), expected["transformations"], name)


def _assert_anndata_equal(actual: ad.AnnData, expected: ad.AnnData, name: str) -> None:
    pd.testing.assert_frame_equal(actual.obs, expected.obs)
    pd.testing.assert_frame_equal(actual.var, expected.var)
    actual_x = actual.X.toarray() if issparse(actual.X) else np.asarray(actual.X)
    expected_x = expected.X.toarray() if issparse(expected.X) else np.asarray(expected.X)
    assert np.array_equal(actual_x, expected_x), f"table `{name}` expression matrix changed"
    assert set(actual.obsm) == set(expected.obsm), f"table `{name}` obsm keys changed"
    for k in expected.obsm:
        assert np.array_equal(np.asarray(actual.obsm[k]), np.asarray(expected.obsm[k])), (
            f"table `{name}` obsm['{k}'] changed"
        )
    assert actual.uns == expected.uns, f"table `{name}` uns metadata changed"


def snapshot_sdata(sdata: SpatialData) -> dict[str, Any]:
    """Capture a deep copy of all elements and transformations in ``sdata`` before calling a reader."""
    points_snap: dict[str, dict[str, Any]] = {}
    for k, pts in sdata.points.items():
        df = pts.compute().copy(deep=True)
        feature_cats = (
            list(df["feature_name"].cat.categories)
            if "feature_name" in df.columns and isinstance(df["feature_name"].dtype, pd.CategoricalDtype)
            else None
        )
        points_snap[k] = {
            "df": df,
            "npartitions": pts.npartitions,
            "transformations": get_transformation(pts, get_all=True),
            "feature_categories": feature_cats,
        }

    return {
        "images": {k: _snapshot_xarray(v) for k, v in sdata.images.items()},
        "labels": {k: _snapshot_xarray(v) for k, v in sdata.labels.items()},
        "shapes": {
            k: {
                "gdf": v.copy(deep=True),
                "transformations": get_transformation(v, get_all=True),
            }
            for k, v in sdata.shapes.items()
        },
        "points": points_snap,
        "tables": {k: v.copy() for k, v in sdata.tables.items()},
    }


def assert_input_unchanged(
    sdata: SpatialData,
    before: dict[str, Any],
    *,
    method: str,
    has_labels: bool = False,
    points_key: str = "transcripts",
) -> None:
    """Assert that adding ``method`` left all pre-existing elements of ``sdata`` unchanged."""
    # 1. Exact element key sets: only the expected new elements for `method` may be added.
    assert set(sdata.images) == set(before["images"])
    expected_labels = set(before["labels"]) | ({f"cell_labels_{method}"} if has_labels else set())
    assert set(sdata.labels) == expected_labels
    assert set(sdata.shapes) == set(before["shapes"]) | {f"cell_boundaries_{method}"}
    assert set(sdata.points) == set(before["points"])
    assert set(sdata.tables) == set(before["tables"]) | {f"table_{method}"}

    # 2. Images unchanged (values, dims, coords, transformations).
    for k, snap in before["images"].items():
        _assert_xarray_equal(sdata.images[k], snap, f"images['{k}']")

    # 3. Pre-existing labels unchanged (e.g., nucleus_labels, cell_labels).
    for k, snap in before["labels"].items():
        _assert_xarray_equal(sdata.labels[k], snap, f"labels['{k}']")

    # 4. Pre-existing shapes unchanged (e.g., nucleus_boundaries, cell_boundaries).
    for k, snap in before["shapes"].items():
        assert_geodataframe_equal(sdata.shapes[k], snap["gdf"], check_less_precise=False)
        _assert_transformations_equal(
            get_transformation(sdata.shapes[k], get_all=True), snap["transformations"], f"shapes['{k}']"
        )

    # 5. Pre-existing points (transcripts & genes) unchanged; only `cell_id_<method>` added on `points_key`.
    new_col = f"cell_id_{method}"
    for k, snap in before["points"].items():
        pts = sdata.points[k]
        after_df = pts.compute()
        before_df = snap["df"]
        expected_col_set = set(before_df.columns) | ({new_col} if k == points_key else set())
        assert set(after_df.columns) == expected_col_set
        assert len(after_df.columns) == len(expected_col_set)
        # Exclude `new_col` if overwriting an already-present method column.
        check_cols = [c for c in before_df.columns if not (k == points_key and c == new_col)]
        pd.testing.assert_frame_equal(after_df[check_cols], before_df[check_cols])
        if snap["feature_categories"] is not None:
            assert list(after_df["feature_name"].cat.categories) == snap["feature_categories"]
        assert pts.npartitions == snap["npartitions"]
        _assert_transformations_equal(get_transformation(pts, get_all=True), snap["transformations"], f"points['{k}']")

    # 6. Pre-existing tables (including instrument genes in `var`) unchanged.
    for k, before_table in before["tables"].items():
        if k == f"table_{method}":
            continue
        _assert_anndata_equal(sdata.tables[k], before_table, k)


# ---------------------------------------------------------------------------
# Full instrument-like SpatialData fixture (transcripts, genes, images, nuclei)
# ---------------------------------------------------------------------------


def _full_instrument(seed: int = 0) -> SpatialData:
    """Create a realistic instrument-like SpatialData with images, nuclei, cells, transcripts, and table."""
    rng = np.random.default_rng(seed)
    scale = Scale([PIXELS_PER_MICRON, PIXELS_PER_MICRON], axes=("x", "y"))

    # 2-channel 2D image (e.g. DAPI + membrane stain) in global pixel coordinates
    img_data = rng.integers(0, 4096, size=(2, 160, 200), dtype=np.uint16)
    morphology = Image2DModel.parse(
        xr.DataArray(img_data, dims=("c", "y", "x")),
        transformations={"global": Identity()},
    )

    # Nucleus and instrument cell label masks (1 micron per pixel -> scaled to global)
    nuc_mask = np.zeros((30, 40), dtype=np.uint32)
    nuc_mask[3:7, 4:9] = 1
    nuc_mask[13:18, 6:12] = 2
    nuc_mask[5:10, 21:27] = 3
    nuc_mask[23:26, 31:35] = 4

    cell_mask = np.zeros((30, 40), dtype=np.uint32)
    cell_mask[2:8, 3:10] = 1
    cell_mask[12:20, 5:14] = 2
    cell_mask[4:11, 20:29] = 3
    cell_mask[22:27, 30:37] = 4

    nucleus_labels = Labels2DModel.parse(
        xr.DataArray(nuc_mask, dims=("y", "x")),
        transformations={"global": scale},
    )
    cell_labels = Labels2DModel.parse(
        xr.DataArray(cell_mask, dims=("y", "x")),
        transformations={"global": scale},
    )

    # Nucleus and instrument cell boundary polygons (in micron coordinates -> scaled to global)
    nuc_polys = gpd.GeoDataFrame(
        geometry=[box(4, 3, 9, 7), box(6, 13, 12, 18), box(21, 5, 27, 10), box(31, 23, 35, 26)],
        index=pd.Index(["inst-1", "inst-2", "inst-3", "inst-4"], name="cell_id"),
    )
    cell_polys = gpd.GeoDataFrame(
        geometry=[box(3, 2, 10, 8), box(5, 12, 14, 20), box(20, 4, 29, 11), box(30, 22, 37, 27)],
        index=pd.Index(["inst-1", "inst-2", "inst-3", "inst-4"], name="cell_id"),
    )
    nucleus_boundaries = ShapesModel.parse(nuc_polys, transformations={"global": scale})
    cell_boundaries = ShapesModel.parse(cell_polys, transformations={"global": scale})

    # Multi-partition transcripts with realistic uint64 IDs, gene categories, instrument cell_id & nucleus flag
    x = rng.uniform(0, 40, N_TRANSCRIPTS)
    y = rng.uniform(0, 30, N_TRANSCRIPTS)
    z = rng.uniform(0, 5, N_TRANSCRIPTS)
    tx_ids = np.arange(N_TRANSCRIPTS, dtype="uint64") + 281474976710659
    col = np.clip(np.floor(x).astype(int), 0, 39)
    row = np.clip(np.floor(y).astype(int), 0, 29)
    inst_cell = np.where(cell_mask[row, col] > 0, "inst-" + cell_mask[row, col].astype(str), "UNASSIGNED")
    overlaps_nuc = nuc_mask[row, col] > 0

    df = pd.DataFrame(
        {
            "x": x,
            "y": y,
            "z": z,
            "feature_name": pd.Categorical(rng.choice(GENES, N_TRANSCRIPTS), categories=GENES),
            "transcript_id": tx_ids,
            "cell_id": inst_cell,
            "overlaps_nucleus": overlaps_nuc,
        }
    )
    parts = [df.iloc[i::4].reset_index(drop=True) for i in range(4)]
    points = PointsModel.parse(
        dd.concat([dd.from_pandas(p, npartitions=1) for p in parts]),
        feature_key="feature_name",
        transformations={"global": scale},
    )

    # Instrument count table annotating `cell_boundaries`
    counts = pd.crosstab(df["cell_id"], df["feature_name"]).reindex(index=cell_polys.index, columns=GENES, fill_value=0)
    obs = pd.DataFrame({"cell_id": cell_polys.index.to_numpy(), "region": "cell_boundaries"}, index=cell_polys.index)
    obs["region"] = obs["region"].astype("category")
    var = pd.DataFrame({"gene_ids": [f"ENSG000{i}" for i in range(len(GENES))]}, index=pd.Index(GENES))
    adata = ad.AnnData(X=csr_matrix(counts.to_numpy(dtype=np.uint32)), obs=obs, var=var)
    table = TableModel.parse(adata, region="cell_boundaries", region_key="region", instance_key="cell_id")

    return SpatialData(
        images={"morphology_focus": morphology},
        labels={"nucleus_labels": nucleus_labels, "cell_labels": cell_labels},
        shapes={"nucleus_boundaries": nucleus_boundaries, "cell_boundaries": cell_boundaries},
        points={"transcripts": points},
        tables={"table": table},
    )


# ---------------------------------------------------------------------------
# Minimal per-method output writers for all registered readers
# ---------------------------------------------------------------------------


def _write_proseg(sdata: SpatialData, out: Path) -> Path:
    zarr_path = out / "proseg-output.zarr"
    tx = sdata.points["transcripts"].compute().iloc[N_DROPPED:].reset_index(drop=True)
    # Shift coordinates to simulate Proseg's transcript repositioning
    assignment = pd.to_numeric(tx["cell_id"].str.replace("inst-", "", regex=False), errors="coerce").astype("Int64")
    proseg_tx = pd.DataFrame(
        {
            "x": tx["x"].to_numpy() + 1.5,
            "y": tx["y"].to_numpy() - 0.5,
            "transcript_id": tx["transcript_id"].to_numpy(),
            "assignment": assignment,
        }
    )
    points = PointsModel.parse(dd.from_pandas(proseg_tx, npartitions=1))

    cell_ids = np.array([1, 2, 3, 4], dtype=np.uint32)
    gdf = gpd.GeoDataFrame(
        {"cell": cell_ids},
        geometry=sdata.shapes["cell_boundaries"].geometry.to_numpy(),
        index=pd.Index(cell_ids),
    )
    shapes = ShapesModel.parse(gdf)

    obs = pd.DataFrame({"cell": cell_ids, "region": "cell_boundaries"}, index=[str(c) for c in cell_ids])
    obs["region"] = obs["region"].astype("category")
    adata = ad.AnnData(
        X=csr_matrix(np.ones((len(cell_ids), len(GENES)), dtype=np.uint32)),
        obs=obs,
        var=pd.DataFrame(index=pd.Index(GENES)),
    )
    table = TableModel.parse(adata, region="cell_boundaries", region_key="region", instance_key="cell")
    SpatialData(points={"transcripts": points}, shapes={"cell_boundaries": shapes}, tables={"table": table}).write(
        zarr_path
    )
    return zarr_path


def _write_baysor(sdata: SpatialData, out: Path) -> Path:
    baysor_dir = out / "baysor"
    baysor_dir.mkdir()
    tx = sdata.points["transcripts"].compute().iloc[N_DROPPED:].reset_index(drop=True)
    assigned = tx["cell_id"] != "UNASSIGNED"
    mol = pd.DataFrame(
        {
            "x": tx["x"].to_numpy() + 2.0,
            "y": tx["y"].to_numpy(),
            "z": tx["z"].to_numpy(),
            "gene": tx["feature_name"].astype(str).to_numpy(),
            "transcript_id": tx["transcript_id"].to_numpy(),
            "is_noise": ~assigned.to_numpy(),
            "cell": np.where(assigned, "CR-" + tx["cell_id"].astype(str), ""),
        }
    )
    mol.to_csv(baysor_dir / "segmentation.csv", index=False)

    boundaries = sdata.shapes["cell_boundaries"]
    cell_names = [f"CR-{c}" for c in boundaries.index]
    features = [
        {"type": "Feature", "id": name, "geometry": mapping(geom)}
        for name, geom in zip(cell_names, boundaries.geometry, strict=True)
    ]
    (baysor_dir / "segmentation_polygons_2d.json").write_text(
        json.dumps({"type": "FeatureCollection", "features": features})
    )

    counts = pd.crosstab(mol.loc[assigned, "cell"], mol.loc[assigned, "gene"]).reindex(
        index=cell_names, columns=GENES, fill_value=0
    )
    with h5py.File(baysor_dir / "segmentation_counts.loom", "w") as f:
        f.create_dataset("matrix", data=counts.to_numpy().T)
        f.create_dataset("col_attrs/Name", data=np.array(cell_names, dtype="S"))
        f.create_dataset("row_attrs/Name", data=np.array(GENES, dtype="S"))
    return baysor_dir


def _write_segger(sdata: SpatialData, out: Path) -> Path:
    segger_dir = out / "segger"
    export_dir = segger_dir / "export"
    export_dir.mkdir(parents=True)

    tx = sdata.points["transcripts"].compute().reset_index(drop=True)
    is_assigned = (tx["cell_id"] != "UNASSIGNED").to_numpy()
    mol = pd.DataFrame(
        {
            "row_index": np.arange(len(tx), dtype="uint32"),
            "segger_cell_id": np.where(is_assigned, "SG-" + tx["cell_id"].astype(str), "SG-inst-1"),
            "x": tx["x"].to_numpy() + 1.0,
            "y": tx["y"].to_numpy(),
            "feature_name": tx["feature_name"].astype(str).to_numpy(),
            "filtered": is_assigned,
        }
    ).iloc[N_DROPPED:]
    mol.to_parquet(segger_dir / "segger_segmentation.parquet", index=False)

    boundaries = sdata.shapes["cell_boundaries"]
    poly_ids = [f"SG-{c}" for c in boundaries.index]
    gpd.GeoDataFrame({"cell_id": poly_ids}, geometry=boundaries.geometry.to_numpy()).to_parquet(
        export_dir / "cell_boundaries.parquet"
    )

    assigned_mol = mol[mol["filtered"]]
    counts = pd.crosstab(assigned_mol["segger_cell_id"], assigned_mol["feature_name"]).reindex(
        index=poly_ids, columns=GENES, fill_value=0
    )
    ad.AnnData(
        X=csr_matrix(counts.to_numpy(dtype=np.uint32)),
        obs=pd.DataFrame(index=pd.Index(poly_ids)),
        var=pd.DataFrame(index=pd.Index(GENES)),
    ).write_h5ad(export_dir / "adata.h5ad")
    return segger_dir


def _write_bidcell(sdata: SpatialData, out: Path) -> Path:
    root = out / "bidcell"
    data = root / "data"
    run = "2026_12_10_10_00_00"
    mask = np.asarray(sdata.labels["cell_labels"].data, dtype=np.uint32).copy()

    model_out = data / "model_outputs" / run / "test_output"
    model_out.mkdir(parents=True)
    tifffile.imwrite(model_out / "epoch_1_step_60_connected.tif", mask)

    tx_full = sdata.points["transcripts"].compute().iloc[N_DROPPED:].reset_index(drop=True)
    tx = pd.DataFrame(
        {
            "transcript_id": tx_full["transcript_id"].to_numpy(),
            "feature_name": tx_full["feature_name"].astype(str).to_numpy(),
            "x_location": tx_full["x"].to_numpy(),
            "y_location": tx_full["y"].to_numpy(),
        }
    )
    tx.to_csv(data / "transcripts_processed.csv")

    # Compute exact BIDCell count matrix matching bidcell.py's lookup
    height, width = mask.shape
    height_pix, width_pix = int(np.round(height / PIX)), int(np.round(width / PIX))
    src_rows = np.minimum(np.floor(np.arange(height_pix) * (height / height_pix)).astype(np.int64), height - 1)
    src_cols = np.minimum(np.floor(np.arange(width_pix) * (width / width_pix)).astype(np.int64), width - 1)
    col = np.round(tx["x_location"].to_numpy() / PIX).astype(np.int64)
    row = np.round(tx["y_location"].to_numpy() / PIX).astype(np.int64)
    inside = (col >= 0) & (col < width_pix) & (row >= 0) & (row < height_pix)
    labels = np.zeros(len(tx), dtype=np.int64)
    labels[inside] = mask[src_rows[row[inside]], src_cols[col[inside]]]

    cells = np.unique(mask)[1:]
    counts = pd.DataFrame(0, index=cells, columns=["cell_id"] + GENES)
    counts["cell_id"] = cells
    for lbl, gene in zip(labels, tx["feature_name"], strict=True):
        if lbl > 0:
            counts.loc[lbl, gene] += 1

    cgm = data / "cell_gene_matrices" / run
    cgm.mkdir(parents=True)
    counts.to_csv(cgm / "expr_mat.csv")

    config = {
        "files": {"data_dir": "data"},
        "affine": {"target_pix_um": 1.0, "base_pix_x": PIX, "base_pix_y": PIX, "base_ts_x": 1.0, "base_ts_y": 1.0},
        "transcripts": {"x_col": "x_location", "y_col": "y_location", "gene_col": "feature_name"},
        "testing_params": {"test_epoch": 1, "test_step": 60},
    }
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    return config_path


def _write_label_zarr(sdata: SpatialData, out: Path, name: str) -> Path:
    zarr_path = out / f"{name}.zarr"
    mask = np.asarray(sdata.labels["cell_labels"].data, dtype=np.uint32).copy()
    scale = Scale([PIXELS_PER_MICRON, PIXELS_PER_MICRON], axes=("x", "y"))
    labels = Labels2DModel.parse(xr.DataArray(mask, dims=("y", "x")), transformations={"global": scale})
    SpatialData(labels={"segmentation": labels}).write(zarr_path)
    return zarr_path


_WRITERS: dict[str, Callable[[SpatialData, Path], Path]] = {
    "proseg": _write_proseg,
    "baysor": _write_baysor,
    "segger": _write_segger,
    "bidcell": _write_bidcell,
    "cellpose": lambda sdata, out: _write_label_zarr(sdata, out, "cellpose"),
    "stardist": lambda sdata, out: _write_label_zarr(sdata, out, "stardist"),
}


# ---------------------------------------------------------------------------
# Contract tests
# ---------------------------------------------------------------------------


def test_all_registered_readers_are_covered() -> None:
    """Every reader registered in `_READERS` must be exercised by the input-invariance suite."""
    assert set(_WRITERS) == set(_READERS), (
        f"Missing invariant test writer(s) for registered reader(s): {sorted(set(_READERS) - set(_WRITERS))}"
    )


@pytest.mark.parametrize("method", sorted(_WRITERS))
def test_reader_leaves_input_data_unchanged(method: str, tmp_path: Path) -> None:
    """Adding any registered segmentation reader preserves transcripts, genes, images, nuclei, and tables."""
    sdata = _full_instrument()
    method_path = _WRITERS[method](sdata, tmp_path)
    before = snapshot_sdata(sdata)

    add_segmentation(sdata, method, method_path)

    assert_input_unchanged(sdata, before, method=method)

    # Round-trip to zarr and verify the persisted object also keeps all input elements intact.
    out_zarr = tmp_path / f"after_{method}.zarr"
    sdata.write(out_zarr)
    reloaded = read_zarr(out_zarr)
    assert_input_unchanged(reloaded, before, method=method)


def test_add_segmentation_labels_keep_labels_leaves_input_unchanged() -> None:
    """Adding a label-image segmentation with `keep_labels=True` preserves all input data including nuclei."""
    sdata = _full_instrument()
    before = snapshot_sdata(sdata)
    mask = np.asarray(sdata.labels["cell_labels"].data, dtype=np.uint32).copy()
    scale = Scale([PIXELS_PER_MICRON, PIXELS_PER_MICRON], axes=("x", "y"))
    labels = Labels2DModel.parse(xr.DataArray(mask, dims=("y", "x")), transformations={"global": scale})

    add_segmentation_labels(sdata, "cellpose", labels, keep_labels=True)

    assert_input_unchanged(sdata, before, method="cellpose", has_labels=True)


def test_stacking_multiple_readers_and_overwrite_leaves_input_unchanged(tmp_path: Path) -> None:
    """Sequentially adding multiple readers and overwriting one preserves both input data and other methods."""
    sdata = _full_instrument()
    instrument_before = snapshot_sdata(sdata)

    for method in ("baysor", "segger", "cellpose"):
        step_before = snapshot_sdata(sdata)
        method_path = _WRITERS[method](sdata, tmp_path)
        add_segmentation(sdata, method, method_path)
        assert_input_unchanged(sdata, step_before, method=method)

    # Overwriting one method must not alter the instrument data or the other methods' outputs.
    before_overwrite = snapshot_sdata(sdata)
    add_segmentation(sdata, "baysor", tmp_path / "baysor", overwrite=True)
    assert_input_unchanged(sdata, before_overwrite, method="baysor")

    # Instrument transcripts, images, nuclei, and table still match the original snapshot.
    after_tx = sdata.points["transcripts"].compute()
    before_tx = instrument_before["points"]["transcripts"]["df"]
    pd.testing.assert_frame_equal(after_tx[before_tx.columns], before_tx)
    for k, snap in instrument_before["images"].items():
        _assert_xarray_equal(sdata.images[k], snap, f"images['{k}']")
    for k, snap in instrument_before["labels"].items():
        _assert_xarray_equal(sdata.labels[k], snap, f"labels['{k}']")
    for k, snap in instrument_before["shapes"].items():
        assert_geodataframe_equal(sdata.shapes[k], snap["gdf"], check_less_precise=False)
    _assert_anndata_equal(sdata.tables["table"], instrument_before["tables"]["table"], "table")
