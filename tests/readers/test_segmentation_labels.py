"""Tests for adding label-image (mask) segmentations, e.g. Cellpose or StarDist, to an existing SpatialData object.

The transcripts are in microns with a transformation to pixels (as for Xenium); the label image has 1 micron pixels,
so the expected label of a transcript at (x, y) microns is the mask value at row floor(y), column floor(x).
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import Point
from spatialdata import SpatialData, read_zarr
from spatialdata.models import Labels2DModel, PointsModel, TableModel
from spatialdata.transformations import Identity, Scale, get_transformation

from spatialdata_io.experimental import add_segmentation, add_segmentation_labels

PIXELS_PER_MICRON = 4.0  # transcripts (microns) -> "global" (pixels), as for Xenium
GENES = ["A", "B", "C", "D"]


def _mask() -> np.ndarray:
    mask = np.zeros((20, 30), dtype=np.uint32)
    mask[2:7, 3:9] = 1
    mask[10:16, 4:12] = 2
    mask[3:8, 15:22] = 5  # labels need not be consecutive
    mask[12:14, 25:27] = 7  # a cell without transcripts
    return mask


def _labels(mask: np.ndarray, to_global: str = "global") -> xr.DataArray:
    # 1 label pixel = 1 micron = PIXELS_PER_MICRON global pixels
    return Labels2DModel.parse(
        xr.DataArray(mask, dims=("y", "x")),
        transformations={to_global: Scale([PIXELS_PER_MICRON, PIXELS_PER_MICRON], axes=("x", "y"))},
    )


def _instrument(seed: int = 0) -> tuple[SpatialData, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n = 3000
    tx = pd.DataFrame(
        {
            "x": rng.uniform(-3, 33, n),  # some transcripts lie outside the label image
            "y": rng.uniform(-3, 23, n),
            "feature_name": pd.Categorical(rng.choice(GENES, n), categories=GENES),
            "transcript_id": np.arange(n, dtype="uint64") + 281474976710659,
        }
    )
    tx = tx[~((tx.x >= 25) & (tx.x < 27) & (tx.y >= 12) & (tx.y < 14))]  # keep cell 7 empty
    points = PointsModel.parse(
        dd.from_pandas(tx, npartitions=3),
        transformations={"global": Scale([PIXELS_PER_MICRON, PIXELS_PER_MICRON], axes=("x", "y"))},
    )
    return SpatialData(points={"transcripts": points}), tx


def _expected_labels(tx: pd.DataFrame, mask: np.ndarray) -> np.ndarray:
    col, row = np.floor(tx.x.to_numpy()).astype(int), np.floor(tx.y.to_numpy()).astype(int)
    inside = (col >= 0) & (col < mask.shape[1]) & (row >= 0) & (row < mask.shape[0])
    expected = np.zeros(len(tx), dtype=int)
    expected[inside] = mask[row[inside], col[inside]]
    return expected


def test_add_segmentation_labels(tmp_path: Path) -> None:
    mask = _mask()
    sdata, tx = _instrument()
    before = sdata.points["transcripts"].compute()

    add_segmentation_labels(sdata, "m", _labels(mask))
    after = sdata.points["transcripts"].compute()

    # instrument data unchanged; each transcript gets the label of the pixel it lies in (0 / outside: unassigned)
    pd.testing.assert_frame_equal(after[before.columns], before)
    expected = _expected_labels(tx, mask)
    got = after.set_index("transcript_id").loc[tx.transcript_id, "cell_id_m"]
    assert str(got.dtype) == "UInt32"
    assert got.isna().to_numpy().tolist() == (expected == 0).tolist()
    assert (got[expected > 0].to_numpy(dtype=int) == expected[expected > 0]).all()
    assert (expected == 0).any() and (expected > 0).any()

    # polygons: one per label, in the transcripts' (micron) coordinates, covering the centres of the label's pixels
    shapes = sdata.shapes["cell_boundaries_m"]
    assert shapes.index.name == "cell_id"
    assert sorted(shapes.index) == [1, 2, 5, 7]
    assert get_transformation(shapes, get_all=True) == get_transformation(sdata.points["transcripts"], get_all=True)
    for cell, geometry in shapes.geometry.items():
        rows, cols = np.nonzero(mask == cell)
        assert all(geometry.contains(Point(c + 0.5, r + 0.5)) for r, c in zip(rows, cols, strict=True))
        assert abs(geometry.area - len(rows)) < 1  # pixel area in microns, up to the traced corners

    # table: one row per label (also without transcripts), counts of the assigned transcripts per gene
    table = sdata.tables["table_m"]
    assert list(table.var_names) == GENES
    assert set(table.obs["cell_id"]) == {1, 2, 5, 7}
    counts = pd.Series(np.asarray(table.X.sum(axis=1)).ravel(), index=table.obs["cell_id"].to_numpy())
    for cell in (1, 2, 5, 7):
        assert counts[cell] == (expected == cell).sum()
    assert counts[7] == 0
    assert table.uns["spatialdata_attrs"]["region"] == "cell_boundaries_m"

    # only the three elements of the plan are added; the mask itself is not stored
    assert not sdata.labels

    sdata.write(tmp_path / "out.zarr")
    back = read_zarr(tmp_path / "out.zarr")
    assert "cell_id_m" in back.points["transcripts"].columns


def test_keep_labels_stores_the_mask() -> None:
    # optional element of RFC 6: the mask itself, only on request
    mask = _mask()
    sdata, _ = _instrument()
    add_segmentation_labels(sdata, "m", _labels(mask), keep_labels=True)
    assert (np.asarray(sdata.labels["cell_labels_m"].data) == mask).all()
    with pytest.raises(ValueError, match="already exist"):
        add_segmentation_labels(sdata, "m", _labels(mask), keep_labels=True)
    add_segmentation_labels(sdata, "m", _labels(mask), keep_labels=True, overwrite=True)


def test_add_segmentation_labels_overwrite_and_errors() -> None:
    sdata, _ = _instrument()
    add_segmentation_labels(sdata, "m", _labels(_mask()))
    with pytest.raises(ValueError, match="already exist"):
        add_segmentation_labels(sdata, "m", _labels(_mask()))
    add_segmentation_labels(sdata, "m", _labels(_mask()), overwrite=True)
    assert list(sdata.points["transcripts"].columns).count("cell_id_m") == 1

    other, _ = _instrument()
    with pytest.raises(ValueError, match="share no coordinate system"):
        add_segmentation_labels(other, "m", _labels(_mask(), to_global="other"))
    with pytest.raises(ValueError, match="no `gene` column"):
        add_segmentation_labels(other, "m", _labels(_mask()), gene_key="gene")


@pytest.mark.parametrize("method", ["cellpose", "stardist"])
def test_label_reader_openproblems_format(tmp_path: Path, method: str) -> None:
    # output format of mask-based methods in the openproblems segmentation task
    mask = _mask()
    prediction = SpatialData(
        labels={"segmentation": _labels(mask)},
        tables={"table": TableModel.parse(ad.AnnData(uns={"dataset_id": "test", "method_id": method}))},
    )
    prediction.write(tmp_path / "prediction.zarr")

    sdata, tx = _instrument()
    add_segmentation(sdata, method, tmp_path / "prediction.zarr")
    got = sdata.points["transcripts"].compute().set_index("transcript_id").loc[tx.transcript_id, f"cell_id_{method}"]
    expected = _expected_labels(tx, mask)
    assert (got.fillna(0).to_numpy(dtype=int) == expected).all()
    assert {f"cell_boundaries_{method}"} <= set(sdata.shapes)
    assert not sdata.labels


def test_identity_transformations() -> None:
    # label image in the same pixel grid as the transcripts' coordinates
    mask = _mask()
    tx = pd.DataFrame({"x": [3.2, 8.99, 9.0, 0.5], "y": [2.0, 6.5, 6.5, 0.5], "transcript_id": [1, 2, 3, 4]})
    tx["feature_name"] = pd.Categorical(["A"] * 4)
    points = PointsModel.parse(dd.from_pandas(tx, npartitions=1), transformations={"global": Identity()})
    sdata = SpatialData(points={"transcripts": points})
    labels = Labels2DModel.parse(xr.DataArray(mask, dims=("y", "x")), transformations={"global": Identity()})
    add_segmentation_labels(sdata, "m", labels)
    got = sdata.points["transcripts"].compute().set_index("transcript_id")["cell_id_m"]
    # x = 8.99 is in pixel column 8 (cell 1), x = 9.0 starts column 9 (background); pixel corners on whole numbers
    assert got.loc[1] == 1 and got.loc[2] == 1 and pd.isna(got.loc[3]) and pd.isna(got.loc[4])
