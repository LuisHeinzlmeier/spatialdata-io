"""Tests for adding Segger results to an existing SpatialData object.

The Segger outputs are written by the tests in the formats of Segger >= 1.0 (``segger_segmentation.parquet`` indexed
by 0-based ``row_index`` with ``filtered``, ``export/cell_boundaries.parquet`` and ``export/adata.h5ad``, string cell
IDs) and of older versions (``segger_transcripts.parquet`` with ``transcript_id`` and ``bound``,
``segger_cell_boundaries.parquet`` and ``segger_adata.h5ad``, integer cell IDs), with the Xenium cells of the tiny
fixture standing in for Segger cells.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from spatialdata import SpatialData, read_zarr
from spatialdata.transformations import get_transformation

from spatialdata_io.experimental import add_segmentation
from spatialdata_io.readers.segmentation.segger import read_segger
from spatialdata_io.readers.xenium import xenium

XENIUM_CSV_ONLY = Path(__file__).parent.parent / "fixtures" / "xenium-1.0.2-csv-tiny"
N_DROPPED = 100


def _read_xenium() -> SpatialData:
    return xenium(XENIUM_CSV_ONLY, morphology_mip=False, morphology_focus=False, aligned_images=False)


def _write_segger(sdata: SpatialData, out: Path, legacy: bool) -> pd.DataFrame:
    """Write Segger-like output for ``sdata``, using Xenium's cells; return expected assigned molecules."""
    out.mkdir()
    tx = sdata["transcripts"].compute().reset_index(drop=True)
    boundaries = sdata["cell_boundaries"]
    is_assigned = tx["cell_id"].isin(boundaries.index).to_numpy()
    first_cell = boundaries.index[0]

    if legacy:
        # Legacy Segger (< 1.0): keeps transcript_id, integer cell IDs, and `bound` (1 = assigned, 0 = below threshold)
        mol = pd.DataFrame(
            {
                "transcript_id": tx["transcript_id"].to_numpy(),
                "x": tx["x"].to_numpy() + 3.0,
                "y": tx["y"].to_numpy(),
                "feature_name": tx["feature_name"].astype(str).to_numpy(),
                # Below-threshold rows may still hold a candidate cell ID when bound == 0
                "segger_cell_id": np.where(is_assigned, tx["cell_id"].to_numpy(), int(first_cell)),
                "bound": is_assigned.astype("int64"),
            }
        )
        mol = mol.iloc[N_DROPPED:].reset_index(drop=True)
        mol.to_parquet(out / "segger_transcripts.parquet", index=False)

        gdf = gpd.GeoDataFrame(
            {"cell_id": boundaries.index.to_numpy(dtype="int64")},
            geometry=boundaries.geometry.to_numpy(),
        )
        gdf.to_parquet(out / "segger_cell_boundaries.parquet")

        assigned_mol = mol[mol["bound"] == 1]
        counts = pd.crosstab(assigned_mol["segger_cell_id"].astype(str), assigned_mol["feature_name"])
        table = ad.AnnData(
            X=csr_matrix(counts.to_numpy()),
            obs=pd.DataFrame(index=pd.Index(counts.index.astype(str))),
            var=pd.DataFrame(index=pd.Index(counts.columns.astype(str))),
        )
        table.write_h5ad(out / "segger_adata.h5ad")
        return assigned_mol.assign(expected_cell=assigned_mol["segger_cell_id"].astype(str))

    # Segger >= 1.0: identifies transcripts by 0-based `row_index` in the raw transcripts file, writes exports to export/
    export_dir = out / "export"
    export_dir.mkdir()
    cell_labels = np.where(is_assigned, "CRtest-" + tx["cell_id"].astype(str), f"CRtest-{first_cell}")
    mol = pd.DataFrame(
        {
            "row_index": np.arange(len(tx), dtype="uint32"),
            "transcript_id": tx["transcript_id"].to_numpy(),
            "segger_cell_id": cell_labels,
            "segger_similarity": np.where(is_assigned, 0.85, 0.15),
            "similarity_threshold": np.full(len(tx), 0.5),
            "converged": np.ones(len(tx), dtype=bool),
            "x": tx["x"].to_numpy() + 3.0,
            "y": tx["y"].to_numpy(),
            "feature_name": tx["feature_name"].astype(str).to_numpy(),
            "filtered": is_assigned,
        }
    )
    # Segger drops low-qv and control transcripts before prediction; row_index still refers to the raw input rows
    mol = mol.iloc[N_DROPPED:].reset_index(drop=True)
    mol.drop(columns="transcript_id").to_parquet(out / "segger_segmentation.parquet", index=False)

    poly_ids = [f"CRtest-{c}" for c in boundaries.index]
    gdf = gpd.GeoDataFrame(
        {"cell_id": poly_ids, "n_transcripts": np.ones(len(poly_ids), dtype="int64")},
        geometry=boundaries.geometry.to_numpy(),
        index=pd.Index(poly_ids, name="cell_id"),
    )
    gdf.to_parquet(export_dir / "cell_boundaries.parquet")

    assigned_mol = mol[mol["filtered"]]
    counts = pd.crosstab(assigned_mol["segger_cell_id"].astype(str), assigned_mol["feature_name"])
    obs = pd.DataFrame(
        {
            "n_transcripts": counts.sum(axis=1).to_numpy(),
            "region": pd.Categorical(["cell_boundaries_segger"] * len(counts)),
            "cell_id": counts.index.to_numpy(),
        },
        index=pd.Index(counts.index.astype(str)),
    )
    table = ad.AnnData(
        X=csr_matrix(counts.to_numpy()),
        obs=obs,
        var=pd.DataFrame(index=pd.Index(counts.columns.astype(str))),
    )
    table.uns["spatialdata_attrs"] = {
        "region": "cell_boundaries_segger",
        "region_key": "region",
        "instance_key": "cell_id",
    }
    table.write_h5ad(export_dir / "adata.h5ad")
    return assigned_mol.assign(expected_cell=assigned_mol["segger_cell_id"].astype(str))


@pytest.mark.parametrize("legacy", [False, True])
def test_add_segger(tmp_path: Path, legacy: bool) -> None:
    sdata, reference = _read_xenium(), _read_xenium()
    assigned_mol = _write_segger(sdata, tmp_path / "segger", legacy=legacy)
    tx_before = sdata["transcripts"].compute()

    add_segmentation(sdata, "segger", tmp_path / "segger")

    # only the Segger elements are added; the instrument data is unchanged
    assert set(sdata.shapes) == set(reference.shapes) | {"cell_boundaries_segger"}
    assert set(sdata.tables) == set(reference.tables) | {"table_segger"}
    assert set(sdata.labels) == set(reference.labels)
    for key in reference.shapes:
        assert reference[key].geom_equals(sdata[key]).all()
    tx = sdata["transcripts"].compute()
    pd.testing.assert_frame_equal(tx.drop(columns="cell_id_segger"), tx_before)

    # every transcript is kept; assignments match Segger; below-threshold and pre-filtered ones are unassigned
    got = tx.set_index("transcript_id")["cell_id_segger"]
    expected = assigned_mol.set_index("transcript_id")["expected_cell"]
    assert len(got) == len(tx_before)
    assert got.drop(expected.index).isna().all()
    assert len(got.drop(expected.index)) >= N_DROPPED
    assert (got.loc[expected.index].astype(str).to_numpy() == expected.to_numpy()).all()

    # boundaries are aligned with the transcripts; the table annotates them
    boundaries, table = sdata["cell_boundaries_segger"], sdata["table_segger"]
    assert get_transformation(boundaries, get_all=True) == get_transformation(sdata["transcripts"], get_all=True)
    assert table.uns["spatialdata_attrs"]["region"] == "cell_boundaries_segger"
    assert set(table.obs["cell_id"].astype(str)) == set(boundaries.index.astype(str)) == set(expected)
    assert table.X.sum() == len(expected)

    # one cell ID type for Segger: integers for legacy integer output, strings otherwise; polygons' index is `cell_id`
    assert boundaries.index.name == "cell_id"
    column_dtype, id_dtypes = ("UInt32", {"uint32"}) if legacy else ("string", {"object", "str"})
    assert str(got.dtype) == column_dtype
    assert str(boundaries.index.dtype) in id_dtypes
    assert str(table.obs["cell_id"].dtype) in id_dtypes

    # the result can be written
    sdata.write(tmp_path / "out.zarr")
    assert "cell_id_segger" in read_zarr(tmp_path / "out.zarr")["transcripts"].columns


def test_add_segger_overwrite(tmp_path: Path) -> None:
    sdata = _read_xenium()
    _write_segger(sdata, tmp_path / "segger", legacy=False)
    add_segmentation(sdata, "segger", tmp_path / "segger")
    with pytest.raises(ValueError, match="already exist"):
        add_segmentation(sdata, "segger", tmp_path / "segger")
    add_segmentation(sdata, "segger", tmp_path / "segger", overwrite=True)
    assert list(sdata["transcripts"].columns).count("cell_id_segger") == 1


def test_read_segger_validation_errors(tmp_path: Path) -> None:
    sdata = _read_xenium()
    out = tmp_path / "segger"
    _write_segger(sdata, out, legacy=False)

    # missing transcript key (neither transcript_id nor row_index)
    seg_file = out / "segger_segmentation.parquet"
    raw = pd.read_parquet(seg_file)
    raw.drop(columns="row_index").to_parquet(seg_file, index=False)
    with pytest.raises(ValueError, match="row_index"):
        read_segger(out)

    # missing segger_cell_id column
    raw.drop(columns="segger_cell_id").to_parquet(seg_file, index=False)
    with pytest.raises(ValueError, match="segger_cell_id"):
        read_segger(out)

    # restore transcripts, remove boundaries -> helpful FileNotFoundError mentioning `segger export`
    raw.to_parquet(seg_file, index=False)
    (out / "export" / "cell_boundaries.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="segger export"):
        read_segger(out)


def test_add_segger_row_index_out_of_bounds(tmp_path: Path) -> None:
    sdata = _read_xenium()
    out = tmp_path / "segger"
    _write_segger(sdata, out, legacy=False)
    seg_file = out / "segger_segmentation.parquet"
    df = pd.read_parquet(seg_file)
    df.loc[0, "row_index"] = 999_999_999
    df.to_parquet(seg_file, index=False)
    with pytest.raises(ValueError, match="out of bounds"):
        add_segmentation(sdata, "segger", out)


def test_add_segger_row_index_gene_mismatch(tmp_path: Path) -> None:
    import dask.dataframe as dd
    from spatialdata.models import PointsModel

    sdata = _read_xenium()
    out = tmp_path / "segger"
    _write_segger(sdata, out, legacy=False)

    # Reordering sdata.points["transcripts"] (same length, different row order) is caught by the feature_name check
    tx = sdata["transcripts"].compute().iloc[::-1].reset_index(drop=True)
    sdata.points["transcripts"] = PointsModel.parse(
        dd.from_pandas(tx, npartitions=2),
        feature_key="feature_name",
        transformations=get_transformation(sdata["transcripts"], get_all=True),
    )
    with pytest.raises(ValueError, match="Gene mismatch"):
        add_segmentation(sdata, "segger", out)


def test_add_segger_cell_without_polygon(tmp_path: Path) -> None:
    sdata = _read_xenium()
    out = tmp_path / "segger"
    _write_segger(sdata, out, legacy=False)
    boundaries_file = out / "export" / "cell_boundaries.parquet"
    gdf = gpd.read_parquet(boundaries_file)
    dropped = str(gdf.index[-1])
    gdf.iloc[:-1].to_parquet(boundaries_file)

    add_segmentation(sdata, "segger", out)
    # kept as delivered: the cell stays in the table and its transcripts keep their assignment, it has no polygon
    assert dropped not in sdata["cell_boundaries_segger"].index
    assert dropped in set(sdata["table_segger"].obs["cell_id"])
    assert (sdata["transcripts"]["cell_id_segger"].compute() == dropped).any()
