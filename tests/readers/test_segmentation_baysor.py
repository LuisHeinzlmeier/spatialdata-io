"""Tests for adding Baysor results to an existing SpatialData object.

The Baysor outputs are written by the tests in the formats of Baysor >= 0.7 (``FeatureCollection`` polygons,
``.loom`` counts, string cell IDs) and of older versions (``GeometryCollection`` polygons, ``.tsv`` counts, integer
cell IDs with ``0`` for noise), with the Xenium cells of the tiny fixture standing in for Baysor cells.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import mapping
from spatialdata import SpatialData, read_zarr
from spatialdata.transformations import get_transformation

from spatialdata_io.experimental import add_segmentation
from spatialdata_io.readers.segmentation.baysor import read_baysor
from spatialdata_io.readers.xenium import xenium

XENIUM_CSV_ONLY = Path(__file__).parent.parent / "fixtures" / "xenium-1.0.2-csv-tiny"
N_DROPPED = 100


def _read_xenium() -> SpatialData:
    return xenium(XENIUM_CSV_ONLY, morphology_mip=False, morphology_focus=False, aligned_images=False)


def _write_baysor(sdata: SpatialData, out: Path, legacy: bool) -> pd.DataFrame:
    """Write Baysor-like output for ``sdata``, using Xenium's cells; return the molecule table written."""
    out.mkdir()
    tx = sdata["transcripts"].compute()
    boundaries = sdata["cell_boundaries"]
    assigned = tx["cell_id"].isin(boundaries.index)

    mol = tx[["x", "y", "z", "feature_name", "transcript_id"]].rename(columns={"feature_name": "gene"})
    # Baysor may shift coordinates; assignments must be matched by transcript ID, not by position
    mol["x"] += 3.0
    mol["is_noise"] = ~assigned.to_numpy()
    if legacy:
        mol["cell"] = np.where(assigned, tx["cell_id"], 0)
        cell_name = {c: str(c) for c in boundaries.index}
    else:
        mol["cell"] = np.where(assigned, "CRtest-" + tx["cell_id"].astype(str), "")
        cell_name = {c: f"CRtest-{c}" for c in boundaries.index}
    # Baysor drops some molecules (e.g. filtered genes); they must stay in sdata as unassigned
    mol = mol.iloc[N_DROPPED:]
    mol.to_csv(out / "segmentation.csv", index=False)

    if legacy:
        geoms = [{**mapping(g), "cell": int(c)} for c, g in boundaries.geometry.items()]
        polygons = {"type": "GeometryCollection", "geometries": geoms}
    else:
        feats = [
            {"type": "Feature", "id": cell_name[c], "geometry": mapping(g)} for c, g in boundaries.geometry.items()
        ]
        polygons = {"type": "FeatureCollection", "features": feats}
    (out / "segmentation_polygons_2d.json").write_text(json.dumps(polygons))

    counts = pd.crosstab(mol["gene"], mol["cell"].astype(str))
    counts = counts.drop(columns=[c for c in ("0", "") if c in counts.columns])
    if legacy:
        counts.to_csv(out / "segmentation_counts.tsv", sep="\t")
    else:
        with h5py.File(out / "segmentation_counts.loom", "w") as f:
            f["matrix"] = counts.to_numpy()
            f["row_attrs/Name"] = counts.index.to_numpy().astype("S")
            f["col_attrs/Name"] = counts.columns.to_numpy().astype("S")
            f["col_attrs/n_transcripts"] = counts.sum(axis=0).to_numpy()
    return mol


@pytest.mark.parametrize("legacy", [False, True])
def test_add_baysor(tmp_path: Path, legacy: bool) -> None:
    sdata, reference = _read_xenium(), _read_xenium()
    mol = _write_baysor(sdata, tmp_path / "baysor", legacy=legacy)
    tx_before = sdata["transcripts"].compute()

    add_segmentation(sdata, "baysor", tmp_path / "baysor")

    # only the Baysor elements are added; the instrument data is unchanged
    assert set(sdata.shapes) == set(reference.shapes) | {"cell_boundaries_baysor"}
    assert set(sdata.tables) == set(reference.tables) | {"table_baysor"}
    assert set(sdata.labels) == set(reference.labels)
    for key in reference.shapes:
        assert reference[key].geom_equals(sdata[key]).all()
    tx = sdata["transcripts"].compute()
    pd.testing.assert_frame_equal(tx.drop(columns="cell_id_baysor"), tx_before)

    # every transcript is kept; assignments match Baysor by transcript ID; noise and dropped ones are unassigned
    got = tx.set_index("transcript_id")["cell_id_baysor"]
    expected = mol.set_index("transcript_id")["cell"].astype(str).where(~mol.set_index("transcript_id")["is_noise"])
    assert len(got) == len(tx_before)
    assert got.drop(expected.index).isna().all() and len(got.drop(expected.index)) == N_DROPPED
    assert got.loc[expected.index].isna().equals(expected.isna())
    assigned = expected.dropna()
    assert (got.loc[assigned.index].astype(str).to_numpy() == assigned.to_numpy()).all()

    # boundaries are aligned with the transcripts; the table annotates them
    boundaries, table = sdata["cell_boundaries_baysor"], sdata["table_baysor"]
    assert get_transformation(boundaries, get_all=True) == get_transformation(sdata["transcripts"], get_all=True)
    assert table.uns["spatialdata_attrs"]["region"] == "cell_boundaries_baysor"
    assert set(table.obs["cell_id"].astype(str)) == set(boundaries.index.astype(str)) == set(assigned)
    assert table.X.sum() == len(assigned)

    # one cell ID type for Baysor: integers for legacy output, strings otherwise; the polygons' index is `cell_id`
    assert boundaries.index.name == "cell_id"
    # strings: nullable in the column; plain strings ("object" with pandas < 3, "str" with pandas >= 3) elsewhere
    column_dtype, id_dtypes = ("UInt32", {"uint32"}) if legacy else ("string", {"object", "str"})
    assert str(got.dtype) == column_dtype
    assert str(boundaries.index.dtype) in id_dtypes
    assert str(table.obs["cell_id"].dtype) in id_dtypes

    # the result can be written
    sdata.write(tmp_path / "out.zarr")
    assert "cell_id_baysor" in read_zarr(tmp_path / "out.zarr")["transcripts"].columns


def test_add_baysor_overwrite(tmp_path: Path) -> None:
    sdata = _read_xenium()
    _write_baysor(sdata, tmp_path / "baysor", legacy=False)
    add_segmentation(sdata, "baysor", tmp_path / "baysor")
    with pytest.raises(ValueError, match="already exist"):
        add_segmentation(sdata, "baysor", tmp_path / "baysor")
    add_segmentation(sdata, "baysor", tmp_path / "baysor", overwrite=True)
    assert list(sdata["transcripts"].columns).count("cell_id_baysor") == 1


def test_read_baysor_requires_transcript_id(tmp_path: Path) -> None:
    sdata = _read_xenium()
    out = tmp_path / "baysor"
    _write_baysor(sdata, out, legacy=False)
    mol = pd.read_csv(out / "segmentation.csv").drop(columns="transcript_id")
    mol.to_csv(out / "segmentation.csv", index=False)
    with pytest.raises(ValueError, match="transcript_id"):
        read_baysor(out)


def test_add_baysor_cell_without_polygon(tmp_path: Path) -> None:
    sdata = _read_xenium()
    out = tmp_path / "baysor"
    _write_baysor(sdata, out, legacy=False)
    polygons = json.loads((out / "segmentation_polygons_2d.json").read_text())
    dropped = polygons["features"].pop()["id"]
    (out / "segmentation_polygons_2d.json").write_text(json.dumps(polygons))

    add_segmentation(sdata, "baysor", out)
    # kept as delivered: the cell stays in the table and its transcripts keep their assignment, it has no polygon
    assert dropped not in sdata["cell_boundaries_baysor"].index
    assert dropped in set(sdata["table_baysor"].obs["cell_id"])
    assert (sdata["transcripts"]["cell_id_baysor"].compute() == dropped).any()
