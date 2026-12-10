from __future__ import annotations

from pathlib import Path

import anndata as ad
import dask.dataframe as dd
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely import box
from spatialdata import SpatialData, read_zarr
from spatialdata.models import PointsModel, ShapesModel, TableModel
from spatialdata.transformations import Scale, get_transformation

from spatialdata_io.experimental import add_segmentation, add_segmentation_result

N_TRANSCRIPTS = 2_000
N_CELLS = 20


def _instrument(string_ids: bool = False, seed: int = 0) -> tuple[SpatialData, np.ndarray]:
    """A small instrument-like object: transcripts in several partitions (index restarting per partition)."""
    rng = np.random.default_rng(seed)
    ids = np.arange(N_TRANSCRIPTS, dtype="uint64") + 281474976710659
    transcript_ids = np.array([f"tx{i}" for i in ids], dtype=object) if string_ids else ids
    df = pd.DataFrame(
        {
            "x": rng.uniform(0, 100, N_TRANSCRIPTS),
            "y": rng.uniform(0, 100, N_TRANSCRIPTS),
            "feature_name": pd.Categorical(rng.choice(["A", "B", "C"], N_TRANSCRIPTS)),
            "transcript_id": transcript_ids,
        }
    )
    parts = [df.iloc[i::4].reset_index(drop=True) for i in range(4)]
    scale = Scale([4.7, 4.7], axes=("x", "y"))
    points = PointsModel.parse(
        dd.concat([dd.from_pandas(p, npartitions=1) for p in parts]),
        feature_key="feature_name",
        transformations={"global": scale},
    )
    cells = ShapesModel.parse(
        gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], index=["aaa-1"]), transformations={"global": scale}
    )
    return SpatialData(points={"transcripts": points}, shapes={"cell_boundaries": cells}), transcript_ids


def _method_output(
    transcript_ids: np.ndarray, string_cells: bool = False, seed: int = 1
) -> tuple[pd.Series, gpd.GeoDataFrame, ad.AnnData]:
    """A method that drops 20 % of the transcripts and leaves 25 % of the kept ones unassigned."""
    rng = np.random.default_rng(seed)
    kept = transcript_ids[rng.random(len(transcript_ids)) < 0.8]
    cells = [f"cell-{i}" for i in range(N_CELLS)] if string_cells else list(range(N_CELLS))
    assigned = rng.random(len(kept)) < 0.75
    values = [cells[i] if a else None for i, a in zip(rng.integers(0, N_CELLS, len(kept)), assigned, strict=True)]
    cell_ids = pd.Series(pd.array(values, dtype="string" if string_cells else "Int64"), index=pd.Index(kept))
    boundaries = gpd.GeoDataFrame(geometry=[box(i, i, i + 1, i + 1) for i in range(N_CELLS)], index=cells)
    table = ad.AnnData(
        np.ones((N_CELLS, 3), dtype="uint32"),
        obs=pd.DataFrame(index=[str(c) for c in cells]),
        var=pd.DataFrame(index=["A", "B", "C"]),
    )
    return cell_ids, boundaries, table


@pytest.mark.parametrize(("string_ids", "string_cells"), [(False, False), (True, False), (False, True), (True, True)])
def test_add_segmentation_result(tmp_path: Path, string_ids: bool, string_cells: bool) -> None:
    sdata, transcript_ids = _instrument(string_ids)
    before = sdata.points["transcripts"].compute()
    cell_ids, boundaries, table = _method_output(transcript_ids, string_cells)

    add_segmentation_result(sdata, "m", cell_ids, boundaries, table)
    after = sdata.points["transcripts"].compute()

    # instrument data unchanged, all transcripts kept
    pd.testing.assert_frame_equal(after[before.columns], before)
    # cell of each transcript matched by ID; dropped transcripts unassigned
    expected = cell_ids.reindex(after["transcript_id"].to_numpy()).to_numpy()
    got = after["cell_id_m"].to_numpy()
    assert all((pd.isna(g) and pd.isna(e)) or str(g) == str(e) for g, e in zip(got, expected, strict=True))
    assert after["cell_id_m"].isna().sum() > 0
    # one nullable cell ID type for the method, shared by column, polygons and table
    # strings: nullable in the column; plain strings ("object" with pandas < 3, "str" with pandas >= 3) elsewhere
    column_dtype, id_dtypes = ("string", {"object", "str"}) if string_cells else ("UInt32", {"uint32"})
    assert str(after["cell_id_m"].dtype) == column_dtype
    shapes = sdata.shapes["cell_boundaries_m"]
    assert shapes.index.name == "cell_id"
    assert str(shapes.index.dtype) in id_dtypes
    obs = sdata.tables["table_m"].obs
    assert str(obs["cell_id"].dtype) in id_dtypes
    assert set(obs["cell_id"]) == set(shapes.index)
    # polygons in the transcripts' coordinate system; table annotates them
    assert get_transformation(shapes) == get_transformation(sdata.points["transcripts"])
    attrs = sdata.tables["table_m"].uns["spatialdata_attrs"]
    assert attrs == {"region": "cell_boundaries_m", "region_key": "region", "instance_key": "cell_id"}
    # the result can be written and read back
    sdata.write(tmp_path / "out.zarr")
    assert "cell_id_m" in read_zarr(tmp_path / "out.zarr").points["transcripts"].columns


def test_overwrite_and_errors() -> None:
    sdata, transcript_ids = _instrument()
    cell_ids, boundaries, table = _method_output(transcript_ids)
    add_segmentation_result(sdata, "m", cell_ids, boundaries, table)
    with pytest.raises(ValueError, match="already exist"):
        add_segmentation_result(sdata, "m", cell_ids, boundaries, table)
    add_segmentation_result(sdata, "m", cell_ids, boundaries, table, overwrite=True)
    assert list(sdata.points["transcripts"].columns).count("cell_id_m") == 1

    sdata, transcript_ids = _instrument()
    with pytest.raises(ValueError, match="duplicated transcript IDs"):
        add_segmentation_result(sdata, "m", pd.concat([cell_ids, cell_ids.iloc[:1]]), boundaries, table)
    with pytest.raises(ValueError, match="Unknown segmentation method"):
        add_segmentation(sdata, "not_a_method", "x")


def test_table_cell_without_polygon_is_kept_not_misattached() -> None:
    sdata, transcript_ids = _instrument()
    cell_ids, boundaries, table = _method_output(transcript_ids)
    boundaries = boundaries.drop(index=7)  # cell 7 has no polygon
    add_segmentation_result(sdata, "m", cell_ids, boundaries, table)
    obs = sdata.tables["table_m"].obs
    # every row keeps its own cell ID; cell 7 is not attached to another polygon
    assert (obs["cell_id"].astype(str).to_numpy() == obs.index.to_numpy()).all()
    assert 7 in set(obs["cell_id"])
    assert 7 not in set(sdata.shapes["cell_boundaries_m"].index)


def test_polygon_without_table_row_is_kept_and_reported() -> None:
    from unittest import mock

    from spatialdata_io.readers.segmentation import _core

    sdata, transcript_ids = _instrument()
    cell_ids, boundaries, table = _method_output(transcript_ids)
    table = table[
        table.obs_names != "7"
    ].copy()  # cell 7 has a polygon but no table row (e.g. Segger, < 10 transcripts)
    with mock.patch.object(_core.logger, "warning") as warn:
        add_segmentation_result(sdata, "m", cell_ids, boundaries, table)
    messages = [str(c.args[0]) for c in warn.call_args_list]
    assert any("1 of 20 polygons in `cell_boundaries_m` have no row" in m for m in messages), messages
    assert 7 in set(sdata.shapes["cell_boundaries_m"].index)
    assert 7 not in set(sdata.tables["table_m"].obs["cell_id"])


def test_no_warning_when_polygons_and_table_match() -> None:
    from unittest import mock

    from spatialdata_io.readers.segmentation import _core

    sdata, transcript_ids = _instrument()
    with mock.patch.object(_core.logger, "warning") as warn:
        add_segmentation_result(sdata, "m", *_method_output(transcript_ids))
    assert not any("polygons in" in str(c.args[0]) for c in warn.call_args_list)


def test_proseg_reader(tmp_path: Path) -> None:
    sdata, transcript_ids = _instrument()
    rng = np.random.default_rng(2)
    kept = transcript_ids[rng.random(N_TRANSCRIPTS) < 0.8]
    assignment = np.where(rng.random(len(kept)) < 0.75, rng.integers(0, N_CELLS, len(kept)).astype(float), np.nan)
    transcripts = pd.DataFrame(
        {
            "transcript_id": kept,
            "x": rng.uniform(0, 100, len(kept)),
            "y": rng.uniform(0, 100, len(kept)),
            "gene": pd.Categorical(rng.choice(["A", "B", "C"], len(kept))),
            "assignment": assignment,
        }
    )
    shapes = gpd.GeoDataFrame({"cell": np.arange(N_CELLS)}, geometry=[box(i, i, i + 1, i + 1) for i in range(N_CELLS)])
    table = ad.AnnData(
        np.ones((N_CELLS, 3), dtype="uint32"),
        obs=pd.DataFrame(
            {"cell": np.arange(N_CELLS), "region": pd.Categorical(["cell_boundaries"] * N_CELLS)},
            index=[str(i) for i in range(N_CELLS)],
        ),
        var=pd.DataFrame(index=["A", "B", "C"]),
    )
    SpatialData(
        points={"transcripts": PointsModel.parse(transcripts, feature_key="gene")},
        shapes={"cell_boundaries": ShapesModel.parse(shapes)},
        tables={"table": TableModel.parse(table, region="cell_boundaries", region_key="region", instance_key="cell")},
    ).write(tmp_path / "proseg-output.zarr")

    add_segmentation(sdata, "proseg", tmp_path / "proseg-output.zarr")
    after = sdata.points["transcripts"].compute()
    expected = pd.Series(assignment, index=kept).reindex(after["transcript_id"].to_numpy()).to_numpy()
    got = after["cell_id_proseg"].astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
    np.testing.assert_array_equal(got, expected)
    assert str(after["cell_id_proseg"].dtype) == "UInt32"
    assert len(sdata.shapes["cell_boundaries_proseg"]) == N_CELLS
    assert sdata.tables["table_proseg"].n_obs == N_CELLS
    # the written object can be read back
    sdata.write(tmp_path / "with_proseg.zarr")
    assert "cell_id_proseg" in read_zarr(tmp_path / "with_proseg.zarr").points["transcripts"].columns
