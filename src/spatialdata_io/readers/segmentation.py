"""Add the results of segmentation methods to an existing SpatialData object.

A segmentation reader takes a SpatialData object that was already read from the instrument output (for example
with :func:`spatialdata_io.xenium`) and adds one method's results to it, leaving everything else unchanged:

    - ``transcripts["cell_id_<method>"]``: the cell assigned to each transcript, matched by transcript ID,
    - ``cell_boundaries_<method>``: the method's cell polygons, in the transcripts' coordinate system,
    - ``table_<method>``: the method's count matrix, annotating ``cell_boundaries_<method>``.

Transcripts the method dropped stay in the object and are unassigned (missing value).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import spatialdata as sd
from spatialdata import SpatialData
from spatialdata.models import ShapesModel, TableModel
from spatialdata.transformations import get_transformation, set_transformation

if TYPE_CHECKING:
    from collections.abc import Callable

    from anndata import AnnData
    from geopandas import GeoDataFrame

__all__ = ["add_segmentation", "add_segmentation_result", "read_proseg"]

INSTANCE_KEY = "cell_id"
REGION_KEY = "region"


def _is_integer(dtype) -> bool:
    return pd.api.types.is_integer_dtype(dtype)


def _as_keys(arr: np.ndarray, integer_ids: bool) -> np.ndarray:
    """Transcript IDs as comparable numpy keys: int64 for integer IDs, otherwise strings (object array)."""
    if integer_ids:
        return np.asarray(arr).astype("int64")
    return np.asarray(arr).astype(str).astype(object)


def add_segmentation_result(
    sdata: SpatialData,
    method: str,
    cell_ids: pd.Series,
    boundaries: GeoDataFrame,
    table: AnnData | None = None,
    points_key: str = "transcripts",
    transcript_id_key: str = "transcript_id",
    overwrite: bool = False,
) -> SpatialData:
    """Add one segmentation method's results to ``sdata`` without changing the instrument data.

    Parameters
    ----------
    sdata
        SpatialData object read from the instrument output.
    method
        Name of the method; used as suffix of the added elements and column.
    cell_ids
        Cell ID per transcript, indexed by transcript ID. Transcripts missing from it are unassigned.
        Transcript IDs may be integers or strings; cell IDs may be numbers or strings.
    boundaries
        Cell polygons indexed by cell ID, in the intrinsic coordinate system of the transcripts.
    table
        Count matrix with one row per cell; its ``obs_names`` are the cell IDs.
    points_key
        Name of the transcripts element in ``sdata``.
    transcript_id_key
        Column of the transcripts with the transcript IDs.
    overwrite
        Whether to replace elements of the same method that are already in ``sdata``.

    Returns
    -------
    The same SpatialData object, with the method's results added.
    """
    cell_col = f"cell_id_{method}"
    boundaries_key = f"cell_boundaries_{method}"
    table_key = f"table_{method}"

    points = sdata.points[points_key]
    if transcript_id_key not in points.columns:
        raise ValueError(f"`sdata.points['{points_key}']` has no `{transcript_id_key}` column to match transcripts.")
    existing = {cell_col: cell_col in points.columns, boundaries_key: boundaries_key in sdata.shapes}
    if table is not None:
        existing[table_key] = table_key in sdata.tables
    if not overwrite and any(existing.values()):
        found = [k for k, v in existing.items() if v]
        raise ValueError(f"{found} already exist in `sdata`; use `overwrite=True` to replace them.")
    if existing[cell_col]:
        points = points.drop(columns=[cell_col])

    # 1. Cell of each transcript, matched by transcript ID. The lookup uses sorted numpy arrays (not a pandas index)
    # and is assigned by position, so it is safe when dask processes several partitions in parallel threads.
    # Integer IDs (e.g. Xenium) use a fast integer lookup; any other IDs (e.g. strings) are compared as strings.
    integer_ids = _is_integer(cell_ids.index.dtype) and _is_integer(points[transcript_id_key].dtype)
    ids = _as_keys(cell_ids.index.to_numpy(), integer_ids)
    values = cell_ids.to_numpy()
    numeric_values = np.issubdtype(values.dtype, np.number)
    out_dtype = "float64" if numeric_values else "object"
    values = values.astype(out_dtype)
    order = np.argsort(ids, kind="stable")
    ids_sorted, values_sorted = ids[order], values[order]
    if len(ids_sorted) > 1 and (ids_sorted[1:] == ids_sorted[:-1]).any():
        raise ValueError("`cell_ids` contains duplicated transcript IDs.")

    def _add_cell_ids(df: pd.DataFrame) -> pd.DataFrame:
        query = _as_keys(df[transcript_id_key].to_numpy(), integer_ids)
        out = np.full(len(query), np.nan, dtype=out_dtype)
        if len(ids_sorted):
            pos = np.minimum(np.searchsorted(ids_sorted, query), len(ids_sorted) - 1)
            found = ids_sorted[pos] == query
            out[found] = values_sorted[pos[found]]
        df = df.copy()
        df[cell_col] = out
        return df

    meta = points._meta.copy()
    meta[cell_col] = pd.Series(dtype=out_dtype)
    new_points = points.map_partitions(_add_cell_ids, meta=meta)
    new_points.attrs.update(sdata.points[points_key].attrs)
    sdata.points[points_key] = new_points

    # 2. Cell boundaries, in the coordinate system of the transcripts.
    boundaries = ShapesModel.parse(boundaries[["geometry"]])
    set_transformation(boundaries, get_transformation(sdata.points[points_key], get_all=True), set_all=True)
    sdata.shapes[boundaries_key] = boundaries

    # 3. Count table, annotating the boundaries.
    if table is not None:
        table = table.copy()
        table.uns.pop("spatialdata_attrs", None)
        table.obs[INSTANCE_KEY] = boundaries.index.to_numpy()[
            boundaries.index.get_indexer(pd.Index(table.obs_names).astype(boundaries.index.dtype))
        ]
        table.obs[REGION_KEY] = pd.Categorical([boundaries_key] * table.n_obs)
        sdata.tables[table_key] = TableModel.parse(
            table, region=boundaries_key, region_key=REGION_KEY, instance_key=INSTANCE_KEY
        )
    return sdata


def read_proseg(path: str | Path) -> tuple[pd.Series, GeoDataFrame, AnnData]:
    """Read the SpatialData output of Proseg >= 3 (``proseg-output.zarr``, written with ``--output-spatialdata``).

    Returns the cell ID per transcript (indexed by transcript ID; transcripts Proseg kept but did not assign are
    missing values), the cell polygons indexed by cell ID, and the count table indexed by cell ID. The output is
    kept as delivered: transcripts that Proseg left out are simply absent and become unassigned in
    :func:`add_segmentation_result`.
    """
    proseg = sd.read_zarr(Path(path))

    tx = proseg.points["transcripts"][["transcript_id", "assignment"]].compute()
    cell_ids = pd.Series(
        tx["assignment"].to_numpy(dtype="float64"),
        index=pd.Index(tx["transcript_id"].to_numpy().astype("int64"), name="transcript_id"),
        name="cell_id",
    )

    boundaries = proseg.shapes["cell_boundaries"]
    if "cell" in boundaries.columns:
        boundaries = boundaries.set_index("cell")
    boundaries = boundaries[["geometry"]]
    boundaries.index.name = None

    table = proseg.tables["table"].copy()
    table.obs_names = table.obs["cell"].astype(str).to_numpy()
    return cell_ids, boundaries, table


_READERS: dict[str, Callable[..., tuple[pd.Series, GeoDataFrame, AnnData | None]]] = {
    "proseg": read_proseg,
}


def add_segmentation(
    sdata: SpatialData,
    method: str,
    path: str | Path,
    points_key: str = "transcripts",
    overwrite: bool = False,
) -> SpatialData:
    """Read a segmentation method's output from ``path`` and add it to ``sdata``.

    Parameters
    ----------
    sdata
        SpatialData object read from the instrument output (e.g. with :func:`spatialdata_io.xenium`).
    method
        Segmentation method. Supported: ``"proseg"``.
    path
        Path to the method's output.
    points_key
        Name of the transcripts element in ``sdata``.
    overwrite
        Whether to replace elements of the same method that are already in ``sdata``.

    Returns
    -------
    The same SpatialData object, with ``cell_id_<method>``, ``cell_boundaries_<method>`` and ``table_<method>`` added.
    """
    if method not in _READERS:
        raise ValueError(f"Unknown segmentation method `{method}`. Supported: {sorted(_READERS)}.")
    cell_ids, boundaries, table = _READERS[method](path)
    return add_segmentation_result(
        sdata, method, cell_ids, boundaries, table, points_key=points_key, overwrite=overwrite
    )
