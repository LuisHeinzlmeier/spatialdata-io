"""Core of the segmentation readers: add one method's results to an existing SpatialData object.

A segmentation reader parses a method's output into three objects (the cell of each transcript, the cell
polygons and the count table) and passes them to :func:`add_segmentation_result`, which adds them to a
SpatialData object read from the instrument output, leaving the instrument data unchanged:

- ``transcripts["cell_id_<method>"]``: the cell assigned to each transcript, matched by transcript ID,
- ``cell_boundaries_<method>``: the method's cell polygons, in the transcripts' coordinate system,
- ``table_<method>``: the method's count matrix, annotating ``cell_boundaries_<method>``.

Cell IDs have one type per method, taken from the index of the polygons: integers (``UInt32`` in the transcript
column, where a missing value means unassigned; ``uint32`` in the polygons' index and the table) or strings.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from spatialdata import SpatialData
from spatialdata._logging import logger
from spatialdata.models import ShapesModel, TableModel
from spatialdata.transformations import get_transformation, set_transformation

from spatialdata_io._constants._constants import SegmentationKeys

if TYPE_CHECKING:
    from anndata import AnnData
    from geopandas import GeoDataFrame

__all__ = ["add_segmentation", "add_segmentation_result", "register_segmentation_reader"]

# plain strings (not enum members), so they can be written to zarr as table metadata
CELL_ID_PREFIX = SegmentationKeys.CELL_ID_PREFIX.value
CELL_BOUNDARIES_PREFIX = SegmentationKeys.CELL_BOUNDARIES_PREFIX.value
TABLE_PREFIX = SegmentationKeys.TABLE_PREFIX.value
POINTS_KEY = SegmentationKeys.POINTS_KEY.value
TRANSCRIPT_ID = SegmentationKeys.TRANSCRIPT_ID.value
REGION_KEY = SegmentationKeys.REGION_KEY.value
INSTANCE_KEY = SegmentationKeys.INSTANCE_KEY.value

SegmentationReader = Callable[..., tuple["pd.Series[Any]", "GeoDataFrame", "AnnData | None"]]
_READERS: dict[str, SegmentationReader] = {}


def register_segmentation_reader(method: str) -> Callable[[SegmentationReader], SegmentationReader]:
    """Register a function that reads a segmentation method's output (used as a decorator by each reader)."""

    def decorator(func: SegmentationReader) -> SegmentationReader:
        if method in _READERS:
            raise ValueError(f"A segmentation reader for `{method}` is already registered.")
        _READERS[method] = func
        return func

    return decorator


def _cell_id_dtypes(
    index: pd.Index,
) -> tuple[Literal["UInt32", "UInt64", "string"], Literal["uint32", "uint64", "object"]]:
    """One cell ID type per method, taken from the polygons' index.

    Returns the nullable type of the transcript column (missing value = unassigned) and the matching non-nullable type
    of the polygons' index and the table's instance key, which never have missing values: ``("UInt32", "uint32")``
    (or 64-bit) for integer IDs, ``("string", "object")`` otherwise. Plain ``object`` strings are used in the polygons
    and the table, because anndata cannot write pandas' nullable ``string`` arrays with pandas < 3 by default.
    """
    integer = pd.api.types.is_integer_dtype(index.dtype) or (
        len(index) > 0 and pd.api.types.is_float_dtype(index.dtype) and bool((index == np.floor(index)).all())
    )
    if integer:
        small = len(index) == 0 or int(index.max()) < 2**32
        return ("UInt32", "uint32") if small else ("UInt64", "uint64")
    return "string", "object"


def _as_keys(values: Any, integer_ids: bool) -> np.ndarray:
    """Transcript IDs as comparable numpy keys: int64 for integer IDs, otherwise strings (object array)."""
    arr = np.asarray(values)
    if integer_ids:
        return arr.astype("int64")
    return arr.astype(str).astype(object)


def add_segmentation_result(
    sdata: SpatialData,
    method: str,
    cell_ids: pd.Series[Any],
    boundaries: GeoDataFrame,
    table: AnnData | None = None,
    points_key: str = POINTS_KEY,
    transcript_id_key: str = TRANSCRIPT_ID,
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
        Cell ID per transcript, indexed by transcript ID. Transcripts missing from it, or with a missing cell ID,
        are unassigned. Transcript IDs may be integers or strings.
    boundaries
        Cell polygons indexed by cell ID, in the intrinsic coordinate system of the transcripts. The index type
        (integer or string) sets the cell ID type of all added elements.
    table
        Count matrix with one row per cell; its ``obs_names`` are the cell IDs. Cells without a polygon are kept
        and reported.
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
    cell_col = f"{CELL_ID_PREFIX}{method}"
    boundaries_key = f"{CELL_BOUNDARIES_PREFIX}{method}"
    table_key = f"{TABLE_PREFIX}{method}"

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

    # One cell ID type for this method, taken from the polygons' index.
    id_dtype, index_dtype = _cell_id_dtypes(boundaries.index)
    boundary_ids = pd.Index(boundaries.index.astype(index_dtype), name=INSTANCE_KEY)

    # 1. Cell of each transcript, matched by transcript ID. The lookup uses sorted numpy arrays (not a pandas index)
    # and positional assignment, so it is safe when dask processes several partitions in parallel threads.
    integer_ids = pd.api.types.is_integer_dtype(cell_ids.index.dtype) and pd.api.types.is_integer_dtype(
        points[transcript_id_key].dtype
    )
    ids = _as_keys(cell_ids.index.to_numpy(), integer_ids)
    values = pd.Series(cell_ids.to_numpy()).astype(id_dtype).array
    order = np.argsort(ids, kind="stable")
    ids_sorted, values_sorted = ids[order], values[order]
    if len(ids_sorted) > 1 and bool((ids_sorted[1:] == ids_sorted[:-1]).any()):
        raise ValueError("`cell_ids` contains duplicated transcript IDs.")

    def _add_cell_ids(df: pd.DataFrame) -> pd.DataFrame:
        query = _as_keys(df[transcript_id_key].to_numpy(), integer_ids)
        take = np.full(len(query), -1, dtype=np.intp)
        if len(ids_sorted):
            pos = np.minimum(np.searchsorted(ids_sorted, query), len(ids_sorted) - 1)
            found = ids_sorted[pos] == query
            take[found] = pos[found]
        df = df.copy()
        df[cell_col] = values_sorted.take(take, allow_fill=True)  # -1 -> missing (unassigned)
        return df

    meta = points._meta.copy()
    meta[cell_col] = pd.Series([], dtype=id_dtype)
    new_points = points.map_partitions(_add_cell_ids, meta=meta)
    new_points.attrs.update(sdata.points[points_key].attrs)
    sdata.points[points_key] = new_points

    # 2. Cell polygons, in the coordinate system of the transcripts, indexed by `cell_id`.
    polygons = boundaries[["geometry"]].copy()
    polygons.index = boundary_ids
    polygons = ShapesModel.parse(polygons)
    set_transformation(polygons, get_transformation(sdata.points[points_key], get_all=True), set_all=True)
    sdata.shapes[boundaries_key] = polygons

    # 3. Count table, annotating the polygons. Each row keeps its own cell ID (no positional matching), so cells
    # without a polygon are kept as delivered and reported.
    if table is not None:
        table = table.copy()
        table.uns.pop("spatialdata_attrs", None)
        table_ids = pd.Index(table.obs_names).astype(index_dtype)
        table.obs[INSTANCE_KEY] = table_ids.array
        table.obs[REGION_KEY] = pd.Categorical([boundaries_key] * table.n_obs)
        without_polygon = ~table_ids.isin(boundary_ids)
        if without_polygon.any():
            logger.warning(
                f"{int(without_polygon.sum())} of {table.n_obs} cells in the `{method}` table have no polygon in "
                f"`{boundaries_key}`; they are kept as delivered."
            )
        sdata.tables[table_key] = TableModel.parse(
            table,
            region=boundaries_key,
            region_key=REGION_KEY,
            instance_key=INSTANCE_KEY,
        )
    return sdata


def add_segmentation(
    sdata: SpatialData,
    method: str,
    path: str | Path,
    points_key: str = POINTS_KEY,
    transcript_id_key: str = TRANSCRIPT_ID,
    overwrite: bool = False,
) -> SpatialData:
    """Read a segmentation method's output from ``path`` and add it to ``sdata``.

    Parameters
    ----------
    sdata
        SpatialData object read from the instrument output (e.g. with :func:`spatialdata_io.xenium`).
    method
        Segmentation method, e.g. ``"proseg"``.
    path
        Path to the method's output.
    points_key
        Name of the transcripts element in ``sdata``.
    transcript_id_key
        Column of the transcripts with the transcript IDs.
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
        sdata,
        method,
        cell_ids,
        boundaries,
        table,
        points_key=points_key,
        transcript_id_key=transcript_id_key,
        overwrite=overwrite,
    )
