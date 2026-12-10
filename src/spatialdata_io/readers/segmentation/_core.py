"""Core of the segmentation readers: add one method's results to an existing SpatialData object.

A segmentation reader parses a method's output into three objects (the cell of each transcript, the cell
polygons and the count table) and passes them to :func:`add_segmentation_result`, which adds them to a
SpatialData object read from the instrument output, leaving the instrument data unchanged:

- ``transcripts["cell_id_<method>"]``: the cell assigned to each transcript, matched by transcript ID,
- ``cell_boundaries_<method>``: the method's cell polygons, in the transcripts' coordinate system,
- ``table_<method>``: the method's count matrix, annotating ``cell_boundaries_<method>``.

Methods that deliver a label image (mask) instead of transcript assignments, e.g. Cellpose or StarDist, are added
with :func:`add_segmentation_labels`, which derives the three objects from the mask.

Cell IDs have one type per method, taken from the index of the polygons: integers (``UInt32`` in the transcript
column, where a missing value means unassigned; ``uint32`` in the polygons' index and the table) or strings.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from anndata import AnnData
from geopandas import GeoDataFrame
from scipy.sparse import coo_matrix
from spatialdata import SpatialData, to_polygons
from spatialdata._logging import logger
from spatialdata.models import Labels2DModel, ShapesModel, TableModel
from spatialdata.transformations import BaseTransformation, get_transformation, set_transformation
from xarray import DataArray, DataTree

from spatialdata_io._constants._constants import SegmentationKeys

__all__ = ["add_segmentation", "add_segmentation_labels", "add_segmentation_result", "register_segmentation_reader"]

# plain strings (not enum members), so they can be written to zarr as table metadata
CELL_ID_PREFIX = SegmentationKeys.CELL_ID_PREFIX.value
CELL_BOUNDARIES_PREFIX = SegmentationKeys.CELL_BOUNDARIES_PREFIX.value
TABLE_PREFIX = SegmentationKeys.TABLE_PREFIX.value
LABELS_PREFIX = SegmentationKeys.LABELS_PREFIX.value
GENE_KEY = SegmentationKeys.GENE_KEY.value
POINTS_KEY = SegmentationKeys.POINTS_KEY.value
TRANSCRIPT_ID = SegmentationKeys.TRANSCRIPT_ID.value
ROW_INDEX = SegmentationKeys.ROW_INDEX.value
REGION_KEY = SegmentationKeys.REGION_KEY.value
INSTANCE_KEY = SegmentationKeys.INSTANCE_KEY.value

# a reader returns either (cell IDs by transcript ID, polygons, table) or a label image (mask)
SegmentationReader = Callable[..., "tuple[pd.Series[Any], GeoDataFrame, AnnData | None] | DataArray | DataTree"]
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


def _resolve_row_index(
    cell_ids: pd.Series[Any],
    points: Any,
    points_key: str,
    transcript_id_key: str,
) -> pd.Series[Any]:
    """Map 0-based row positions in the raw transcripts table (e.g. Segger >= 1.0 ``row_index``) to transcript IDs."""
    if not pd.api.types.is_integer_dtype(cell_ids.index.dtype):
        raise ValueError(f"`cell_ids` indexed by `{ROW_INDEX}` must have an integer index.")
    if not cell_ids.index.is_unique:
        raise ValueError("`cell_ids` contains duplicated transcript row indices.")
    row_idx = cell_ids.index.to_numpy(dtype="int64")
    expected_genes = cell_ids.attrs.get(GENE_KEY)
    gene_col = (points.attrs.get("spatialdata_attrs") or {}).get("feature_key") or GENE_KEY
    has_genes = expected_genes is not None and gene_col in points.columns
    pts_df = points[[transcript_id_key, gene_col] if has_genes else [transcript_id_key]].compute()
    tx_ids = pts_df[transcript_id_key].to_numpy()
    if len(row_idx) > 0 and (int(row_idx.min()) < 0 or int(row_idx.max()) >= len(tx_ids)):
        bad = int(row_idx.min()) if int(row_idx.min()) < 0 else int(row_idx.max())
        raise ValueError(
            f"`cell_ids` row index `{bad}` is out of bounds for `sdata.points['{points_key}']` "
            f"({len(tx_ids)} transcripts); `sdata` must hold the unmodified instrument transcripts."
        )
    if len(row_idx) > 0 and has_genes:
        got_genes = pts_df[gene_col].iloc[row_idx].astype(str).to_numpy(dtype=object)
        exp_genes = np.asarray(expected_genes, dtype=str).astype(object)
        mismatch = got_genes != exp_genes
        if bool(mismatch.any()):
            first = int(np.flatnonzero(mismatch)[0])
            raise ValueError(
                f"Gene mismatch at `{ROW_INDEX}={int(row_idx[first])}` (`sdata.points['{points_key}']` has "
                f"`{got_genes[first]}`, segmentation has `{exp_genes[first]}`); "
                "`sdata` must hold the unmodified instrument transcripts in their original row order."
            )
    resolved = cell_ids.copy()
    resolved.attrs.pop(GENE_KEY, None)
    resolved.index = pd.Index(tx_ids[row_idx], name=transcript_id_key)
    return resolved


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
    # Segger >= 1.0 drops transcript_id and stores 0-based row_index in the raw transcripts file.
    if cell_ids.index.name == ROW_INDEX:
        cell_ids = _resolve_row_index(cell_ids, points, points_key, transcript_id_key)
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
    # without a polygon, and polygons without a table row, are kept as delivered and reported.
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
        without_row = ~boundary_ids.isin(table_ids)
        if without_row.any():
            logger.warning(
                f"{int(without_row.sum())} of {len(boundary_ids)} polygons in `{boundaries_key}` have no row in the "
                f"`{method}` table (e.g. cells the method left out of its count table); they are kept as delivered."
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
    result = _READERS[method](path)
    if isinstance(result, DataArray | DataTree):
        return add_segmentation_labels(
            sdata, method, result, points_key=points_key, transcript_id_key=transcript_id_key, overwrite=overwrite
        )
    cell_ids, boundaries, table = result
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


def _affine_2d(element: Any, coordinate_system: str) -> np.ndarray:
    """3x3 affine matrix (x, y) of an element's transformation to ``coordinate_system``."""
    transformation = get_transformation(element, to_coordinate_system=coordinate_system)
    assert isinstance(transformation, BaseTransformation)
    return np.asarray(transformation.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")), dtype=float)


def _shared_coordinate_system(points: Any, labels: DataArray) -> str:
    points_all = get_transformation(points, get_all=True)
    labels_all = get_transformation(labels, get_all=True)
    assert isinstance(points_all, dict) and isinstance(labels_all, dict)
    points_systems, labels_systems = set(points_all), set(labels_all)
    shared = points_systems & labels_systems
    if not shared:
        raise ValueError(
            f"The transcripts ({sorted(points_systems)}) and the label image ({sorted(labels_systems)}) share no "
            "coordinate system, so transcripts cannot be placed in the mask."
        )
    return "global" if "global" in shared else sorted(shared)[0]


def trace_label_polygons(mask: np.ndarray, to_points: np.ndarray | None = None) -> GeoDataFrame:
    """Polygons of the labels of a 2D mask, indexed by label (``cell_id``), without the background (``0``).

    Pixel ``(row, col)`` covers ``[col, col + 1) x [row, row + 1)``: spatialdata's `to_polygons` puts pixel centres on
    whole numbers, so its polygons are shifted by half a pixel. ``to_points`` is an optional 3x3 affine matrix that
    maps these pixel coordinates to the transcripts' intrinsic coordinates.
    """
    traced = to_polygons(Labels2DModel.parse(DataArray(np.asarray(mask), dims=("y", "x"))))
    geometry = traced.geometry.translate(0.5, 0.5)
    if to_points is not None:
        a, b, xoff = to_points[0]
        d, e, yoff = to_points[1]
        geometry = geometry.affine_transform([a, b, d, e, xoff, yoff])
    return GeoDataFrame(
        geometry=geometry.to_numpy(), index=pd.Index(traced.index.to_numpy(dtype=np.int64), name=INSTANCE_KEY)
    )


def add_segmentation_labels(
    sdata: SpatialData,
    method: str,
    labels: DataArray | DataTree,
    points_key: str = POINTS_KEY,
    transcript_id_key: str = TRANSCRIPT_ID,
    gene_key: str | None = GENE_KEY,
    keep_labels: bool = False,
    overwrite: bool = False,
) -> SpatialData:
    """Add a label-image segmentation (e.g. Cellpose, StarDist) to ``sdata``.

    A label image gives a cell ID per pixel (``0`` = background) but no transcript assignments, so transcripts are
    assigned by position: each transcript gets the label of the pixel it lies in. Pixel ``(row, col)`` covers
    ``[col, col + 1) x [row, row + 1)`` in the label image's intrinsic coordinates (pixel corners on whole numbers,
    as in the openproblems segmentation task, which assigns transcripts by the floor of their coordinates).
    Transcripts on background or outside the label image stay unassigned.

    Adds ``cell_id_<method>`` to the transcripts, ``cell_boundaries_<method>`` (polygons traced from the mask, in the
    transcripts' coordinate system), ``table_<method>`` (counts of the assigned transcripts per cell and gene, one row
    per label, including labels without transcripts), all via :func:`add_segmentation_result`. The label image itself
    is stored only with ``keep_labels=True``, as ``cell_labels_<method>`` (optional element of RFC 6).

    Parameters
    ----------
    sdata
        SpatialData object read from the instrument output.
    method
        Segmentation method, e.g. ``"cellpose"``.
    labels
        2D label image, parsed with :class:`spatialdata.models.Labels2DModel`, with a transformation to a coordinate
        system shared with the transcripts. For a multiscale image, the full-resolution scale is used.
    points_key
        Name of the transcripts element in ``sdata``.
    transcript_id_key
        Column of the transcripts with the transcript IDs.
    gene_key
        Column of the transcripts with the gene names, used for the count table; ``None`` adds no table.
    keep_labels
        Whether to also store the label image as ``cell_labels_<method>``, e.g. for pixel-level metrics.
    overwrite
        Whether to replace elements of the same method that are already in ``sdata``.

    Returns
    -------
    The same SpatialData object, with the method's results added.
    """
    labels_key = f"{LABELS_PREFIX}{method}"
    if keep_labels and labels_key in sdata.labels and not overwrite:
        raise ValueError(f"['{labels_key}'] already exist in `sdata`; use `overwrite=True` to replace them.")
    full = labels["scale0"].image if isinstance(labels, DataTree) else labels
    if full.ndim != 2:
        raise ValueError(f"Expected a 2D label image, got dimensions {full.dims}.")
    points = sdata.points[points_key]
    for column in [transcript_id_key] + ([gene_key] if gene_key else []):
        if column not in points.columns:
            raise ValueError(f"`sdata.points['{points_key}']` has no `{column}` column.")

    # transcripts' intrinsic coordinates -> label image pixels
    system = _shared_coordinate_system(points, full)
    to_pixels = np.linalg.inv(_affine_2d(full, system)) @ _affine_2d(points, system)

    # 1. Label under each transcript; background and transcripts outside the image stay unassigned.
    mask = np.asarray(full.data)
    columns = [transcript_id_key, "x", "y"] + ([gene_key] if gene_key else [])
    tx = points[columns].compute()
    xy = np.column_stack([tx["x"].to_numpy(dtype=float), tx["y"].to_numpy(dtype=float), np.ones(len(tx))])
    pixel = xy @ to_pixels.T
    col, row = np.floor(pixel[:, 0]).astype(np.int64), np.floor(pixel[:, 1]).astype(np.int64)
    inside = (col >= 0) & (col < mask.shape[1]) & (row >= 0) & (row < mask.shape[0])
    label = np.zeros(len(tx), dtype=np.int64)
    label[inside] = mask[row[inside], col[inside]]
    cell_ids = pd.Series(
        pd.array(label, dtype="Int64"), index=pd.Index(tx[transcript_id_key].to_numpy(), name=transcript_id_key)
    ).mask(label == 0)

    # 2. Polygons traced from the mask. spatialdata's `to_polygons` puts pixel centres on whole numbers; shifting by
    # half a pixel puts pixel corners on whole numbers, as in the transcript lookup above. The polygons are then
    # moved into the transcripts' intrinsic coordinates, which `add_segmentation_result` expects.
    boundaries = trace_label_polygons(mask, np.linalg.inv(to_pixels))

    # 3. Counts of the assigned transcripts per cell (rows: every label of the mask) and gene.
    table = None
    if gene_key:
        cells = boundaries.index.to_numpy()
        genes = pd.Categorical(tx[gene_key])
        assigned = label > 0
        row_of = pd.Index(cells).get_indexer(label[assigned])
        counts = coo_matrix(
            (np.ones(int(assigned.sum()), dtype=np.uint32), (row_of, np.asarray(genes.codes)[assigned])),
            shape=(len(cells), len(genes.categories)),
        ).tocsr()
        table = AnnData(
            X=counts,
            obs=pd.DataFrame(index=pd.Index(cells.astype(str))),
            var=pd.DataFrame(index=pd.Index(genes.categories.astype(str))),
        )

    add_segmentation_result(
        sdata,
        method,
        cell_ids,
        boundaries,
        table,
        points_key=points_key,
        transcript_id_key=transcript_id_key,
        overwrite=overwrite,
    )
    if keep_labels:
        sdata.labels[labels_key] = labels
    return sdata
