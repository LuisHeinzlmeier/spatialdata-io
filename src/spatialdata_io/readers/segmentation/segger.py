"""Reader for the output of Segger (https://github.com/dpeerlab/segger)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import anndata as ad
import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
from anndata import AnnData
from geopandas import GeoDataFrame

from spatialdata_io._constants._constants import SeggerKeys
from spatialdata_io.readers.segmentation._core import register_segmentation_reader

__all__ = ["read_segger"]

_NULL_CELL_TOKENS = frozenset({"", "-1", "-1.0", "none", "nan", "null", "na", "n/a", "unassigned", "unknown"})


def _segger_files(path: Path) -> tuple[Path, Path, Path | None]:
    """Locate the transcript assignments, the cell polygons and the count matrix of a Segger run.

    ``path`` is the Segger output directory (containing ``segger_segmentation.parquet`` and ``export/`` for
    Segger >= 1.0, or ``segger_transcripts.parquet`` and ``segger_cell_boundaries.parquet`` for older versions),
    an ``export`` directory, or the transcript parquet file itself.
    """
    export_dir = SeggerKeys.EXPORT_DIR.value
    if path.is_dir():
        tx_candidates = [
            path / SeggerKeys.SEGMENTATION_FILE.value,
            path / SeggerKeys.TRANSCRIPTS_FILE_LEGACY.value,
            path / export_dir / SeggerKeys.TRANSCRIPTS_FILE_EXPORT.value,
            path / SeggerKeys.TRANSCRIPTS_FILE_EXPORT.value,
        ]
        if path.name == export_dir:
            tx_candidates.append(path.parent / SeggerKeys.SEGMENTATION_FILE.value)
        tx_path = next((p for p in tx_candidates if p.is_file()), None)
        if tx_path is None:
            raise FileNotFoundError(
                f"Segger transcript assignments not found in `{path}` "
                f"(expected `{SeggerKeys.SEGMENTATION_FILE.value}`)."
            )
        folder = (
            path.parent if path.name == export_dir and not (path / SeggerKeys.BOUNDARIES_FILE.value).is_file() else path
        )
    else:
        if not path.is_file():
            raise FileNotFoundError(f"Segger transcript assignments not found: `{path}`.")
        tx_path = path
        folder = path.parent.parent if path.parent.name == export_dir else path.parent

    boundary_candidates = (
        folder / export_dir / SeggerKeys.BOUNDARIES_FILE.value,
        folder / SeggerKeys.BOUNDARIES_FILE.value,
        folder / SeggerKeys.BOUNDARIES_FILE_LEGACY.value,
    )
    boundaries = next((p for p in boundary_candidates if p.is_file()), None)
    if boundaries is None:
        raise FileNotFoundError(
            f"Segger cell boundaries not found in `{folder}` (expected "
            f"`{export_dir}/{SeggerKeys.BOUNDARIES_FILE.value}` or `{SeggerKeys.BOUNDARIES_FILE.value}`); "
            "run `segger export anndata boundaries` or `segger segment --export anndata boundaries`."
        )

    count_candidates = (
        folder / export_dir / SeggerKeys.COUNTS_FILE.value,
        folder / SeggerKeys.COUNTS_FILE.value,
        folder / SeggerKeys.COUNTS_FILE_LEGACY.value,
    )
    counts = next((p for p in count_candidates if p.is_file()), None)
    return tx_path, boundaries, counts


def _segger_cell_ids(tx: pd.DataFrame, integer_cells: bool) -> pd.Series[Any]:
    """Segger cell IDs, with unassigned and below-threshold transcripts masked as missing values.

    Segger >= 1.0 keeps candidate cell IDs on all predicted rows and marks high-confidence assignments with
    ``filtered == True``; older versions use ``bound == 1`` or ``segger_similarity >= similarity_threshold``.
    """
    cells = tx[SeggerKeys.SEGGER_CELL_ID.value]
    ids: pd.Series[Any]
    if pd.api.types.is_numeric_dtype(cells.dtype) and bool(cells.notna().any()):
        num = cells.astype("Int64")
        unassigned = (num.isna() | (num <= 0)).to_numpy(dtype=bool, na_value=True)
        ids = num if integer_cells else num.astype("string")
    else:
        labels = cells.astype("string").str.strip()
        unassigned = (labels.isna() | labels.str.lower().isin(_NULL_CELL_TOKENS)).to_numpy(dtype=bool, na_value=True)
        if integer_cells:
            ids = pd.to_numeric(labels.mask(unassigned), errors="raise").astype("Int64")
        else:
            ids = labels

    if SeggerKeys.FILTERED.value in tx:
        keep = tx[SeggerKeys.FILTERED.value].fillna(False).astype(bool).to_numpy()
        unassigned = unassigned | ~keep
    elif SeggerKeys.BOUND_LEGACY.value in tx:
        keep = tx[SeggerKeys.BOUND_LEGACY.value].fillna(False).astype(bool).to_numpy()
        unassigned = unassigned | ~keep
    elif {SeggerKeys.SIMILARITY.value, SeggerKeys.SIMILARITY_THRESHOLD.value} <= set(tx.columns):
        keep = (
            (tx[SeggerKeys.SIMILARITY.value] >= tx[SeggerKeys.SIMILARITY_THRESHOLD.value])
            .fillna(False)
            .to_numpy(dtype=bool)
        )
        if SeggerKeys.CONVERGED.value in tx:
            keep = keep & tx[SeggerKeys.CONVERGED.value].fillna(False).astype(bool).to_numpy()
        unassigned = unassigned | ~keep

    return ids.mask(unassigned)


def _read_segger_polygons(path: Path) -> GeoDataFrame:
    """Read Segger cell boundary polygons (GeoParquet), indexed by cell ID."""
    gdf = gpd.read_parquet(path)
    if SeggerKeys.CELL_ID.value in gdf.columns:
        gdf = gdf.set_index(SeggerKeys.CELL_ID.value)
    elif SeggerKeys.SEGGER_CELL_ID.value in gdf.columns:
        gdf = gdf.set_index(SeggerKeys.SEGGER_CELL_ID.value)
    if gdf.crs is not None:
        gdf.crs = None
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if pd.api.types.is_integer_dtype(gdf.index.dtype):
        gdf.index = pd.Index(gdf.index.to_numpy(dtype="int64"))
    else:
        gdf.index = pd.Index(gdf.index.astype(str).to_numpy(), dtype=object)
    if not gdf.index.is_unique:
        raise ValueError(f"Segger boundary file `{path}` contains several polygons for the same cell.")
    return gdf[["geometry"]]


def _read_segger_counts(path: Path) -> AnnData:
    """Read the Segger ``.h5ad`` count matrix with cell IDs as ``obs_names``."""
    table = ad.read_h5ad(path)
    if SeggerKeys.CELL_ID.value in table.obs:
        table.obs_names = pd.Index(table.obs[SeggerKeys.CELL_ID.value].astype(str).to_numpy())
    elif SeggerKeys.SEGGER_CELL_ID.value in table.obs:
        table.obs_names = pd.Index(table.obs[SeggerKeys.SEGGER_CELL_ID.value].astype(str).to_numpy())
    else:
        table.obs_names = pd.Index(table.obs_names.astype(str).to_numpy())
    return table


@register_segmentation_reader("segger")
def read_segger(
    path: str | Path,
    transcript_id_key: str = SeggerKeys.TRANSCRIPT_ID.value,
) -> tuple[pd.Series[Any], GeoDataFrame, AnnData | None]:
    """Read the output of Segger (``segger_segmentation.parquet``, ``export/cell_boundaries.parquet``, ``export/adata.h5ad``).

    Supports Segger >= 1.0 outputs (``segger segment`` with ``segger export anndata boundaries``, where transcripts are
    indexed by 0-based ``row_index`` into the raw instrument transcripts) as well as legacy Segger outputs
    (``segger_transcripts.parquet`` with ``transcript_id`` and ``bound``, ``segger_cell_boundaries.parquet`` and
    ``segger_adata.h5ad``).

    The output is kept as delivered. Below-threshold transcripts (``filtered == False`` or ``bound == 0``) are
    unassigned, and transcripts Segger filtered out before prediction (e.g. low ``qv`` or control probes) are absent
    from the returned cell IDs; both become unassigned in :func:`~spatialdata_io.experimental.add_segmentation_result`.

    Parameters
    ----------
    path
        Segger output directory, ``export`` directory, or the Segger transcript parquet file itself.
    transcript_id_key
        Column of the Segger transcript parquet with transcript IDs (used when present, e.g. in legacy Segger outputs;
        Segger >= 1.0 uses ``row_index`` instead).

    Returns
    -------
    The cell ID of each transcript (indexed by ``transcript_id`` when available, or by 0-based ``row_index`` for
    Segger >= 1.0; missing for unassigned transcripts), the cell polygons indexed by cell ID, and the count table with
    the cell IDs as ``obs_names`` (``None`` if no count matrix ``.h5ad`` was exported).
    """
    tx_path, polygons_path, counts_path = _segger_files(Path(path))

    schema_names = set(pq.read_schema(tx_path).names)
    if SeggerKeys.SEGGER_CELL_ID.value not in schema_names:
        raise ValueError(
            f"`{tx_path}` has no `{SeggerKeys.SEGGER_CELL_ID.value}` column; is it a Segger transcript assignment file?"
        )
    if transcript_id_key in schema_names:
        key_col = transcript_id_key
        index_name = transcript_id_key
    elif SeggerKeys.ROW_INDEX.value in schema_names:
        # Segger >= 1.0 drops transcript_id and stores 0-based row_index; _core maps it back to transcript_id.
        key_col = SeggerKeys.ROW_INDEX.value
        index_name = SeggerKeys.ROW_INDEX.value
    else:
        raise ValueError(
            f"`{tx_path}` has neither `{transcript_id_key}` nor `{SeggerKeys.ROW_INDEX.value}` to match transcripts."
        )

    columns = [key_col, SeggerKeys.SEGGER_CELL_ID.value]
    for optional_col in (
        SeggerKeys.FILTERED.value,
        SeggerKeys.BOUND_LEGACY.value,
        SeggerKeys.SIMILARITY.value,
        SeggerKeys.SIMILARITY_THRESHOLD.value,
        SeggerKeys.CONVERGED.value,
        *((SeggerKeys.FEATURE_NAME.value,) if index_name == SeggerKeys.ROW_INDEX.value else ()),
    ):
        if optional_col in schema_names:
            columns.append(optional_col)
    molecules = pd.read_parquet(tx_path, columns=columns)

    boundaries = _read_segger_polygons(polygons_path)
    cell_ids = _segger_cell_ids(molecules, integer_cells=pd.api.types.is_integer_dtype(boundaries.index.dtype))

    keys = molecules[key_col]
    if index_name == SeggerKeys.ROW_INDEX.value:
        cell_ids.index = pd.Index(keys.to_numpy(dtype="int64"), name=index_name)
        if SeggerKeys.FEATURE_NAME.value in molecules:
            cell_ids.attrs[SeggerKeys.FEATURE_NAME.value] = (
                molecules[SeggerKeys.FEATURE_NAME.value].astype(str).to_numpy()
            )
    else:
        if not pd.api.types.is_integer_dtype(keys.dtype):
            keys = keys.astype(str)
        cell_ids.index = pd.Index(keys.to_numpy(), name=index_name)

    table = _read_segger_counts(counts_path) if counts_path is not None else None
    return cell_ids, boundaries, table
