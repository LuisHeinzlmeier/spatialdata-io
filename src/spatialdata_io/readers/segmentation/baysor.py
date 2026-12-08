"""Reader for the output of Baysor (https://github.com/kharchenkolab/Baysor)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import pandas as pd
from anndata import AnnData
from geopandas import GeoDataFrame
from scipy.sparse import csr_matrix
from shapely.geometry import shape

from spatialdata_io._constants._constants import BaysorKeys
from spatialdata_io.readers.segmentation._core import register_segmentation_reader

__all__ = ["read_baysor"]


def _baysor_files(path: Path) -> tuple[Path, Path, Path | None]:
    """Locate the molecule CSV, the 2D polygons and the count matrix of a Baysor run.

    ``path`` is either the output directory or the molecule CSV. Baysor names the other outputs after the CSV
    (``-o out/foo.csv`` writes ``foo_polygons_2d.json`` and ``foo_counts.loom``), with ``segmentation`` as default.
    """
    csv = path / f"{BaysorKeys.DEFAULT_PREFIX.value}{BaysorKeys.MOLECULES_SUFFIX.value}" if path.is_dir() else path
    if not csv.is_file():
        raise FileNotFoundError(f"Baysor molecule assignments not found: `{csv}`.")
    prefix, folder = csv.stem, csv.parent

    polygon_suffixes = (BaysorKeys.POLYGONS_SUFFIX.value, BaysorKeys.POLYGONS_SUFFIX_LEGACY.value)
    polygons = next((p for s in polygon_suffixes if (p := folder / f"{prefix}{s}").is_file()), None)
    if polygons is None:
        raise FileNotFoundError(
            f"Baysor polygons not found next to `{csv}` (expected `{prefix}{BaysorKeys.POLYGONS_SUFFIX.value}`); "
            "run Baysor without `--polygon-format none`."
        )
    count_suffixes = (BaysorKeys.COUNTS_SUFFIX.value, BaysorKeys.COUNTS_SUFFIX_LEGACY.value)
    counts = next((p for s in count_suffixes if (p := folder / f"{prefix}{s}").is_file()), None)
    return csv, polygons, counts


def _baysor_cell_ids(cells: pd.Series[Any], noise: pd.Series[Any] | None) -> pd.Series[Any]:
    """Baysor cell IDs, with noise and unassigned molecules as missing values.

    Baysor >= 0.6 uses string IDs (e.g. ``CRa1b2c3-12``) and leaves noise empty; older versions use integers with
    ``0`` for noise. The IDs keep their type (nullable ``Int64`` or ``string``), so that they match the polygons.
    """
    ids: pd.Series[Any]
    if pd.api.types.is_numeric_dtype(cells.dtype):
        ids = cells.astype("Int64")
        unassigned = (ids.isna() | (ids == 0)).to_numpy(dtype=bool, na_value=True)
    else:
        labels = cells.astype("string")
        unassigned = (labels.isna() | (labels.str.strip() == "")).to_numpy(dtype=bool, na_value=True)
        ids = labels
    if noise is not None:
        unassigned = unassigned | noise.astype(bool).to_numpy()
    return ids.mask(unassigned)


def _read_baysor_polygons(path: Path) -> GeoDataFrame:
    """Read Baysor 2D polygons (``FeatureCollection`` or legacy ``GeometryCollection``), indexed by cell ID.

    The cell IDs keep the type they have in the file: strings for Baysor >= 0.6, integers for older versions.
    """
    with open(path) as f:
        data = json.load(f)
    if data.get("type") == "FeatureCollection":
        items = [
            (feat.get("id", (feat.get("properties") or {}).get("cell")), feat.get("geometry"))
            for feat in data["features"]
        ]
    elif data.get("type") == "GeometryCollection":
        items = [(geom.get("cell"), geom) for geom in data["geometries"]]
    else:
        raise ValueError(
            f"Unsupported Baysor polygon file `{path}`: expected a 2D GeoJSON FeatureCollection or GeometryCollection."
        )
    items = [(cell, geom) for cell, geom in items if cell is not None and geom and geom.get("coordinates")]
    cells = [cell for cell, _ in items]
    integer = all(isinstance(cell, int) for cell in cells)
    gdf = GeoDataFrame(
        geometry=[shape(geom) for _, geom in items],
        index=pd.Index(cells, dtype="int64") if integer else pd.Index([str(cell) for cell in cells], dtype=object),
    )
    gdf = gdf[~gdf.geometry.is_empty]
    if not gdf.index.is_unique:
        raise ValueError(f"Baysor polygon file `{path}` contains several polygons for the same cell.")
    return gdf


def _read_baysor_counts(path: Path) -> AnnData:
    """Read the Baysor count matrix (``.loom`` with genes x cells, or ``.tsv`` with genes as rows) as cells x genes."""
    if path.suffix == ".loom":
        with h5py.File(path, "r") as f:
            matrix = csr_matrix(f[BaysorKeys.LOOM_MATRIX.value][:].T)
            genes = f[BaysorKeys.LOOM_GENES.value][:].astype(str)
            cell_attrs = f[BaysorKeys.LOOM_CELL_ATTRS.value]
            col_attrs = {key: cell_attrs[key][:] for key in cell_attrs}
        cells = col_attrs.pop(BaysorKeys.LOOM_CELLS.value).astype(str)
        col_attrs.pop(BaysorKeys.LOOM_CELL_INDEX.value, None)
        obs = pd.DataFrame(
            {k: (v.astype(str) if v.dtype.kind in "SO" else v) for k, v in col_attrs.items() if v.ndim == 1},
            index=pd.Index(cells),
        )
        return AnnData(X=matrix, obs=obs, var=pd.DataFrame(index=pd.Index(genes)))
    counts = pd.read_csv(path, sep="\t", index_col=0)
    return AnnData(
        X=csr_matrix(counts.to_numpy().T),
        obs=pd.DataFrame(index=pd.Index(counts.columns.astype(str))),
        var=pd.DataFrame(index=pd.Index(counts.index.astype(str))),
    )


@register_segmentation_reader("baysor")
def read_baysor(
    path: str | Path,
    transcript_id_key: str = BaysorKeys.TRANSCRIPT_ID.value,
) -> tuple[pd.Series[Any], GeoDataFrame, AnnData | None]:
    """Read the output of Baysor (``segmentation.csv``, ``segmentation_polygons_2d.json``, ``segmentation_counts``).

    Baysor copies the columns of its input to ``segmentation.csv``, so the transcripts must be given to Baysor with
    their transcript ID column (e.g. Xenium ``transcripts.parquet``) and in the same coordinates as the transcripts of
    the SpatialData object (Xenium: microns). The polygons are then in the intrinsic coordinate system of the
    transcripts.

    The output is kept as delivered. Noise molecules are unassigned, and molecules Baysor filtered out are absent from
    the returned cell IDs; both become unassigned in :func:`~spatialdata_io.experimental.add_segmentation_result`.

    Parameters
    ----------
    path
        Baysor output directory, or the molecule CSV itself if Baysor was run with ``-o <dir>/<name>.csv``.
    transcript_id_key
        Column of the Baysor molecule CSV with the transcript IDs of the input.

    Returns
    -------
    The cell ID of each transcript (indexed by transcript ID; missing for noise molecules), the cell polygons indexed
    by cell ID, and the count table with the cell IDs as ``obs_names`` (``None`` if Baysor wrote no count matrix).
    """
    csv, polygons_path, counts_path = _baysor_files(Path(path))

    header = pd.read_csv(csv, nrows=0).columns
    if transcript_id_key not in header:
        raise ValueError(
            f"`{csv}` has no `{transcript_id_key}` column. Run Baysor on transcripts that include their transcript ID, "
            "so that the assignments can be matched by ID rather than by coordinates."
        )
    if BaysorKeys.CELL.value not in header:
        raise ValueError(f"`{csv}` has no `{BaysorKeys.CELL.value}` column; is it a Baysor molecule assignment file?")
    usecols = [transcript_id_key, BaysorKeys.CELL.value]
    if BaysorKeys.IS_NOISE.value in header:
        usecols.append(BaysorKeys.IS_NOISE.value)
    molecules = pd.read_csv(csv, usecols=usecols)

    transcript_ids = molecules[transcript_id_key]
    if not pd.api.types.is_integer_dtype(transcript_ids.dtype):
        transcript_ids = transcript_ids.astype(str)
    noise = molecules[BaysorKeys.IS_NOISE.value] if BaysorKeys.IS_NOISE.value in molecules else None
    cell_ids = _baysor_cell_ids(molecules[BaysorKeys.CELL.value], noise)
    cell_ids.index = pd.Index(transcript_ids.to_numpy(), name=transcript_id_key)

    boundaries = _read_baysor_polygons(polygons_path)
    table = _read_baysor_counts(counts_path) if counts_path is not None else None
    return cell_ids, boundaries, table
