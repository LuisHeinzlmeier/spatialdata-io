"""Reader for the output of BIDCell (https://github.com/SydneyBioX/BIDCell).

BIDCell assigns transcripts to cells but writes only the cell mask and the count matrix (``expr_mat.csv``), not the
assignment of each transcript. This reader recovers the assignment by repeating BIDCell's own lookup in
``bidcell/processing/cell_gene_matrix.py`` on BIDCell's processed transcripts, which keep the instrument's transcript
IDs, and then checks that the counts it derives equal BIDCell's count matrix.

BIDCell's lookup: the mask (at ``target_pix_um`` microns per pixel) is resized with nearest-neighbour interpolation
to the instrument's pixel size (``base_pix_x``, ``base_pix_y``); each processed transcript is rounded to that pixel
grid and gets the label under it (``0`` = background). Transcripts that BIDCell filtered out (low quality value,
control probes, negative coordinates) are not in its processed transcripts and stay unassigned.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile
import yaml
from anndata import AnnData
from geopandas import GeoDataFrame
from scipy.sparse import csr_matrix

from spatialdata_io._constants._constants import BidcellKeys, SegmentationKeys
from spatialdata_io.readers.segmentation._core import register_segmentation_reader, trace_label_polygons

__all__ = ["read_bidcell"]

TRANSCRIPT_ID = SegmentationKeys.TRANSCRIPT_ID.value


def _natural_key(name: str) -> list[Any]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def _resized_index(n_pixels: int, n_source: int) -> np.ndarray:
    """Source index of each pixel of an OpenCV nearest-neighbour resize from ``n_source`` to ``n_pixels`` pixels."""
    scale = 1.0 / (n_pixels / n_source)
    return np.minimum(np.floor(np.arange(n_pixels) * scale).astype(np.int64), n_source - 1)


def _bidcell_labels(
    x: np.ndarray, y: np.ndarray, mask: np.ndarray, scale_pix_x: float, scale_pix_y: float
) -> np.ndarray:
    """Label under each processed transcript, as in BIDCell's ``make_cell_gene_mat`` (``0`` = none)."""
    height, width = mask.shape
    height_pix = int(np.round(height / scale_pix_y))
    width_pix = int(np.round(width / scale_pix_x))
    col = np.round(x / scale_pix_x).astype(np.int64)  # pandas' round, as in BIDCell: half to even
    row = np.round(y / scale_pix_y).astype(np.int64)
    inside = (col >= 0) & (col < width_pix) & (row >= 0) & (row < height_pix)
    labels = np.zeros(len(x), dtype=np.int64)
    src_rows = _resized_index(height_pix, height)
    src_cols = _resized_index(width_pix, width)
    labels[inside] = mask[src_rows[row[inside]], src_cols[col[inside]]]
    return labels


def _read_affine(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    table = pd.read_csv(path, sep="\t", header=None, index_col=0)
    return {str(k): str(v) for k, v in table.iloc[:, 0].items()}


@register_segmentation_reader("bidcell")
def read_bidcell(
    path: str | Path,
    timestamp: str = "last",
    data_dir: str | Path | None = None,
    transcript_id_key: str = TRANSCRIPT_ID,
) -> tuple[pd.Series[Any], GeoDataFrame, AnnData]:
    """Read the output of a BIDCell run, given its config file (YAML).

    Parameters
    ----------
    path
        BIDCell config file (YAML) of the run.
    timestamp
        Name of the run's directory under ``<data_dir>/model_outputs``; ``"last"`` takes the most recent one, as
        BIDCell does.
    data_dir
        BIDCell's data directory. By default the config's ``files.data_dir``, relative paths being resolved against the
        folder of the config file.
    transcript_id_key
        Column of BIDCell's processed transcripts with the instrument's transcript IDs.

    Returns
    -------
    The cell ID of each transcript that BIDCell assigned (indexed by transcript ID), the cell polygons traced from the
    mask in the transcripts' coordinates (microns), and BIDCell's count matrix as delivered.

    Raises
    ------
    ValueError
        If the counts derived from the recovered assignment differ from BIDCell's count matrix.
    """
    config_path = Path(path)
    with open(config_path) as f:
        config = yaml.safe_load(f)
    files = config[BidcellKeys.FILES.value]
    affine = config[BidcellKeys.AFFINE.value]
    transcripts_cfg = config.get(BidcellKeys.TRANSCRIPTS.value, {})
    testing = config.get(BidcellKeys.TESTING.value, {})
    dirs = config.get(BidcellKeys.EXPERIMENT_DIRS.value, {})

    root = Path(data_dir) if data_dir is not None else Path(files[BidcellKeys.DATA_DIR.value])
    if not root.is_absolute():
        root = (config_path.parent / root).resolve()

    outputs = root / BidcellKeys.MODEL_OUTPUTS.value
    if timestamp == "last":
        runs = sorted((p.name for p in outputs.iterdir() if p.is_dir()), key=_natural_key) if outputs.is_dir() else []
        if not runs:
            raise FileNotFoundError(f"No BIDCell runs found in `{outputs}`.")
        timestamp = runs[-1]
    epoch, step = testing.get("test_epoch", 1), testing.get("test_step", 4000)
    mask_path = (
        outputs
        / timestamp
        / dirs.get("test_output_dir", BidcellKeys.TEST_OUTPUT.value)
        / f"epoch_{epoch}_step_{step}_connected.tif"
    )
    expr_path = (
        root
        / files.get("dir_cgm", BidcellKeys.CELL_GENE_MATRICES.value)
        / timestamp
        / files.get("fp_expr", BidcellKeys.EXPRESSION.value)
    )
    transcripts_path = root / files.get("fp_transcripts_processed", BidcellKeys.TRANSCRIPTS_PROCESSED.value)
    for p in (mask_path, expr_path, transcripts_path):
        if not p.is_file():
            raise FileNotFoundError(f"BIDCell output not found: `{p}`.")

    target_pix_um = float(affine.get("target_pix_um", 1.0))
    scale_pix_x = float(affine["base_pix_x"]) / target_pix_um
    scale_pix_y = float(affine["base_pix_y"]) / target_pix_um
    scale_ts_x = float(affine["base_ts_x"]) / target_pix_um
    scale_ts_y = float(affine["base_ts_y"]) / target_pix_um
    x_col = transcripts_cfg.get("x_col", BidcellKeys.X.value)
    y_col = transcripts_cfg.get("y_col", BidcellKeys.Y.value)
    gene_col = transcripts_cfg.get("gene_col", BidcellKeys.GENE.value)

    # 1. Recover BIDCell's assignment on its processed transcripts.
    header = pd.read_csv(transcripts_path, nrows=0).columns
    if transcript_id_key not in header:
        raise ValueError(
            f"`{transcripts_path}` has no `{transcript_id_key}` column: run BIDCell on transcripts with their IDs, "
            "so that its assignment can be matched by ID."
        )
    tx = pd.read_csv(transcripts_path, usecols=[transcript_id_key, x_col, y_col, gene_col])
    mask = np.asarray(tifffile.imread(mask_path))
    labels = _bidcell_labels(tx[x_col].to_numpy(float), tx[y_col].to_numpy(float), mask, scale_pix_x, scale_pix_y)
    ids = tx[transcript_id_key]
    if not pd.api.types.is_integer_dtype(ids.dtype):
        ids = ids.astype(str)
    cell_ids = pd.Series(pd.array(labels, dtype="Int64"), index=pd.Index(ids.to_numpy(), name=transcript_id_key))
    cell_ids = cell_ids.mask(labels == 0)

    # 2. BIDCell's count matrix, kept as delivered, and the check against the recovered assignment.
    expr = pd.read_csv(expr_path, index_col=0)
    expr = expr.drop(columns=[BidcellKeys.CELL_ID.value], errors="ignore")
    assigned = labels > 0
    derived = (
        pd.crosstab(labels[assigned], tx[gene_col].to_numpy()[assigned])
        .reindex(index=expr.index, columns=expr.columns, fill_value=0)
        .to_numpy()
    )
    unknown_cells = set(np.unique(labels[assigned])) - set(expr.index)
    unknown_genes = set(tx[gene_col].to_numpy()[assigned]) - set(expr.columns)
    delivered = expr.to_numpy()
    if unknown_cells or unknown_genes or not np.array_equal(derived, delivered):
        differing = int((derived != delivered).any(axis=1).sum())
        raise ValueError(
            f"The counts derived from BIDCell's assignment differ from `{expr_path}`: {differing} cells differ, "
            f"{len(unknown_cells)} assigned cells and {len(unknown_genes)} genes are missing from the matrix. "
            "Check that the config matches the run."
        )
    table = AnnData(
        X=csr_matrix(delivered.astype(np.uint32)),
        obs=pd.DataFrame(index=pd.Index(expr.index.astype(str))),
        var=pd.DataFrame(index=pd.Index(expr.columns.astype(str))),
    )

    # 3. Polygons from the mask: mask pixels are processed-transcript units; undo BIDCell's scaling and shift to get
    # back to the transcripts' coordinates (microns).
    params = _read_affine(root / files.get("fp_affine", BidcellKeys.AFFINE_FILE.value))
    shifted = params.get("origin", "False") == "True"
    off_x = float(params.get("min_x", 0)) - float(params.get("global_shift_x", 0)) if shifted else 0.0
    off_y = float(params.get("min_y", 0)) - float(params.get("global_shift_y", 0)) if shifted else 0.0
    to_microns = np.array([[1 / scale_ts_x, 0, off_x / scale_ts_x], [0, 1 / scale_ts_y, off_y / scale_ts_y], [0, 0, 1]])
    boundaries = trace_label_polygons(mask, to_microns)
    return cell_ids, boundaries, table
