"""Reader for the output of Proseg (https://github.com/dcjones/proseg)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import spatialdata as sd

from spatialdata_io._constants._constants import ProsegKeys
from spatialdata_io.readers.segmentation._core import register_segmentation_reader

if TYPE_CHECKING:
    from anndata import AnnData
    from geopandas import GeoDataFrame

__all__ = ["read_proseg"]


@register_segmentation_reader("proseg")
def read_proseg(path: str | Path) -> tuple[pd.Series[Any], GeoDataFrame, AnnData]:
    """Read the SpatialData output of Proseg >= 3 (``proseg-output.zarr``, written with ``--output-spatialdata``).

    The output is kept as delivered. Transcripts that Proseg left out are absent from the returned cell IDs and become
    unassigned in :func:`~spatialdata_io.experimental.add_segmentation_result`.

    Parameters
    ----------
    path
        Path to ``proseg-output.zarr``.

    Returns
    -------
    The cell ID of each transcript (indexed by transcript ID; missing for transcripts Proseg kept but did not assign),
    the cell polygons indexed by cell ID, and the count table with the cell IDs as ``obs_names``.
    """
    proseg = sd.read_zarr(Path(path))

    tx = proseg.points[ProsegKeys.TRANSCRIPTS.value][
        [ProsegKeys.TRANSCRIPT_ID.value, ProsegKeys.ASSIGNMENT.value]
    ].compute()
    cell_ids = pd.Series(
        tx[ProsegKeys.ASSIGNMENT.value].to_numpy(),
        index=pd.Index(tx[ProsegKeys.TRANSCRIPT_ID.value].to_numpy(), name=ProsegKeys.TRANSCRIPT_ID.value),
    )

    boundaries = proseg.shapes[ProsegKeys.CELL_BOUNDARIES.value]
    if ProsegKeys.CELL.value in boundaries.columns:
        boundaries = boundaries.set_index(ProsegKeys.CELL.value)
    boundaries = boundaries[["geometry"]]

    table = proseg.tables[ProsegKeys.TABLE.value].copy()
    table.obs_names = pd.Index(table.obs[ProsegKeys.CELL.value].astype(str).to_numpy())
    return cell_ids, boundaries, table
