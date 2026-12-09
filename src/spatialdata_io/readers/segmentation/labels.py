"""Reader for label-image (mask) segmentations, e.g. Cellpose and StarDist in the openproblems segmentation task.

The openproblems task (https://github.com/openproblems-bio/task_spatial_segmentation) stores the output of
mask-based methods as a SpatialData zarr with a ``segmentation`` label image. Such methods give no transcript
assignments; :func:`~spatialdata_io.experimental.add_segmentation_labels` assigns transcripts by position.
"""

from __future__ import annotations

from pathlib import Path

import spatialdata as sd
from xarray import DataArray, DataTree

from spatialdata_io._constants._constants import LabelSegmentationKeys
from spatialdata_io.readers.segmentation._core import register_segmentation_reader

__all__ = ["read_label_segmentation"]


def read_label_segmentation(
    path: str | Path, labels_key: str = LabelSegmentationKeys.LABELS.value
) -> DataArray | DataTree:
    """Read the label image of a mask-based segmentation from a SpatialData zarr (openproblems prediction format).

    Parameters
    ----------
    path
        SpatialData zarr written by the method, e.g. ``prediction.zarr`` of the openproblems segmentation task.
    labels_key
        Name of the label image in the zarr.

    Returns
    -------
    The label image, with its transformations, as delivered by the method.
    """
    sdata = sd.read_zarr(Path(path))
    if labels_key not in sdata.labels:
        raise ValueError(f"`{path}` has no label image `{labels_key}`; found {sorted(sdata.labels)}.")
    return sdata.labels[labels_key]


# The openproblems task writes Cellpose and StarDist outputs in the same format.
for _method in ("cellpose", "stardist"):
    register_segmentation_reader(_method)(read_label_segmentation)
