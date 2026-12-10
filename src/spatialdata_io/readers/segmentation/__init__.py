"""Segmentation readers: add the results of segmentation methods to an existing SpatialData object."""

from spatialdata_io.readers.segmentation import baysor, bidcell, labels, proseg, segger  # registers the readers
from spatialdata_io.readers.segmentation._core import (
    add_segmentation,
    add_segmentation_labels,
    add_segmentation_result,
    register_segmentation_reader,
)

__all__ = ["add_segmentation", "add_segmentation_labels", "add_segmentation_result", "register_segmentation_reader"]
