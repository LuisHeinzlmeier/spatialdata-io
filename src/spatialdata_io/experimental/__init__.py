from spatialdata_io.converters.legacy_anndata import (
    from_legacy_anndata,
    to_legacy_anndata,
)
from spatialdata_io.readers.iss import iss
from spatialdata_io.readers.segmentation import add_segmentation, add_segmentation_labels, add_segmentation_result

_readers_technologies = [
    "iss",
]
_readers_file_types: list[str] = [
    # add experimental readers for new file types here
]
_segmentation = [
    "add_segmentation",
    "add_segmentation_labels",
    "add_segmentation_result",
]
_converters = [
    "from_legacy_anndata",
    "to_legacy_anndata",
]

__all__ = _readers_technologies + _readers_file_types + _segmentation + _converters
