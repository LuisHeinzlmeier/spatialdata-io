# API

This section documents the Application Programming Interface (API) for the `spatialdata_io` package.

```{eval-rst}
.. module:: spatialdata_io
```

## spatialdata-io

I/O for the `spatialdata` project.

### Readers

#### Spatial technologies

```{eval-rst}
.. autosummary::
   :toctree: generated

   codex
   cosmx
   curio
   dbit
   experimental.iss
   mcmicro
   merscope
   seqfish
   steinbock
   stereoseq
   visium
   visium_hd
   xenium
```

#### Data types

```{eval-rst}
.. autosummary::
   :toctree: generated

   generic
   image
   geojson
```

### Segmentation results

Add the results of segmentation methods (e.g. Proseg) to a SpatialData object read from the instrument output.

```{eval-rst}
.. currentmodule:: spatialdata_io

.. autosummary::
   :toctree: generated

   experimental.add_segmentation
   experimental.add_segmentation_labels
   experimental.add_segmentation_result
```

### Conversion functions

```{eval-rst}
.. currentmodule:: spatialdata_io

.. autosummary::
   :toctree: generated

   experimental.from_legacy_anndata
   experimental.to_legacy_anndata
```

### Utility functions

```{eval-rst}
.. currentmodule:: spatialdata_io

.. autosummary::
   :toctree: generated

   xenium_aligned_image
   xenium_explorer_selection
```
