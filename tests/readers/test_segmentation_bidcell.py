"""Tests for the BIDCell reader.

The fixture is a BIDCell output folder (config, processed transcripts, mask, count matrix). Its count matrix is
computed here step by step as BIDCell's ``make_cell_gene_mat`` does (nearest-neighbour resize of the mask to the
instrument's pixel size, then each transcript rounded to that grid); the reader must reproduce it exactly.
"""

from __future__ import annotations

from pathlib import Path

import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
import tifffile
import yaml
from spatialdata import SpatialData
from spatialdata.models import PointsModel
from spatialdata.transformations import Scale, get_transformation

from spatialdata_io.experimental import add_segmentation
from spatialdata_io.readers.segmentation.bidcell import read_bidcell

PIX = 0.2125  # Xenium microns per pixel
RUN = "2026_12_09_10_00_00"
GENES = [f"G{i}" for i in range(8)]


def _bidcell_counts(tx: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    """BIDCell's count matrix, computed transcript by transcript as in ``make_cell_gene_mat``."""
    height, width = mask.shape
    height_pix, width_pix = int(np.round(height / PIX)), int(np.round(width / PIX))
    resized = np.zeros((height_pix, width_pix), dtype=mask.dtype)  # cv2.resize(..., INTER_NEAREST)
    for j in range(height_pix):
        for i in range(width_pix):
            resized[j, i] = mask[
                min(int(j * (1 / (height_pix / height))), height - 1),
                min(int(i * (1 / (width_pix / width))), width - 1),
            ]
    cells = np.unique(mask)[1:]
    counts = pd.DataFrame(0, index=cells, columns=["cell_id"] + GENES)
    counts["cell_id"] = cells
    x = tx["x_location"].div(PIX).round().astype(int)
    y = tx["y_location"].div(PIX).round().astype(int)
    for xi, yi, gene in zip(x, y, tx["feature_name"], strict=True):
        if 0 <= xi < width_pix and 0 <= yi < height_pix and resized[yi, xi] > 0:
            counts.loc[resized[yi, xi], gene] += 1
    return counts


def _write_bidcell(root: Path, seed: int = 0, shift: tuple[float, float] | None = None) -> tuple[pd.DataFrame, Path]:
    rng = np.random.default_rng(seed)
    data = root / "data"
    mask = np.zeros((30, 40), dtype=np.uint32)  # 1 micron per pixel
    mask[2:8, 3:10] = 1
    mask[12:20, 5:14] = 2
    mask[4:11, 20:29] = 4
    mask[22:27, 30:37] = 9
    out = data / "model_outputs" / RUN / "test_output"
    out.mkdir(parents=True)
    tifffile.imwrite(out / "epoch_1_step_60_connected.tif", mask)

    n = 2500
    tx = pd.DataFrame(
        {
            "transcript_id": rng.permutation(n).astype(np.int64) + 281474976710000,
            "feature_name": rng.choice(GENES, n),
            "x_location": rng.uniform(0, 41, n),
            "y_location": rng.uniform(0, 31, n),
        }
    )
    tx.loc[:299, "x_location"] = (rng.integers(0, int(40 / PIX), 300) + 0.5) * PIX  # ties of the rounding
    tx.to_csv(data / "transcripts_processed.csv")  # BIDCell writes its index too
    cgm = data / "cell_gene_matrices" / RUN
    cgm.mkdir(parents=True)
    _bidcell_counts(tx, mask).to_csv(cgm / "expr_mat.csv")

    config = {
        "files": {"data_dir": "data"},
        "affine": {"target_pix_um": 1.0, "base_pix_x": PIX, "base_pix_y": PIX, "base_ts_x": 1.0, "base_ts_y": 1.0},
        "transcripts": {"x_col": "x_location", "y_col": "y_location", "gene_col": "feature_name"},
        "testing_params": {"test_epoch": 1, "test_step": 60},
    }
    if shift is not None:  # BIDCell's shift_to_origin: processed = original - min
        pd.DataFrame(
            {"v": [1.0, 1.0, shift[0], shift[1], 0, 0, 0, 0, "True"]},
            index=[
                "scale_ts_x",
                "scale_ts_y",
                "min_x",
                "min_y",
                "size_x",
                "size_y",
                "global_shift_x",
                "global_shift_y",
                "origin",
            ],
        ).to_csv(data / "affine.csv", sep="\t", header=False)
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return tx, path


def test_read_bidcell_reproduces_its_counts(tmp_path: Path) -> None:
    tx, config = _write_bidcell(tmp_path)
    cell_ids, boundaries, table = read_bidcell(config)

    expected = pd.read_csv(tmp_path / "data" / "cell_gene_matrices" / RUN / "expr_mat.csv", index_col=0)
    assert list(table.obs_names) == ["1", "2", "4", "9"]
    assert (table.X.toarray() == expected[GENES].to_numpy()).all()
    assert int(cell_ids.notna().sum()) == int(expected[GENES].to_numpy().sum()) > 0
    assert set(cell_ids.dropna().astype(int)) <= {1, 2, 4, 9}
    assert sorted(boundaries.index) == [1, 2, 4, 9]
    # mask pixels are microns here: cell 2 covers [5, 14) x [12, 20)
    minx, miny, maxx, maxy = boundaries.loc[2].geometry.bounds
    assert (minx, miny, maxx, maxy) == pytest.approx((5, 12, 14, 20), abs=0.51)


def test_read_bidcell_raises_if_counts_differ(tmp_path: Path) -> None:
    _, config = _write_bidcell(tmp_path)
    path = tmp_path / "data" / "cell_gene_matrices" / RUN / "expr_mat.csv"
    expr = pd.read_csv(path, index_col=0)
    expr.iloc[0, 1] += 1
    expr.to_csv(path)
    with pytest.raises(ValueError, match="differ"):
        read_bidcell(config)


def test_read_bidcell_requires_transcript_ids(tmp_path: Path) -> None:
    _, config = _write_bidcell(tmp_path)
    path = tmp_path / "data" / "transcripts_processed.csv"
    pd.read_csv(path, index_col=0).drop(columns="transcript_id").to_csv(path)
    with pytest.raises(ValueError, match="transcript_id"):
        read_bidcell(config)


def test_add_bidcell(tmp_path: Path) -> None:
    # BIDCell shifted the transcripts to the origin; the polygons must come back in the instrument's microns
    shift = (100.0, 50.0)
    tx, config = _write_bidcell(tmp_path, shift=shift)
    instrument = tx.assign(x=tx.x_location + shift[0], y=tx.y_location + shift[1])[
        ["x", "y", "feature_name", "transcript_id"]
    ]
    points = PointsModel.parse(
        dd.from_pandas(instrument, npartitions=2),
        transformations={"global": Scale([1 / PIX, 1 / PIX], axes=("x", "y"))},
    )
    sdata = SpatialData(points={"transcripts": points})

    add_segmentation(sdata, "bidcell", config)

    after = sdata.points["transcripts"].compute()
    assert str(after["cell_id_bidcell"].dtype) == "UInt32"
    table = sdata.tables["table_bidcell"]
    assert int(after["cell_id_bidcell"].notna().sum()) == int(table.X.sum())
    shapes = sdata.shapes["cell_boundaries_bidcell"]
    assert get_transformation(shapes, get_all=True) == get_transformation(sdata.points["transcripts"], get_all=True)
    minx, miny, _, _ = shapes.loc[2].geometry.bounds
    assert (minx, miny) == pytest.approx((5 + shift[0], 12 + shift[1]), abs=0.51)
