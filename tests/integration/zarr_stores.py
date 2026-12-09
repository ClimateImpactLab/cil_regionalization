"""Zarr stores written byte by byte at zarr format 2, as the mortality
valued stores are, so that zarr 2 and zarr 3 read the same files. Each
array is uncompressed, and its chunks are its own or one chunk."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np


def write_store(
    path: Path,
    ds,
    *,
    chunks: dict | None = None,
    outside: dict | None = None,
) -> Path:
    """``ds``, an xarray Dataset, as a format 2 store at ``path``. A
    variable or coordinate takes its chunk shape from ``chunks`` under
    its name, and is one chunk otherwise. ``outside`` maps the names of
    files at the store's root that are no part of it to their bytes.
    Refuses if ``path`` is there."""
    path = Path(path)
    path.mkdir(parents=True)
    # xarray finds a coordinate that is not a dimension's by the names a
    # variable lists in "coordinates", as it writes them
    others = [name for name in ds.coords if name not in ds.dims]
    listed = {
        name: [c for c in others if set(ds[c].dims) <= set(variable.dims)]
        for name, variable in ds.data_vars.items()
    }
    alone = [c for c in others if not any(c in names for names in listed.values())]
    _write_json(path / ".zgroup", {"zarr_format": 2})
    _write_json(
        path / ".zattrs",
        {**ds.attrs, **({"coordinates": " ".join(alone)} if alone else {})},
    )
    for name, variable in ds.variables.items():
        attrs = dict(variable.attrs)
        if listed.get(name):
            attrs["coordinates"] = " ".join(listed[name])
        _write_array(
            path / str(name),
            np.asarray(variable.values),
            list(variable.dims),
            attrs,
            (chunks or {}).get(name),
        )
    for name, content in (outside or {}).items():
        (path / name).write_bytes(content)
    return path


def _write_json(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document))


def _write_array(path, values, dims, attrs, chunks) -> None:
    path.mkdir()
    if values.dtype.kind == "O":
        # strings as xarray holds them, written at a fixed width
        values = values.astype(str)
    if values.dtype.kind == "U":
        fill = ""
    elif values.dtype.kind == "f":
        fill = "NaN"
    else:
        # an integer coordinate with a fill value would read back masked
        fill = None
    shape = list(values.shape)
    chunks = list(chunks) if chunks is not None else shape
    _write_json(
        path / ".zarray",
        {
            "chunks": chunks,
            "compressor": None,
            "dtype": values.dtype.str,
            "fill_value": fill,
            "filters": None,
            "order": "C",
            "shape": shape,
            "zarr_format": 2,
        },
    )
    _write_json(path / ".zattrs", {"_ARRAY_DIMENSIONS": dims, **attrs})
    if not shape:
        (path / "0").write_bytes(values.tobytes())
        return
    grid = [range(-(-size // chunk)) for size, chunk in zip(shape, chunks)]
    for index in itertools.product(*grid):
        block = np.zeros(chunks, dtype=values.dtype)
        if values.dtype.kind == "f":
            block[...] = np.nan
        part = values[
            tuple(
                slice(i * chunk, min((i + 1) * chunk, size))
                for i, chunk, size in zip(index, chunks, shape)
            )
        ]
        block[tuple(slice(0, n) for n in part.shape)] = part
        (path / ".".join(str(i) for i in index)).write_bytes(block.tobytes())
