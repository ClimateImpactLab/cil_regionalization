"""Reads the zarr stores of a run whose leaf is a selection in a store,
``data.format = "zarr"``. It needs the ``[zarr]`` extra.

`inspect_store` reads one store's metadata, checks it against what the
run declares and gives the record its manifests keep. `read_group`
reads the selections of several leaves of one store at once and gives
each leaf the frame a NetCDF leaf of the same selection gives.

A store is opened from each array's own metadata, never from a copy of
it such as a .zmetadata, which can be stale and change what is read.
Its zarr format is read from its bytes. A zarr.json gives format 3,
and a .zgroup format 2.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from cil_regionalization.netcdf_io import (
    _as_text,
    _import_xarray,
    _is_label,
    _leaf_frame,
    _shown,
)

# the file that holds a store's metadata at its root, by zarr format
_FORMATS = (("zarr.json", 3), (".zgroup", 2))
# the files of zarr's metadata, at the root or in an array or a group
_METADATA = frozenset({"zarr.json", ".zgroup", ".zattrs", ".zarray", ".zmetadata"})
# the first bytes of a file that a store is taken for
_SIGNATURES = (
    (b"\x89HDF\r\n\x1a\n", "an HDF5 file such as NetCDF-4"),
    (b"CDF", "a classic NetCDF file"),
)


def zarr_version() -> str:
    """The version of zarr-python this process reads stores with, as the
    manifests record it beside each store's zarr format."""
    import zarr

    return zarr.__version__


@dataclass(frozen=True)
class Declared:
    """What a run declares of each of its stores. ``selecting`` pairs
    each level that selects in a store with the coordinate it selects
    along, and ``checked`` each level that picks a store with a
    coordinate of the store that has to hold its value. ``windows`` are
    the spans the run reduces over, and are empty when it reduces over
    none."""

    value_col: str
    subtract_col: Optional[str]
    other_variables: tuple[str, ...]
    region_dim: str
    time_dim: str
    selecting: tuple[tuple[str, str], ...]
    checked: tuple[tuple[str, str], ...]
    axis_values: tuple[tuple[str, str], ...]
    dropped_labels: tuple[str, ...]
    kind: str
    windows: tuple[tuple[float, float], ...]
    add_col: Optional[str] = None


@dataclass(frozen=True)
class Store:
    """What the dry run found of one store. ``absent`` pairs each line
    that says why declared leaves are not in the store with the leaves,
    by their place in the selections given. ``positions`` holds each
    leaf's index along each dimension it selects, and ``chunks`` the
    chunk length of the value along each dimension. ``held`` are the
    dimensions of one value that the coordinate of a level that picks
    the store lies along, which a leaf takes at their one position."""

    name: str
    path: Path
    refusals: tuple[str, ...]
    absent: tuple[tuple[str, tuple[int, ...]], ...]
    record: Optional[dict]
    positions: tuple[Optional[dict], ...]
    chunks: dict
    held: tuple[str, ...] = ()


def inspect_store(
    path: Path,
    name: str,
    picked: dict[str, str],
    selections: Sequence[dict[str, str]],
    declared: Declared,
) -> Store:
    """What store ``name`` at ``path`` holds of the leaves ``selections``,
    each a level's value by level, checked against ``declared``.
    ``picked`` holds the values of the levels that pick the store. Every
    value is compared as text. Nothing is refused for a NaN, since only
    a read of the values shows one."""
    leaves = tuple(range(len(selections)))
    nowhere = (None,) * len(selections)
    if not path.exists():
        where = ", ".join(f"{level}={value!r}" for level, value in picked.items())
        line = (
            f"store {name} is not there (tree.store"
            + (f" with {where}" if where else "")
            + f"), so {_leaves(len(leaves))} "
            + ("is" if len(leaves) == 1 else "are")
            + " missing"
        )
        return Store(name, path, (), ((line, leaves),), None, nowhere, {})
    refused = _not_a_store(path, name)
    if refused is not None:
        return Store(name, path, (refused,), (), None, nowhere, {})
    fmt = next(f for meta, f in _FORMATS if (path / meta).is_file())
    outside = _outside(path)
    try:
        ds = open_store(path, outside)
    except Exception as error:  # noqa: BLE001 - said in the refusal
        line = f"store {name} does not open as zarr: {error}"
        return Store(name, path, (line,), (), None, nowhere, {})
    record = {
        "store": name,
        "zarr_format": fmt,
        "zarr_python": zarr_version(),
        "consolidated_metadata": _consolidated(path, fmt),
        "chunks": {},
        "units": {},
        "dims": {},
        "years": None,
        "outside_hierarchy": sorted(outside),
    }
    with ds:
        refusals, absent, positions, held = _checked(
            ds, name, picked, selections, declared
        )
        for variable in _read(declared):
            if variable in ds.data_vars:
                units = ds[variable].attrs.get("units")
                record["chunks"][variable] = _chunks(ds[variable])
                record["units"][variable] = None if units is None else str(units)
                # in the order the variable is stored, which the chunks,
                # written with sorted keys, do not keep
                record["dims"][variable] = list(ds[variable].dims)
        record["years"] = _years(ds, declared.time_dim)
        refusals += _short_windows(name, record["years"], declared.windows)
    return Store(
        name,
        path,
        tuple(refusals),
        tuple(absent),
        record,
        tuple(positions),
        record["chunks"].get(declared.value_col, {}),
        tuple(held),
    )


def _not_a_store(path: Path, name: str) -> Optional[str]:
    """Why ``path`` cannot be read as a store, from its bytes, or None."""
    if path.is_file():
        with path.open("rb") as f:
            head = f.read(8)
        kind = next((what for sign, what in _SIGNATURES if head.startswith(sign)), None)
        return (
            f"store {name} is a file beginning {head!r}"
            + (f", {kind}" if kind else "")
            + ". data.format='zarr' reads a zarr store, a folder holding "
            "zarr.json or .zgroup."
        )
    fmt = next((f for meta, f in _FORMATS if (path / meta).is_file()), None)
    if fmt is None:
        return f"store {name} is a folder with no zarr.json or .zgroup."
    version = zarr_version()
    if fmt == 3 and int(version.split(".")[0]) < 3:
        return (
            f"store {name} is zarr format 3, which zarr {version} does not "
            f"read. zarr 3 reads it, and needs Python 3.11 or later."
        )
    return None


def _outside(path: Path) -> list[str]:
    """The names at the root of the store at ``path`` that are neither an
    array, a group nor zarr's metadata. The folders inside an array are
    not listed, since they hold its chunks."""
    names = []
    for entry in path.iterdir():
        if entry.name in _METADATA:
            continue
        if entry.is_dir() and any(
            (entry / meta).is_file() for meta in ("zarr.json", ".zarray", ".zgroup")
        ):
            continue
        names.append(entry.name)
    return names


def open_store(path: Path, outside: Sequence[str] = ()):
    """The store at ``path`` as an xarray Dataset whose arrays are read
    when used, opened from each array's own metadata. zarr 3 warns once
    for each name in ``outside``, objects at the root that are no part
    of the store, and that warning alone is silenced."""
    xr = _import_xarray()
    with warnings.catch_warnings():
        for name in outside:
            warnings.filterwarnings(
                "ignore",
                message=f"Object at {re.escape(name)} is not recognized as a "
                f"component of a Zarr hierarchy",
            )
        return xr.open_zarr(path, consolidated=False, chunks=None)


def _consolidated(path: Path, fmt: int) -> bool:
    """Whether the store holds a consolidated copy of its metadata, which
    the reader does not read."""
    if fmt == 2:
        return (path / ".zmetadata").is_file()
    root = json.loads((path / "zarr.json").read_text())
    return root.get("consolidated_metadata") is not None


def _read(declared: Declared) -> list[str]:
    """The variables a leaf reads, the value first."""
    return [
        declared.value_col,
        *([declared.add_col] if declared.add_col else []),
        *([declared.subtract_col] if declared.subtract_col else []),
        *declared.other_variables,
    ]


def _chunks(variable) -> dict:
    chunks = variable.encoding.get("chunks") or variable.shape
    return {dim: int(n) for dim, n in zip(variable.dims, chunks)}


def _years(ds, time_dim: str) -> Optional[list]:
    """The values of the time coordinate, or its positions when it has
    none, as a NetCDF leaf gives them."""
    if time_dim in ds.coords:
        return [v.item() for v in np.atleast_1d(ds[time_dim].values)]
    if time_dim in ds.dims:
        return list(range(ds.sizes[time_dim]))
    return None


def _short_windows(name: str, years, windows) -> list[str]:
    if not years:
        return []
    have = set(years)
    lines = []
    for lo, hi in windows:
        lacking = [y for y in range(math.ceil(lo), math.floor(hi) + 1) if y not in have]
        if lacking:
            needs = ", ".join(str(y) for y in lacking[:3]) + (
                f" and {len(lacking) - 3} more" if len(lacking) > 3 else ""
            )
            lines.append(
                f"store {name} has years {min(years)} to {max(years)}, and the "
                f"window {lo:g} to {hi:g} needs {needs}. A window over fewer "
                f"years than its span is refused."
            )
    return lines


def _leaves(n: int) -> str:
    return f"{n} declared {'leaf' if n == 1 else 'leaves'}"


def _checked(ds, name, picked, selections, declared: Declared):
    """The refusals of store ``name``, the declared leaves it lacks,
    each leaf's index along each dimension it selects, and the
    dimensions of one value that hold the store's own level."""
    refusals: list[str] = []
    absent: list[tuple[str, tuple[int, ...]]] = []
    positions: list[Optional[dict]] = [{} for _ in selections]
    keys = {
        declared.value_col: "data.value_col",
        declared.add_col: "data.add_col",
        declared.subtract_col: "data.subtract_col",
        **{v: "data.denominator_col" for v in declared.other_variables},
    }
    present = []
    for variable in _read(declared):
        if variable in ds.data_vars:
            present.append(variable)
        else:
            refusals.append(
                f"store {name} has no variable {variable!r}, which "
                f"{keys[variable]} names (variables: {sorted(ds.data_vars)})."
            )
    region, time = declared.region_dim, declared.time_dim
    for variable in present:
        dims = ds[variable].dims
        for dim, key in ((region, "data.region_dim"), (time, "stats.time_col")):
            if dim not in dims:
                refusals.append(
                    f"{variable} in {name} has no dimension {dim!r}, which {key} "
                    f"names (dims: {list(dims)})."
                )
        units = ds[variable].attrs.get("units")
        if declared.kind == "extensive" and units is not None and "%" in str(units):
            refusals.append(
                f"{variable} in {name} has units {str(units)!r}, a ratio, and "
                f"summing it across regions under kind='extensive' would be "
                f"meaningless."
            )
    value, other = declared.value_col, declared.subtract_col
    if value in present and other in present:
        # The order of the dimensions is not refused. A selection by name
        # reads the chunks each dimension's chunk length gives, whatever
        # the order, and the subtraction pairs rows by key.
        if set(ds[other].dims) != set(ds[value].dims):
            refusals.append(
                f"{other} in {name} has dims {ds[other].dims} and {value} has "
                f"{ds[value].dims}. data.subtract_col takes one variable off "
                f"another of the same dimensions."
            )
        units = [ds[v].attrs.get("units") for v in (value, other)]
        if units[0] != units[1]:
            said = [repr(str(u)) if u is not None else "no unit" for u in units]
            refusals.append(
                f"{value} is in {said[0]} and {other} in {said[1]} in {name}. A "
                f"difference needs one unit, and no setting can treat two units "
                f"as the same. Run it again once both variables state the same "
                f"units."
            )

    added = declared.add_col
    if value in present and added in present:
        if set(ds[added].dims) != set(ds[value].dims):
            refusals.append(
                f"{added} in {name} has dims {ds[added].dims} and {value} has "
                f"{ds[value].dims}. data.add_col adds one variable to another "
                f"of the same dimensions."
            )
        units = [ds[v].attrs.get("units") for v in (value, added)]
        if units[0] != units[1]:
            said = [repr(str(u)) if u is not None else "no unit" for u in units]
            refusals.append(
                f"{value} is in {said[0]} and {added} in {said[1]} in {name}. A "
                f"sum needs one unit, and no setting can treat two units as "
                f"the same. Run it again once both variables state the same "
                f"units."
            )

    selected: dict[str, str] = {}
    for level, coord in declared.selecting:
        if coord not in ds.coords:
            refusals.append(
                f"store {name} has no coordinate {coord!r} for tree level {level} "
                f"(coordinates: {sorted(ds.coords)}). data.level_coords maps a "
                f"level to the coordinate that holds it when the names differ."
            )
            continue
        if ds[coord].ndim > 1:
            refusals.append(
                f"store {name}: coordinate {coord!r} for tree level {level} lies "
                f"along {ds[coord].dims}, and a level selects along one dimension "
                f"or holds one value."
            )
            continue
        # a coordinate with no dimension holds the store's one value of its
        # level, and a leaf selects nothing along it
        dim = ds[coord].dims[0] if ds[coord].ndim == 1 else None
        if dim is not None and dim in selected.values():
            twin = next(lv for lv, d in selected.items() if d == dim)
            refusals.append(
                f"store {name}: tree levels {twin} and {level} both select along "
                f"{dim!r}."
            )
            continue
        if dim is not None:
            selected[level] = dim
            for variable in present:
                if dim not in ds[variable].dims:
                    refusals.append(
                        f"{variable} in {name} does not lie along {dim!r}, which "
                        f"tree level {level} selects along."
                    )
        texts = [_as_text(v) for v in np.atleast_1d(ds[coord].values)]
        first = {}
        for i, text in enumerate(texts):
            first.setdefault(text, i)
        for wanted in dict.fromkeys(selection[level] for selection in selections):
            count = texts.count(wanted)
            if count > 1:
                times = "twice" if count == 2 else f"{count} times"
                refusals.append(
                    f"store {name}: coordinate {coord} holds {wanted!r} {times}, so "
                    f"a selection by it is not one member."
                )
            elif count == 0:
                lacking = tuple(
                    i for i, sel in enumerate(selections) if sel[level] == wanted
                )
                held = f"{len(texts)} value{'' if len(texts) == 1 else 's'}"
                absent.append(
                    (
                        f"store {name} has no {level} {wanted!r}, which "
                        f"tree.expect.{level} declares. Its coordinate {coord} "
                        f"holds {held}, {_shown(texts)}, so {_leaves(len(lacking))} "
                        f"{'is' if len(lacking) == 1 else 'are'} not in it.",
                        lacking,
                    )
                )
        for i, selection in enumerate(selections):
            if (
                dim is not None
                and selection[level] in first
                and positions[i] is not None
            ):
                positions[i][dim] = first[selection[level]]
    for _, lacking in absent:
        for i in lacking:
            positions[i] = None

    held: list[str] = []
    for level, coord in declared.checked:
        refusals += _store_level(ds, name, level, coord, picked[level])
        # The store's one value of its level may lie along a dimension of
        # that one value, as a store of one batch holds a dimension batch
        # of length one. A leaf takes it at its one position. Whether the
        # value is the level's is the refusal above, and not the
        # dimension's.
        if coord in ds.coords and ds[coord].ndim == 1 and ds[coord].size == 1:
            held.append(ds[coord].dims[0])
    axes = dict(declared.axis_values)
    for axis, held in axes.items():
        refusals += _axis(ds, name, axis, held)
    for label in declared.dropped_labels:
        if label not in ds.coords:
            refusals.append(
                f"store {name} has no coordinate {label!r}, which "
                f"data.dropped_labels names (coordinates: {sorted(ds.coords)})."
            )
        elif not _is_label(ds, label, region, time):
            refusals.append(
                f"store {name}: coordinate {label!r} lies along {ds[label].dims}, "
                f"and data.dropped_labels names labels, coordinates along the "
                f"region or the time. One that holds one value is an axis, "
                f"declared in data.axis_values."
            )

    known = {
        region,
        time,
        *selected.values(),
        *(a for a in axes if a in ds.dims),
        *held,
    }
    for variable in present:
        for dim in ds[variable].dims:
            if dim in known:
                continue
            if dim not in ds.coords:
                refusals.append(
                    f"{variable} in {name} has dimension {dim!r} of length "
                    f"{ds.sizes[dim]} with no coordinate, which no tree level "
                    f"selects. A level selects along a coordinate and "
                    f"data.axis_values names one, so no key declares it, and a "
                    f"store that holds it is refused."
                )
                continue
            refusals.append(
                f"{variable} in {name} has dimension {dim!r} of length "
                f"{ds.sizes[dim]}, which no tree level selects. A dimension "
                f"of several values is a tree level, and one of one value is "
                f"an axis, in data.axis_values."
            )
    named = {
        region,
        time,
        *(coord for _, coord in declared.selecting),
        *(coord for _, coord in declared.checked),
        *axes,
        *declared.dropped_labels,
    }
    for coord in dict.fromkeys(c for v in present for c in ds[v].coords):
        if coord in named or coord in ds.dims:
            # a dimension of its own no level selects is refused above
            continue
        values = np.atleast_1d(ds[coord].values)
        if _is_label(ds, coord, region, time):
            refusals.append(
                f"store {name} has label {coord!r} along {ds[coord].dims}, which "
                f"data.dropped_labels does not name."
            )
        elif values.size == 1:
            refusals.append(
                f"store {name} has coordinate {coord!r} of one value, "
                f"{_as_text(values[0])!r}, which no key declares. "
                f"data.level_coords takes it if it holds a tree level, "
                f"data.axis_values otherwise."
            )
        else:
            refusals.append(
                f"store {name} has coordinate {coord!r} along {ds[coord].dims}, "
                f"holding several values. No key declares such a coordinate, so "
                f"a store that holds one is refused."
            )
    return refusals, absent, positions, held


def _store_level(ds, name, level, coord, value) -> list[str]:
    """Why coordinate ``coord`` does not hold ``value``, the store's own
    value of the level that picks it, or nothing."""
    if coord not in ds.coords:
        return [
            f"store {name} has no coordinate {coord!r}, which data.level_coords "
            f"says holds level {level!r} (coordinates: {sorted(ds.coords)})."
        ]
    values = np.atleast_1d(ds[coord].values)
    if values.size != 1:
        return [
            f"store {name}: coordinate {coord!r}, which data.level_coords says "
            f"holds level {level!r}, holds {values.size} values, and a store "
            f"holds one value of a level in tree.store."
        ]
    held = _as_text(values[0])
    if held != value:
        return [
            f"store {name}: coordinate {coord!r} holds {held!r} and the store's "
            f"level {level} is {value!r}. The store and its place in the tree "
            f"disagree."
        ]
    return []


def _axis(ds, name, axis, declared) -> list[str]:
    """Why axis ``axis`` does not hold ``declared`` alone, or nothing."""
    if axis not in ds.coords:
        return [
            f"store {name} has no coordinate {axis!r}, which data.axis_values "
            f"says holds {declared!r} (coordinates: {sorted(ds.coords)})."
        ]
    values = np.atleast_1d(ds[axis].values)
    if values.size != 1:
        return [
            f"store {name}: axis {axis!r} holds {values.size} values, "
            f"{_shown(values)}, and data.axis_values says it holds one, "
            f"{declared!r}."
        ]
    held = _as_text(values[0])
    if held != str(declared):
        return [
            f"store {name}: axis {axis!r} holds {held!r} and data.axis_values "
            f"says it holds {str(declared)!r}."
        ]
    return []


@dataclass(frozen=True)
class GroupRead:
    """What a task reads of one store for several leaves. ``positions``
    holds each leaf's index along each dimension it selects.
    ``squeezed`` are the dimensions of one value a leaf takes at their
    one position, the axes that are dimensions and those that hold the
    store's own level, and ``dropped`` the coordinates a leaf leaves
    out."""

    path: str
    name: str
    value_col: str
    subtract_col: Optional[str]
    other_variables: tuple[str, ...]
    region_dim: str
    region_col: str
    positions: tuple[tuple[tuple[str, int], ...], ...]
    squeezed: tuple[str, ...]
    dropped: tuple[str, ...]
    outside: tuple[str, ...]
    add_col: Optional[str] = None


def read_group(read: GroupRead) -> dict:
    """The selection of every variable a leaf reads over all the leaves of
    ``read``, read once, as xarray DataArrays held in memory. A
    selection reads every value along each selected dimension that one
    of the leaves takes, so it can hold cells no leaf takes."""
    index: dict[str, list[int]] = {}
    for leaf in read.positions:
        for dim, i in leaf:
            index.setdefault(dim, []).append(i)
    index = {dim: sorted(set(found)) for dim, found in index.items()}
    names = [
        read.value_col,
        *read.other_variables,
        *([read.add_col] if read.add_col else []),
        *([read.subtract_col] if read.subtract_col else []),
    ]
    ds = open_store(Path(read.path), read.outside)
    with ds:
        return {
            "index": index,
            "blocks": {name: ds[name].isel(index).load() for name in names},
        }


def leaf_frames(
    read: GroupRead, group: dict, leaf: int
) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Leaf ``leaf`` of a group read by `read_group`, as the frame a
    NetCDF leaf of its selection gives, and the frame of the subtracted
    variable under the value's name, or None without one. The added
    variable is in the value by then, cell for cell, and a cell either
    of the two has no value in has none. The selected coordinates are
    left out, as data.level_coords leaves them out of a NetCDF leaf."""
    xr = _import_xarray()
    at = {dim: group["index"][dim].index(i) for dim, i in read.positions[leaf]}

    def part(name):
        array = group["blocks"][name].isel(at, drop=True)
        squeezed = [d for d in read.squeezed if d in array.dims]
        if squeezed:
            array = array.isel({d: 0 for d in squeezed}, drop=True)
        return array.drop_vars([c for c in read.dropped if c in array.coords])

    variables = [read.value_col, *read.other_variables]
    parts = {name: part(name) for name in variables}
    if read.add_col is not None:
        parts[read.value_col] = parts[read.value_col] + part(read.add_col)
    frame = _leaf_frame(
        xr.Dataset(parts),
        variables,
        read.region_dim,
        read.region_col,
    )
    if read.subtract_col is None:
        return frame, None
    other = _leaf_frame(
        xr.Dataset({read.value_col: part(read.subtract_col)}),
        [read.value_col],
        read.region_dim,
        read.region_col,
    )
    return frame, other
