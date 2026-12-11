"""Reads NetCDF files into the long frames and cell tables that
`apply_weights` takes.

Importing this module is always safe. A reader raises with a message
naming ``cil_regionalization[netcdf]`` when xarray is absent.

`read_netcdf_leaf` selects the requested variables, flattens every
combination of dimensions to one row, and renames the declared region
dimension to the caller's region column. It does not sort, reindex,
fill or drop, so values come out as stored, NaN included, in the file's
own coordinate order. A region the weights artifact does not know is
reported by the coverage check in `apply_weights`. Non-dimension
coordinates on the selected variables, such as a scalar scenario label,
come along as columns and pass through like any other dimension.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from cil_regionalization.grid import GridSpec


def _import_xarray():
    try:
        import xarray
    except ImportError as e:
        raise ImportError(
            "reading NetCDF leaves requires the [netcdf] extra; "
            "pip install 'cil_regionalization[netcdf]'"
        ) from e
    return xarray


def leaf_structure(
    paths: Sequence[str | Path],
    *,
    time_dim: str,
    spans: Sequence[tuple[float, float]],
    region_labels: str | None = None,
) -> str:
    """A sha256 of what decides the rows a reduce keeps of a leaf read
    from ``paths``: each file's dimensions other than ``time_dim`` with
    their sizes, the values of their index coordinates, the values of
    ``time_dim`` inside ``spans``, and the region labels. Years outside
    every span do not enter it, since a reduce keeps no row of them. No
    value of a data variable is read but the labels."""
    xr = _import_xarray()
    digest = hashlib.sha256()
    for path in paths:
        with xr.open_dataset(path) as ds:
            sizes = sorted(
                (str(k), int(v)) for k, v in ds.sizes.items() if k != time_dim
            )
            digest.update(json.dumps(sizes).encode())
            for name in sorted(map(str, ds.indexes)):
                values = ds.indexes[name]
                if name == time_dim:
                    values = [
                        v for v in values if any(lo <= v <= hi for lo, hi in spans)
                    ]
                digest.update(json.dumps([name, [str(v) for v in values]]).encode())
            if region_labels is not None and region_labels in ds.variables:
                labels = [str(v) for v in ds[region_labels].values.tolist()]
                digest.update(json.dumps(labels).encode())
    return digest.hexdigest()


def read_netcdf_leaf(
    path: str | Path,
    *,
    variables: Sequence[str],
    region_dim: str,
    region_col: str,
    region_labels: str | None = None,
    kind: str | None = None,
    level_coords: dict[str, tuple[str, str | None]] | None = None,
    axis_values: dict[str, str] | None = None,
    time_dim: str | None = None,
    dropped_labels: Sequence[str] | None = None,
) -> pd.DataFrame:
    """One NetCDF leaf as a long frame, one row per combination of the
    dimensions of ``variables``.

    ``variables`` are the data variables to carry, one for extensive or
    intensive application and the numerator and denominator for ratio.
    ``region_dim`` is the file's name for the region dimension, and it
    is renamed to ``region_col``, the weights artifact's source key
    column. Some trees have no coordinate on the region dimension and
    keep the region ids in a separate variable, as the mortality trees
    do in ``regions``. ``region_labels`` names that variable, and its
    values become the region coordinate. Without it such a region
    column comes out as positional integers.

    With ``kind="extensive"`` the read raises if a variable's ``units``
    attribute contains a percent sign, since that variable is a ratio. A
    ratio whose units have no percent sign, or that has no units, is not
    caught. Also raises if a variable is missing, if ``region_dim`` is
    not one of their dimensions, if ``region_labels`` is missing or not
    on ``region_dim`` alone, or if ``region_col`` is already a column.

    ``level_coords`` maps a coordinate to the tree level it holds and
    the leaf's value of that level. Each has to be there, hold one
    value and equal that value as text, and is left out of the frame.
    Raises naming the file and both values where one differs.

    ``axis_values`` names every other axis of ``variables``, each
    dimension and coordinate besides ``region_dim``, ``time_dim`` and
    those of ``level_coords``, with the one value it holds. Each has to
    hold that value as text and is left out of the frame. An axis it
    does not name is refused, since it would be a column. Left unset,
    every such axis is a column.

    ``dropped_labels`` names coordinates that lie along ``region_dim``
    or ``time_dim``, one label a region or a year, and each is left out
    of the frame. Such a label holds no one value, so ``axis_values``
    cannot name it, and with ``axis_values`` a label left undeclared is
    refused with every undeclared label named. Left unset, a label is a
    column, and a target whose regions hold two labels splits on it.

    In the mortality and labor Monte Carlo trees the effect of climate
    change is ``rebased`` from a ``...-combined.nc4`` file minus
    ``rebased`` from its ``-histclim`` sibling, and the value of one
    file alone is not it. No adaptation is the exception and stands
    alone. The Climate Impact Lab memo "The art of rebasing and
    histclim" gives the reasoning, and the Mexico example in
    examples/rates shows the subtraction.
    """
    return _read_netcdf_leaf(
        path,
        variables=variables,
        region_dim=region_dim,
        region_col=region_col,
        region_labels=region_labels,
        kind=kind,
        level_coords=level_coords,
        axis_values=axis_values,
        time_dim=time_dim,
        dropped_labels=dropped_labels,
    )[0]


def _read_netcdf_leaf(
    path: str | Path,
    *,
    variables: Sequence[str],
    region_dim: str,
    region_col: str,
    region_labels: str | None = None,
    kind: str | None = None,
    level_coords: dict[str, tuple[str, str | None]] | None = None,
    axis_values: dict[str, str] | None = None,
    time_dim: str | None = None,
    dropped_labels: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, str | None]]:
    """`read_netcdf_leaf`'s frame, and the units attribute each of
    ``variables`` states, as text, or None where it states none."""
    xr = _import_xarray()
    variables = list(variables)
    with xr.open_dataset(path) as ds:
        missing = [v for v in variables if v not in ds.data_vars]
        if missing:
            raise ValueError(
                f"NetCDF leaf {path} has no variables {missing} "
                f"(available: {sorted(ds.data_vars)})"
            )
        if kind == "extensive":
            for v in variables:
                units = str(ds[v].attrs.get("units", ""))
                if "%" in units:
                    raise ValueError(
                        f"NetCDF leaf {path}: variable {v!r} has units "
                        f"{units!r}, a ratio; summing it across regions "
                        f"under kind='extensive' would be meaningless. "
                        f"Aggregate ratios as 'intensive' with appropriate "
                        f"weights, or as 'ratio' from their numerator and "
                        f"denominator."
                    )
        dims = set()
        for v in variables:
            dims.update(ds[v].dims)
        if region_dim not in dims:
            raise ValueError(
                f"NetCDF leaf {path}: region_dim {region_dim!r} is not a "
                f"dimension of {variables} (dimensions: {sorted(dims)})"
            )
        if region_labels is not None:
            if region_labels not in ds.variables:
                raise ValueError(
                    f"NetCDF leaf {path} has no variable {region_labels!r} "
                    f"to take region ids from (available: "
                    f"{sorted(ds.variables)})"
                )
            labels = ds[region_labels]
            if labels.dims != (region_dim,):
                raise ValueError(
                    f"NetCDF leaf {path}: region_labels {region_labels!r} "
                    f"has dimensions {labels.dims}; expected exactly "
                    f"({region_dim!r},)"
                )
            ds = ds.assign_coords({region_dim: labels.values.astype(str)})
        ds = _checked_levels(ds, path, level_coords or {})
        if dropped_labels is not None:
            ds = _dropped_labels(ds, path, dropped_labels, region_dim, time_dim)
        if axis_values is not None:
            ds = _checked_axes(ds, path, axis_values, variables, region_dim, time_dim)
        units = {v: ds[v].attrs.get("units") for v in variables}
        return _leaf_frame(ds, variables, region_dim, region_col), {
            v: None if u is None else str(u) for v, u in units.items()
        }


def _leaf_frame(ds, variables: list[str], region_dim: str, region_col: str):
    """The long frame of ``variables`` in ``ds``, one row per combination
    of their dimensions, with ``region_dim`` renamed to ``region_col``.
    Raises if the leaf already has a column named ``region_col``."""
    frame = ds[variables].to_dataframe().reset_index()
    if region_dim != region_col:
        if region_col in frame.columns:
            raise ValueError(
                f"cannot rename region_dim {region_dim!r} to {region_col!r}: "
                f"the leaf already has a column named {region_col!r}"
            )
        frame = frame.rename(columns={region_dim: region_col})
    return frame


def _checked_levels(ds, path, level_coords: dict):
    """``ds`` without the coordinates of ``level_coords``, each checked
    against its leaf's level value as text."""
    for coord, (level, expected) in level_coords.items():
        if coord not in ds.coords:
            raise ValueError(
                f"NetCDF leaf {path} has no coordinate {coord!r}, which "
                f"data.level_coords says holds level {level!r} (coordinates: "
                f"{sorted(ds.coords)})"
            )
        values = np.atleast_1d(ds[coord].values)
        if values.size != 1:
            raise ValueError(
                f"NetCDF leaf {path}: coordinate {coord!r}, which "
                f"data.level_coords says holds level {level!r}, holds "
                f"{values.size} values, and a level holds one in a leaf"
            )
        value = values[0]
        held = value.decode() if isinstance(value, bytes) else str(value)
        if held != str(expected):
            raise ValueError(
                f"NetCDF leaf {path}: coordinate {coord!r} holds {held!r} and "
                f"the leaf's level {level!r} is {str(expected)!r}. The file and "
                f"its place in the tree disagree."
            )
        if coord in ds.dims:
            ds = ds.squeeze(coord, drop=True)
        else:
            ds = ds.drop_vars(coord)
    return ds


def _as_text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _shown(values) -> str:
    """Up to three of ``values`` as text, and how many more there are."""
    shown = ", ".join(repr(_as_text(v)) for v in values[:3])
    return shown + (f" and {len(values) - 3} more" if len(values) > 3 else "")


def _is_label(ds, name: str, region_dim, time_dim) -> bool:
    """Whether coordinate ``name`` is a label, one that is not a dimension
    and lies along ``region_dim`` or ``time_dim`` and nothing else."""
    dims = ds[name].dims
    return (
        name not in ds.dims
        and bool(dims)
        and set(dims) <= {region_dim, time_dim} - {None}
    )


def _dropped_labels(ds, path, names, region_dim, time_dim):
    """``ds`` without the coordinates ``names``, each checked to be a
    label along ``region_dim`` or ``time_dim``."""
    for name in names:
        if name not in ds.coords:
            raise ValueError(
                f"NetCDF leaf {path} has no coordinate {name!r}, which "
                f"data.dropped_labels names (coordinates: {sorted(ds.coords)})"
            )
        if not _is_label(ds, name, region_dim, time_dim):
            raise ValueError(
                f"NetCDF leaf {path}: coordinate {name!r} lies along "
                f"{ds[name].dims}, and data.dropped_labels names labels, "
                f"coordinates along the region or the time. One that holds "
                f"one value is an axis, declared in data.axis_values."
            )
        ds = ds.drop_vars(name)
    return ds


def _checked_axes(ds, path, axis_values: dict, variables, region_dim, time_dim):
    """``ds`` without the axes of ``axis_values``, each checked against
    its declared value as text. Raises for any other axis of
    ``variables`` but ``region_dim`` and ``time_dim``, since the frame
    would have it as a column."""
    for axis, declared in axis_values.items():
        if axis not in ds.coords:
            raise ValueError(
                f"NetCDF leaf {path} has no coordinate {axis!r}, which "
                f"data.axis_values says holds {declared!r} (coordinates: "
                f"{sorted(ds.coords)})"
            )
        values = np.atleast_1d(ds[axis].values)
        if values.size != 1:
            raise ValueError(
                f"NetCDF leaf {path}: axis {axis!r} holds {values.size} values, "
                f"{_shown(values)}, and data.axis_values says it holds one, "
                f"{declared!r}"
            )
        held = _as_text(values[0])
        if held != str(declared):
            raise ValueError(
                f"NetCDF leaf {path}: axis {axis!r} holds {held!r} and "
                f"data.axis_values says it holds {str(declared)!r}"
            )
        if axis in ds.dims:
            ds = ds.squeeze(axis, drop=True)
        else:
            ds = ds.drop_vars(axis)
    selected = ds[list(variables)]
    others = [
        axis
        for axis in dict.fromkeys([*selected.sizes, *selected.coords])
        if axis not in (region_dim, time_dim)
    ]
    labels = [a for a in others if _is_label(selected, a, region_dim, time_dim)]
    axes = [a for a in others if a not in labels]
    if axes:
        axis = axes[0]
        held = (
            _shown(np.atleast_1d(selected[axis].values))
            if axis in selected.coords
            else f"{selected.sizes[axis]} positions and no coordinate"
        )
        raise ValueError(
            f"NetCDF leaf {path} has axis {axis!r}, holding {held}, which "
            f"data.axis_values does not name. With data.axis_values every "
            f"axis besides the region and the time is named with the value "
            f"it holds, a coordinate that holds a tree level goes in "
            f"data.level_coords, and a label along the region or the time "
            f"in data.dropped_labels."
        )
    if labels:
        shown = ", ".join(
            f"{label!r} along {selected[label].dims}, holding "
            f"{_shown(np.atleast_1d(selected[label].values))}"
            for label in labels
        )
        raise ValueError(
            f"NetCDF leaf {path} has labels {shown}, which data.dropped_labels "
            f"does not name. A label holds one value a region or a year, so "
            f"data.axis_values cannot declare it, and data.dropped_labels "
            f"names each one the run leaves out."
        )
    return ds


def read_netcdf_grid(
    path: str | Path,
    variables: Sequence[str],
    *,
    lat: str = "lat",
    lon: str = "lon",
    grid: "str | GridSpec | None" = None,
) -> tuple[pd.DataFrame, str]:
    """``(cells, grid)`` from a NetCDF on a regular lat-lon grid.

    ``cells`` has one row per cell and slice, with ``cell_ix`` and
    ``cell_iy`` on the grid, one column per variable, and any other
    dimension, such as time, as a column. ``grid`` is the identity
    string, for example ``grid-0.25deg-center-[-180,180)``, to pass to
    `apply_weights` as ``data_version``. ``lat`` and ``lon`` name the
    file's 1-D coordinate variables, each the coordinate of a dimension
    of the same name, and every variable must have both.

    The grid is ``grid`` if given, as the identity string or a generated
    `GridSpec`, and otherwise `infer_grid_version` derives it from the
    coordinates. With ``grid``, longitudes are wrapped into its
    convention, so a [0,360) file can be put on a [-180,180) grid. The
    indices come from each row's own coordinates, so the order of the
    axes does not matter, and nothing is regridded or snapped.

    A file whose longitudes all lie in [0,180], such as a cut of Europe,
    Asia or Africa, fits both longitude conventions and needs ``grid``.
    Without it the error prints the two calls that would work. Without
    ``grid``, a file whose latitude and longitude steps differ also
    raises, since a grid identity holds one resolution.

    Cells masked (NaN) in every slice are left out, as in
    `DailyGrid.to_cells`, and `apply_weights` reports a weighted cell
    that has no data. Raises if a variable or coordinate is missing, if
    any coordinate is not a cell centre on the grid, if two coordinates
    land on one cell, such as longitudes of both -180 and 180, or if a
    cell is masked in some slices and not others.
    """
    # The identity's spelling is fixed by the weight files already on
    # Zenodo. Allowing two steps would change GridSpec, GridConfig, the
    # manifest, validate and the BigQuery backend, and would still not
    # read Gaussian grids or grids with latitude points on the poles,
    # whose latitude step does not divide 180 degrees.
    xr = _import_xarray()
    from cil_regionalization.grid import (
        AmbiguousLongitudeConvention,
        GridSpec,
        cell_indices,
        coordinate_tolerance,
        infer_grid_version,
    )

    variables = list(variables)
    with xr.open_dataset(path) as ds:
        missing = [v for v in variables if v not in ds.data_vars]
        if missing:
            raise ValueError(
                f"NetCDF {path} has no variables {missing} "
                f"(available: {sorted(ds.data_vars)})"
            )
        for name in (lat, lon):
            if name not in ds.variables or ds[name].dims != (name,):
                raise ValueError(
                    f"NetCDF {path}: {name!r} must be a 1-D coordinate of the "
                    f"dimension {name!r}; the file has dimensions "
                    f"{sorted(ds.dims)} and variables {sorted(ds.variables)}"
                )
        for v in variables:
            if not {lat, lon} <= set(ds[v].dims):
                raise ValueError(
                    f"NetCDF {path}: variable {v!r} has dimensions "
                    f"{ds[v].dims}; it needs both {lat!r} and {lon!r}"
                )
        lat_vals = ds[lat].values
        lon_vals = ds[lon].values
        if isinstance(grid, GridSpec):
            if grid.mode != "generate":
                raise ValueError(
                    f"grid must be a generated grid; got mode {grid.mode!r}"
                )
            grid = grid.source_version
        if grid is None:
            try:
                grid = infer_grid_version(lat_vals, lon_vals)
            except AmbiguousLongitudeConvention as e:
                extra = "".join(
                    f", {k}={v!r}" for k, v in (("lat", lat), ("lon", lon)) if v != k
                )
                calls = "\n".join(
                    f"    read_netcdf_grid({str(path)!r}, {variables!r}{extra}, "
                    f"grid={c!r})"
                    for c in e.candidates
                )
                raise ValueError(
                    f"NetCDF {path}: longitudes run from {e.lo} to {e.hi}, "
                    f"which fits both conventions, and the file does not say "
                    f"which. Pass one of:\n{calls}\n"
                    f"Take the one your weights were built on: apply_weights "
                    f"compares it with the weights' source_version."
                ) from None
        spec = GridSpec.from_source_version(grid)
        tol = max(
            coordinate_tolerance(lat_vals, spec.resolution),
            coordinate_tolerance(lon_vals, spec.resolution),
        )
        iy = cell_indices(spec, lat_vals, "lat", tol=tol)
        ix = cell_indices(spec, lon_vals, "lon", tol=tol)
        for axis, idx, vals in (("lat", iy, lat_vals), ("lon", ix, lon_vals)):
            if len(np.unique(idx)) != len(idx):
                raise ValueError(
                    f"NetCDF {path}: several {axis} values fall in one cell of "
                    f"{grid}; for example {vals[:3].tolist()} .. "
                    f"{vals[-3:].tolist()}"
                )

        sub = ds[variables]
        masked = sub.to_array("_variable").isnull().any("_variable")
        slices = [d for d in masked.dims if d not in (lat, lon)]
        if slices:
            ragged = masked.any(slices) & ~masked.all(slices)
            if bool(ragged.any()):
                where = ragged.stack(c=(lat, lon)).to_series()
                first = where[where].index[:3].tolist()
                raise ValueError(
                    f"NetCDF {path}: {int(ragged.sum())} cells are masked in "
                    f"some slices and not others; first (lat, lon): {first}"
                )
        cells = (
            sub.assign_coords(cell_ix=(lon, ix), cell_iy=(lat, iy))
            .to_dataframe()
            .reset_index()
            .drop(columns=[lat, lon])
        )
    cells = cells[~cells[variables].isna().any(axis=1)]
    front = ["cell_ix", "cell_iy"]
    cells = cells[front + [c for c in cells.columns if c not in front]]
    return cells.reset_index(drop=True), grid
