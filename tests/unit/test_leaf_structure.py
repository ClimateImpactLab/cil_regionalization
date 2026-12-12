"""`netcdf_io.leaf_structure` hashes what decides the rows a reduce keeps
of a leaf: its regions, its other axes and its years inside the spans,
and nothing of a year outside them."""

from __future__ import annotations

from pathlib import Path

import pytest

xr = pytest.importorskip("xarray")

from cil_regionalization.netcdf_io import leaf_structure  # noqa: E402

SPANS = [(2050, 2051)]


def _file(path: Path, *, years, regions=("u1", "u2"), labels=None) -> Path:
    values = [[float(i + j) for j in range(len(years))] for i in range(len(regions))]
    ds = xr.Dataset(
        {"value": (["region", "year"], values)},
        coords={"region": list(regions), "year": list(years)},
    )
    if labels is not None:
        ds["names"] = (["region"], list(labels))
    ds.to_netcdf(path)
    return path


def _key(path: Path, labels=None) -> str:
    return leaf_structure([path], time_dim="year", spans=SPANS, region_labels=labels)


def test_a_year_outside_the_spans_does_not_enter_it(tmp_path):
    """As 2100 does not, held by one climate model and not another."""
    a = _file(tmp_path / "a.nc4", years=[2050, 2051, 2100])
    b = _file(tmp_path / "b.nc4", years=[2050, 2051])
    assert _key(a) == _key(b)


def test_a_year_inside_a_span_enters_it(tmp_path):
    a = _file(tmp_path / "a.nc4", years=[2050, 2051])
    b = _file(tmp_path / "b.nc4", years=[2050])
    assert _key(a) != _key(b)


def test_the_regions_enter_it(tmp_path):
    a = _file(tmp_path / "a.nc4", years=[2050, 2051])
    b = _file(tmp_path / "b.nc4", years=[2050, 2051], regions=("u1", "u3"))
    assert _key(a) != _key(b)


def test_the_region_labels_enter_it(tmp_path):
    a = _file(tmp_path / "a.nc4", years=[2050, 2051], labels=["x", "y"])
    b = _file(tmp_path / "b.nc4", years=[2050, 2051], labels=["x", "z"])
    assert _key(a, "names") != _key(b, "names")
    assert _key(a) == _key(b)
