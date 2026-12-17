"""What a manifest says of the machine and the geometry libraries.

A segment's area is GEOS's intersection measured by PROJ's geodesic,
and the files are read through GDAL, which pyogrio and rasterio each
bring their own copy of. Two machines have given two areas for one
segment, so a manifest names what it was made with.
"""

from __future__ import annotations

import json
import platform

import pyproj
import pytest
import shapely

from cil_regionalization import manifest
from cil_regionalization.manifest import MACHINE_FIELDS, collect_environment


def test_it_names_the_machine_and_each_library_as_the_library_names_itself():
    import pyogrio
    import rasterio

    assert collect_environment() == {
        "machine": platform.machine(),
        "system": platform.system(),
        "release": platform.release(),
        "cpu": manifest._cpu_model(),
        "geos": shapely.geos_version_string,
        "proj": pyproj.proj_version_str,
        "gdal": {
            "pyogrio": pyogrio.__gdal_version_string__,
            "rasterio": rasterio.__gdal_version__,
        },
    }
    json.dumps(collect_environment())


def test_no_value_is_empty():
    found = collect_environment()
    flat = {**found, **found["gdal"]}
    del flat["gdal"]
    assert all(isinstance(v, str) and v for v in flat.values()), flat


def test_a_reader_that_is_not_installed_is_said_to_be_unavailable():
    assert manifest._gdal_of("cilreg_no_such_reader", "__gdal_version__") == (
        "unavailable"
    )


def test_the_processor_is_read_from_the_systems_own_table(tmp_path, monkeypatch):
    table = tmp_path / "cpuinfo"
    table.write_text(
        "processor\t: 0\nvendor_id\t: GenuineIntel\n"
        "model name\t: Intel(R) Xeon(R) Gold 6248R CPU @ 3.00GHz\n"
        "processor\t: 1\nmodel name\t: Intel(R) Xeon(R) Gold 6248R CPU @ 3.00GHz\n"
    )
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    assert manifest._cpu_model(table) == "Intel(R) Xeon(R) Gold 6248R CPU @ 3.00GHz"


@pytest.mark.parametrize("text", [None, "", "processor\t: 0\nmodel name\t:\n"])
def test_a_processor_the_system_does_not_name_is_unavailable(
    tmp_path, monkeypatch, text
):
    table = tmp_path / "cpuinfo"
    if text is not None:
        table.write_text(text)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    assert manifest._cpu_model(table) == "unavailable"


def test_it_is_a_machine_field():
    """So a comparison across machines shows both sides' and leaves it
    out of the verdict, and one on a single machine compares it."""
    assert "environment" in MACHINE_FIELDS
    here = {"environment": collect_environment(), "rows": 1}
    there = {"environment": {**collect_environment(), "geos": "another"}, "rows": 1}
    assert not manifest.compare_manifests(here, there).equal
    across = manifest.compare_manifests(here, there, across_machines=True)
    assert across.equal
    assert [path for path, _, _ in across.machine] == ["environment"]
