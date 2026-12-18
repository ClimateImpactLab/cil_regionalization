"""A run over a weights table whose targets hold some source units in
part, as a layer whose coastline lies inside the source's does. The
table records those units by the share of their own area the targets
hold, and a pipeline config declares how many it accepts and how small
a share under ``[weights.partial_coverage]``.

The table of these tests has two units. The targets hold u1 whole and a
third of u2."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from cil_regionalization.backends.local import LocalBackend
from cil_regionalization.config import Config
from cil_regionalization.io import write_result
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from cil_regionalization.regions import RegionSet
from cil_regionalization.weights import from_config_list
from tests.conftest import needs

from .test_zarr_stores import SOURCE_VERSION, _dataset, _leaf_frames, _raw
from .zarr_stores import write_store

pytestmark = needs("xarray", "zarr")


def _table(tmp_path: Path, u2, u1=box(1, 1, 2, 2)) -> Path:
    """A per_source table from u1 and u2 to two targets that reach from
    0 to 8 east."""
    targets = gpd.GeoDataFrame(
        {"target_id": ["T1", "T2"], "geometry": [box(0, 0, 4, 4), box(4, 0, 8, 4)]},
        crs="EPSG:4326",
    )
    units = gpd.GeoDataFrame(
        {"unit_id": ["u1", "u2"], "geometry": [u1, u2]},
        crs="EPSG:4326",
    )
    tmp_path.mkdir(parents=True, exist_ok=True)
    tp, sp = tmp_path / "targets.parquet", tmp_path / "units.parquet"
    targets.to_parquet(tp)
    units.to_parquet(sp)
    out = tmp_path / "weights_out"
    cfg = Config.model_validate(
        {
            "project": {"name": "partly_covered"},
            "regions": {
                "path": str(tp),
                "id_fields": ["target_id"],
                "version": "targets-v1",
                "on_invalid_geometry": "repair",
            },
            "source": {
                "path": str(sp),
                "id_fields": ["unit_id"],
                "version": SOURCE_VERSION,
                "on_invalid_geometry": "repair",
            },
            "weights": [{"name": "area"}],
            "backend": {"kind": "local", "coverage": "exact_fraction"},
            "output": {"dir": str(out)},
            "normalization": "per_source",
        }
    )
    result = LocalBackend().compute(
        RegionSet.from_config(cfg.regions), None, from_config_list(cfg.weights), cfg
    )
    write_result(result, str(out), "parquet")
    return out


@pytest.fixture
def partly(tmp_path: Path) -> Path:
    """u2 reaches from 7 to 10 east, so the targets hold a third of it."""
    return _table(tmp_path / "partly", box(7, 1, 10, 2))


@pytest.fixture
def whole(tmp_path: Path) -> Path:
    """u2 is the part of it the targets hold, and nothing else."""
    return _table(tmp_path / "whole", box(7, 1, 8, 2))


def _recorded(table: Path) -> dict:
    return json.loads((table / "weights.manifest.json").read_text())[
        "partial_coverage"
    ]


def _run(table: Path, tmp_path: Path, name: str, accepted=None, **kwargs):
    root = tmp_path / "stores"
    if not root.exists():
        write_store(root / "damages_batch0.zarr", _dataset(0))
    raw = _raw(table, root, tmp_path / name)
    if accepted is not None:
        raw["weights"]["partial_coverage"] = accepted
    return run_pipeline(MonteCarloPipelineConfig.model_validate(raw), **kwargs)


def test_the_table_records_one_unit_by_its_area(partly, whole):
    """What the declaration is made against: the share is of the unit's
    own area, and u2 has a third of its own in the targets."""
    record = _recorded(partly)
    assert record["count"] == 1 and record["threshold"] == 0.999
    (unit,) = record["units"]
    assert unit["unit_id"] == "u2"
    assert unit["coverage_ratio"] == pytest.approx(1 / 3, abs=1e-3)
    assert _recorded(whole)["count"] == 0


def _refused(table: Path, tmp_path: Path, accepted=None) -> str:
    """Why the plan refuses the run, which a dry run says and does not
    raise."""
    plan = _run(table, tmp_path, "out", accepted, dry_run=True)
    assert len(plan.refusals) == 1, plan.summary()
    return plan.refusals[0]


def test_a_run_is_refused_before_any_leaf_without_the_declaration(partly, tmp_path):
    """The refusal names the count, the smallest share and its unit, and
    a declaration that the run then takes."""
    said = _refused(partly, tmp_path)
    assert (
        "the weights table records 1 source units that its targets hold in part, "
        "below 0.999 of their own area, the smallest 0.333" in said
    )
    assert '{"unit_id": "u2"}' in said
    assert (
        "declare what the run accepts under [weights.partial_coverage], as "
        "count = 1 and smallest = 0.333." in said
    )
    with pytest.raises(ValueError) as error:
        _run(partly, tmp_path, "out")
    assert "the run is refused before any leaf is read" in str(error.value)
    assert said in str(error.value)
    assert not (tmp_path / "out").exists()
    # the declaration the refusal names is one the run takes
    plan = _run(
        partly, tmp_path, "out", {"count": 1, "smallest": 0.333}, dry_run=True
    )
    assert plan.refusals == ()


@pytest.mark.parametrize("smallest", [0.5, 0.334])
def test_a_smaller_share_than_declared_is_refused(partly, tmp_path, smallest):
    said = _refused(partly, tmp_path, {"count": 1, "smallest": smallest})
    assert f"weights.partial_coverage.smallest accepts {smallest:g}." in said
    assert "The table is not the one the declaration was made for." in said


def test_more_units_than_declared_are_refused(tmp_path):
    """Two units in part, and a declaration made for one."""
    table = _table(tmp_path / "two", box(7, 1, 10, 2), u1=box(-1, 1, 2, 2))
    assert _recorded(table)["count"] == 2
    said = _refused(table, tmp_path, {"count": 1, "smallest": 0.1})
    assert (
        "the weights table records 2 source units that its targets hold in part"
        in said
    )
    assert "weights.partial_coverage.count accepts 1." in said


def test_a_declared_table_gives_the_leaves_of_the_part_it_holds(
    partly, whole, tmp_path
):
    """With the declaration the run takes the table, and a unit's whole
    value goes to the targets that hold part of it: the leaves and the
    statistics are those of the table whose u2 is that part alone. The
    manifests say what was accepted, and a run that declares nothing
    says nothing."""
    accepted = {"count": 1, "smallest": 0.3}
    got = _run(partly, tmp_path, "out_partly", accepted)
    want = _run(whole, tmp_path, "out_whole")
    pd.testing.assert_frame_equal(got.stats, want.stats, check_exact=True)
    by_partly = _leaf_frames(tmp_path / "out_partly", "deaths")
    by_whole = _leaf_frames(tmp_path / "out_whole", "deaths")
    assert list(by_partly) == list(by_whole) and len(by_whole) == 12
    for leaf, frame in by_whole.items():
        pd.testing.assert_frame_equal(by_partly[leaf], frame, check_exact=True)
    for name in ("statistics.manifest.json", "leaves/statistics.leaves.manifest.json"):
        said = json.loads((tmp_path / "out_partly" / name).read_text())
        assert said["partial_coverage_accepted"] == accepted
        plain = json.loads((tmp_path / "out_whole" / name).read_text())
        assert "partial_coverage_accepted" not in plain


def test_a_declaration_for_a_table_that_records_none_changes_nothing(whole, tmp_path):
    plan = _run(whole, tmp_path, "out", {"count": 3, "smallest": 0.2}, dry_run=True)
    assert plan.refusals == ()
