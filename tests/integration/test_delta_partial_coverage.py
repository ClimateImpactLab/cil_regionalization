"""A delta run over a weights table whose targets hold some source units
in part, as a layer whose coastline lies inside the source's does. The
config declares what it accepts under ``[weights.partial_coverage]``,
and the plan judges the table by the Monte Carlo code before any leaf
is read.

The trees are the plan's tests', over u1 and u2. The targets of the
tables here hold u1 whole, and u2 whole or a third of it."""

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
from cil_regionalization.pipelines import delta
from cil_regionalization.regions import RegionSet
from cil_regionalization.weights import from_config_list
from tests.integration import test_montecarlo_pipeline as pipeline_tests
from tests.integration.test_delta_plan import build, planned

netCDF4 = pytest.importorskip("netCDF4")

ACCEPTED = {"count": 1, "smallest": 0.3}


def table(folder: Path, u2, u1=box(1, 1, 2, 2)) -> Path:
    """A per_source table from u1 and u2 to two targets that reach from
    0 to 8 east, as a weights run writes it."""
    targets = gpd.GeoDataFrame(
        {"target_id": ["T1", "T2"], "geometry": [box(0, 0, 4, 4), box(4, 0, 8, 4)]},
        crs="EPSG:4326",
    )
    units = gpd.GeoDataFrame(
        {"unit_id": ["u1", "u2"], "geometry": [u1, u2]}, crs="EPSG:4326"
    )
    folder.mkdir(parents=True, exist_ok=True)
    tp, sp = folder / "targets.parquet", folder / "units.parquet"
    targets.to_parquet(tp)
    units.to_parquet(sp)
    out = folder / "weights_out"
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
                "version": pipeline_tests.SOURCE_VERSION,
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
    return table(tmp_path / "partly", box(7, 1, 10, 2))


@pytest.fixture
def whole(tmp_path: Path) -> Path:
    """u2 is the part of it the targets hold, and nothing else."""
    return table(tmp_path / "whole", box(7, 1, 8, 2))


def raw_over(root: Path, weights: Path, accepted=None) -> dict:
    """The plan's tests' config under ``root``, over the table at
    ``weights``, with ``accepted`` declared where it is given."""
    root.mkdir(parents=True, exist_ok=True)
    raw = build(root)
    raw["weights"] = {"dir": str(weights), "weight": "area"}
    if accepted is not None:
        raw["weights"]["partial_coverage"] = accepted
    return raw


def refused(root: Path, weights: Path, accepted=None) -> str:
    """Why the plan refuses the run, which it says and does not raise."""
    plan = planned(raw_over(root, weights, accepted))
    assert len(plan.refusals) == 1, plan.summary()
    return plan.refusals[0]


def test_the_tables_record_what_the_declaration_is_made_against(partly, whole):
    record = json.loads((partly / "weights.manifest.json").read_text())
    (unit,) = record["partial_coverage"]["units"]
    assert unit["unit_id"] == "u2"
    assert unit["coverage_ratio"] == pytest.approx(1 / 3, abs=1e-3)
    record = json.loads((whole / "weights.manifest.json").read_text())
    assert record["partial_coverage"]["count"] == 0
    # the two give each unit the same weights, so the run over each is one
    weights = [
        pd.read_parquet(folder / "weights.parquet")
        .sort_values(["target_id", "unit_id"])[["target_id", "unit_id", "areawt"]]
        .reset_index(drop=True)
        for folder in (partly, whole)
    ]
    pd.testing.assert_frame_equal(*weights, check_exact=True)


def test_a_run_is_refused_in_its_plan_without_the_declaration(partly, tmp_path):
    """The refusal is the Monte Carlo plan's, with the count, the smallest
    share and its unit, and the declaration the run then takes. Before,
    the run was refused at its first leaf, by apply_weights."""
    raw = raw_over(tmp_path / "run", partly)
    (said,) = planned(raw).refusals
    assert said.startswith(f"the weights at {partly}: ")
    assert (
        "the weights table records 1 source units that its targets hold in part, "
        "below 0.999 of their own area, the smallest 0.333" in said
    )
    assert '{"unit_id": "u2"}' in said
    assert (
        "declare what the run accepts under [weights.partial_coverage], as "
        "count = 1 and smallest = 0.333." in said
    )
    with pytest.raises(delta.DeltaRefused) as error:
        delta.run_delta(delta.DeltaPipelineConfig.model_validate(raw), stage="all")
    assert str(error.value) == said
    assert not (tmp_path / "run" / "out").exists()
    # the declaration the refusal names is one the run takes
    raw["weights"]["partial_coverage"] = {"count": 1, "smallest": 0.333}
    plan = planned(raw)
    assert plan.refusals == []
    assert (
        "1 source units held in part by the targets, accepted as "
        "weights.partial_coverage declares (count = 1, smallest = 0.333)"
        in plan.summary()
    )


@pytest.mark.parametrize("smallest", [0.5, 0.334])
def test_a_smaller_share_than_declared_is_refused(partly, tmp_path, smallest):
    said = refused(tmp_path / "run", partly, {"count": 1, "smallest": smallest})
    assert f"weights.partial_coverage.smallest accepts {smallest:g}." in said
    assert "The table is not the one the declaration was made for." in said


def test_more_units_than_declared_are_refused(tmp_path):
    """Two units in part, and a declaration made for one."""
    two = table(tmp_path / "two", box(7, 1, 10, 2), u1=box(-1, 1, 2, 2))
    said = refused(tmp_path / "run", two, {"count": 1, "smallest": 0.1})
    assert (
        "the weights table records 2 source units that its targets hold in part" in said
    )
    assert "weights.partial_coverage.count accepts 1." in said


def test_a_declaration_for_a_table_that_records_none_changes_nothing(whole, tmp_path):
    plan = planned(raw_over(tmp_path / "run", whole, {"count": 3, "smallest": 0.2}))
    assert plan.refusals == []
    assert "held in part" not in plan.summary()


def run(root: Path, weights: Path, accepted=None, stage="all") -> delta.DeltaResult:
    return delta.run_delta(
        delta.DeltaPipelineConfig.model_validate(raw_over(root, weights, accepted)),
        stage=stage,
    )


def test_a_declared_table_gives_the_leaves_and_statistics_of_the_part_it_holds(
    partly, whole, tmp_path
):
    """With the declaration the run takes the table, and a unit's whole
    value goes to the targets that hold part of it, so the leaves and the
    statistics are those of the table whose u2 is that part alone. The
    manifests say what was accepted, and a run that declares nothing
    says nothing."""
    got = run(tmp_path / "partly_run", partly, ACCEPTED)
    want = run(tmp_path / "whole_run", whole)
    assert (
        sorted(got.leaf_paths) == sorted(want.leaf_paths) and len(got.leaf_paths) == 3
    )
    for leaf, path in want.leaf_paths.items():
        ours, theirs = (
            delta.read_delta_leaf(got.leaf_paths[leaf]),
            delta.read_delta_leaf(path),
        )
        pd.testing.assert_frame_equal(ours.frame, theirs.frame, check_exact=True)
        assert (ours.gradient == theirs.gradient).all()
        assert ours.gradient.shape == theirs.gradient.shape == (6, 4)
    pd.testing.assert_frame_equal(
        pd.read_parquet(got.stats_path),
        pd.read_parquet(want.stats_path),
        check_exact=True,
    )
    assert got.manifest["weights"]["partial_coverage"] == ACCEPTED
    assert got.stats_manifest["partial_coverage_accepted"] == ACCEPTED
    assert sorted(want.manifest["weights"]) == [
        "dir",
        "normalization",
        "sha256",
        "stem",
        "weight",
    ]
    assert "partial_coverage_accepted" not in want.stats_manifest


@pytest.mark.parametrize("written_under", ["declared", "undeclared"])
def test_a_reduce_is_refused_where_the_declaration_is_not_the_leaves(
    partly, whole, tmp_path, written_under
):
    """Leaves written under a declaration are not mixed by a config that
    drops it, and leaves written under none are not mixed by one that
    adds it, so the statistics manifest says what the leaves were made
    under."""
    root = tmp_path / "run"
    declared = written_under == "declared"
    raw = raw_over(root, partly if declared else whole, ACCEPTED if declared else None)
    delta.run_delta(delta.DeltaPipelineConfig.model_validate(raw), stage="aggregate")
    if declared:
        del raw["weights"]["partial_coverage"]
    else:
        raw["weights"]["partial_coverage"] = ACCEPTED
    with pytest.raises(delta.DeltaRefused) as error:
        delta.run_delta(delta.DeltaPipelineConfig.model_validate(raw), stage="reduce")
    assert "and the config differ in 'weights'" in str(error.value)
    assert not (root / "out" / "delta.manifest.json").exists()
