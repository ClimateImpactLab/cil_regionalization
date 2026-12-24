"""A montecarlo run, its reduce and a regroup declare what the table's
value is in, as a delta run does: ``data.units``, or ``regroup.units``,
goes into the manifests under ``declared_units``, beside the units the
files state, which are the input's and need not be the table's. A run
that declares none writes what it wrote, and the declaration changes no
table.

The runs are the regroup tests' states and countries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cil_regionalization import leaves
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from tests.integration.test_regroup_stage import (
    STATES,
    _regroup,
    _regroup_cfg,
    _run_cfg,
    _tree,
    _weights,
)

SHARE = "fraction of GDP"


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """The regroup tests' state weights, with two states a row group."""
    monkeypatch.setattr(leaves, "TARGETS_PER_GROUP", 2)
    return {
        "root": tmp_path,
        "states": _weights(tmp_path, "states", STATES, ["iso", "adm1"]),
    }


def tree_of(setup) -> Path:
    """The regroup tests' tree, written once under the test's folder."""
    tree = setup["root"] / "tree"
    return tree if tree.exists() else _tree(setup["root"])


def run(setup, name: str, units=None, stage: str = "all") -> Path:
    """The states' ratio run under ``name``, declaring ``units``."""
    out = setup["root"] / name
    cfg = _run_cfg(setup["states"], tree_of(setup), out, "ratio")
    if units is not None:
        cfg["data"]["units"] = units
    run_pipeline(MonteCarloPipelineConfig.model_validate(cfg), stage=stage)
    return out


def reduce(setup, out: Path, units=None) -> Path:
    """The reduce of the leaves under ``out``, declaring ``units``."""
    cfg = _run_cfg(setup["states"], tree_of(setup), out, "ratio")
    if units is not None:
        cfg["data"]["units"] = units
    run_pipeline(MonteCarloPipelineConfig.model_validate(cfg), stage="reduce")
    return out


def manifest(out: Path) -> dict:
    return json.loads((out / "statistics.manifest.json").read_text())


def leaves_manifest(out: Path) -> dict:
    return json.loads((out / "leaves" / "statistics.leaves.manifest.json").read_text())


def test_a_run_writes_its_declared_units_into_both_manifests(setup):
    out = run(setup, "declared", units=SHARE)
    assert manifest(out)["declared_units"] == SHARE
    assert leaves_manifest(out)["declared_units"] == SHARE


def test_a_run_that_keeps_no_leaves_declares_its_units_too(setup):
    """A run that writes no leaves reduces what it aggregated in memory,
    and its statistics manifest says the declaration as well."""
    out = setup["root"] / "in_memory"
    cfg = _run_cfg(setup["states"], tree_of(setup), out, "ratio")
    cfg["data"]["units"] = SHARE
    cfg["output"]["write_leaves"] = False
    run_pipeline(MonteCarloPipelineConfig.model_validate(cfg))
    assert manifest(out)["declared_units"] == SHARE
    assert not (out / "leaves").exists()


def test_a_run_that_declares_none_writes_what_it_wrote(setup):
    plain = run(setup, "plain")
    declared = run(setup, "declared", units=SHARE)
    assert "declared_units" not in manifest(plain)
    assert "declared_units" not in leaves_manifest(plain)
    # the declaration changes no table, byte for byte
    assert (plain / "statistics.parquet").read_bytes() == (
        declared / "statistics.parquet"
    ).read_bytes()
    assert set(manifest(declared)) - set(manifest(plain)) == {"declared_units"}


def test_a_reduce_declares_the_units_of_leaves_aggregated_without_any(setup):
    out = run(setup, "late", stage="aggregate")
    reduce(setup, out, units=SHARE)
    assert manifest(out)["declared_units"] == SHARE
    assert "declared_units" not in leaves_manifest(out)


def test_a_reduce_that_declares_none_keeps_its_leaves_units(setup):
    out = run(setup, "kept", units=SHARE, stage="aggregate")
    reduce(setup, out)
    assert manifest(out)["declared_units"] == SHARE


def test_a_reduce_that_declares_other_units_than_its_leaves_is_refused(setup):
    out = run(setup, "apart", units=SHARE, stage="aggregate")
    with pytest.raises(ValueError, match="A table has one unit"):
        reduce(setup, out, units="2005 PPP USD")


def regroup(setup, leaves: Path, name: str, units=None) -> dict:
    cfg = _regroup_cfg(leaves, setup["root"] / name)
    if units is not None:
        cfg["regroup"]["units"] = units
    _regroup(cfg)
    return manifest(setup["root"] / name)


def test_a_regroup_writes_its_declared_units(setup):
    leaves = run(setup, "states")
    said = regroup(setup, leaves, "countries", units=SHARE)
    assert said["declared_units"] == SHARE
    assert "declared_units" not in regroup(setup, leaves, "plain")


def test_a_regroup_that_declares_none_keeps_its_leaves_units(setup):
    leaves = run(setup, "states", units=SHARE)
    assert regroup(setup, leaves, "countries")["declared_units"] == SHARE


def test_a_regroup_that_declares_other_units_than_its_leaves_is_refused(setup):
    leaves = run(setup, "states", units=SHARE)
    with pytest.raises(ValueError, match="A table has one unit"):
        regroup(setup, leaves, "countries", units="2005 PPP USD")


@pytest.mark.parametrize("where", ["data", "regroup"])
def test_an_empty_declaration_is_refused(setup, where):
    if where == "data":
        cfg = _run_cfg(setup["states"], tree_of(setup), setup["root"] / "x", "ratio")
        cfg["data"]["units"] = ""
        with pytest.raises(ValueError):
            MonteCarloPipelineConfig.model_validate(cfg)
    else:
        from cil_regionalization.pipelines.regroup import RegroupPipelineConfig

        cfg = _regroup_cfg(setup["root"], setup["root"] / "y")
        cfg["regroup"]["units"] = ""
        with pytest.raises(ValueError):
            RegroupPipelineConfig.model_validate(cfg)
