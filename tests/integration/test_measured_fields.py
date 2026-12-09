"""The declarations held to what runs write. Two runs of one config on one
machine write the same manifests but for the fields `MEASURED_FIELDS`
names, and two runs on two machines differ only in the fields
`MACHINE_FIELDS` names. A field left undeclared shows as a difference,
and a machine field declared as measured shows as one gone missing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cil_regionalization import manifest, resident
from cil_regionalization.manifest import MACHINE_FIELDS, compare_manifests
from cil_regionalization.pipelines import montecarlo
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from cil_regionalization.reduce import pandas_blocks
from tests.integration.test_montecarlo_pipeline import (
    _LEVELS,
    _build_tree,
    _leaves_cfg,
    _weights_artifact,
)


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    return _weights_artifact(tmp_path, ["T1", "T2"])


def _reading(monkeypatch, gb: float) -> None:
    peak = int(gb * 1e9)
    monkeypatch.setattr(montecarlo, "peak_resident_bytes", lambda: peak)
    monkeypatch.setattr(pandas_blocks, "_peak_resident_bytes", lambda: peak)
    monkeypatch.setattr(pandas_blocks, "_readings", lambda: (peak, peak))


def test_two_runs_differ_only_in_what_they_measured(weights_dir, tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    _build_tree(tree, _LEVELS)
    raw = _leaves_cfg(weights_dir, tree, tmp_path / "out").model_dump()
    run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="aggregate")

    written: dict[str, list[dict]] = {"reduce": [], "all": []}
    for side, gb in (("a", 1.0), ("b", 2.0)):
        _reading(monkeypatch, gb)
        red = json.loads(json.dumps(raw))
        red["output"].update(stem=f"reduced_{side}", leaves_stem="statistics")
        red["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": 1}}
        run_pipeline(MonteCarloPipelineConfig.model_validate(red), stage="reduce")
        written["reduce"].append(
            json.loads((tmp_path / "out" / f"reduced_{side}.manifest.json").read_text())
        )
        whole = json.loads(json.dumps(raw))
        whole["output"].update(stem=f"all_{side}", write_leaves=False)
        run_pipeline(MonteCarloPipelineConfig.model_validate(whole))
        written["all"].append(
            json.loads((tmp_path / "out" / f"all_{side}.manifest.json").read_text())
        )

    for stage, (a, b) in written.items():
        # the readings did reach the manifests, so the comparison judges them
        assert a != b, stage
        comparison = compare_manifests(a, b)
        assert comparison.equal, (stage, comparison.differences)


def _machine(monkeypatch, other: bool) -> None:
    """Everything that describes the machine, as the real one gives it or
    as another machine would."""
    if not other:
        return
    versions = {"pandas": "another"}
    monkeypatch.setattr(montecarlo, "collect_package_versions", lambda *a: versions)
    monkeypatch.setattr(pandas_blocks, "collect_package_versions", lambda *a: versions)
    real_threads, real_pin = montecarlo.reader_threads, pandas_blocks.pin_reader_threads
    monkeypatch.setattr(
        montecarlo,
        "reader_threads",
        lambda workers: {**real_threads(workers), "memory_pool": "another"},
    )
    monkeypatch.setattr(
        pandas_blocks,
        "pin_reader_threads",
        lambda workers: {**real_pin(workers), "memory_pool": "another"},
    )
    monkeypatch.setattr(pandas_blocks, "_not_judged_here", lambda: "another machine")
    monkeypatch.setattr(resident, "reading", lambda: "another reading")


def _runs(tmp_path, weights_dir, monkeypatch) -> dict[str, list[dict]]:
    """The reduce's and the whole run's manifests on the real machine and
    on another, with the memory read the same on both."""
    tree = tmp_path / "tree"
    _build_tree(tree, _LEVELS)
    raw = _leaves_cfg(weights_dir, tree, tmp_path / "out").model_dump()
    run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="aggregate")
    written: dict[str, list[dict]] = {"reduce": [], "all": []}
    for side, other in (("a", False), ("b", True)):
        with monkeypatch.context() as m:
            _reading(m, 1.0)
            _machine(m, other)
            red = json.loads(json.dumps(raw))
            red["output"].update(stem=f"reduced_{side}", leaves_stem="statistics")
            red["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": 1}}
            run_pipeline(MonteCarloPipelineConfig.model_validate(red), stage="reduce")
            whole = json.loads(json.dumps(raw))
            whole["output"].update(stem=f"all_{side}", write_leaves=False)
            run_pipeline(MonteCarloPipelineConfig.model_validate(whole))
        for stage, stem in (("reduce", f"reduced_{side}"), ("all", f"all_{side}")):
            written[stage].append(
                json.loads((tmp_path / "out" / f"{stem}.manifest.json").read_text())
            )
    return written


def test_two_machines_differ_only_in_what_describes_them(
    weights_dir, tmp_path, monkeypatch
):
    for stage, (a, b) in _runs(tmp_path, weights_dir, monkeypatch).items():
        with monkeypatch.context() as m:
            m.setattr(manifest, "MEASURED_FIELDS", frozenset())
            m.setattr(manifest, "MACHINE_FIELDS", frozenset())
            changed = compare_manifests(a, b).differences
        # the other machine did reach the manifests, so this judges them
        assert changed, stage
        # a machine field declared as measured would be missing here
        assert compare_manifests(a, b).differences == changed, stage
        # and one left undeclared would sit under no machine field
        names = {
            path: set(path.replace("]", "").replace("[", ".").split("."))
            for path in changed
        }
        assert [p for p, parts in names.items() if not parts & MACHINE_FIELDS] == [], (
            stage
        )
        assert compare_manifests(a, b, across_machines=True).equal, stage
