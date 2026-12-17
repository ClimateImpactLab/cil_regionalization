"""The declarations held to what runs write. Two runs of one config on one
machine write the same manifests but for the fields `MEASURED_FIELDS`
names, and two runs on two machines differ only in the fields
`MACHINE_FIELDS` names. A field left undeclared shows as a difference,
and a machine field declared as measured shows as one gone missing."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from cil_regionalization import leaves, manifest, resident, zarr_io
from cil_regionalization.backends import local
from cil_regionalization.manifest import MACHINE_FIELDS, compare_manifests
from cil_regionalization.pipelines import montecarlo
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from cil_regionalization.reduce import pandas_blocks
from tests.conftest import needs
from tests.integration.test_montecarlo_pipeline import (
    _LEVELS,
    _build_tree,
    _leaves_cfg,
    _weights_artifact,
)
from tests.integration.test_zarr_stores import _dataset, _raw
from tests.integration.zarr_stores import write_store


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    return _weights_artifact(tmp_path, ["T1", "T2"])


def _reading(monkeypatch, gb: float) -> None:
    """Every reading this process takes, fixed at ``gb``, and the weights
    build's clock fixed at zero."""
    peak = int(gb * 1e9)
    monkeypatch.setattr(local, "time", SimpleNamespace(perf_counter=lambda: 0.0))
    monkeypatch.setattr(montecarlo, "peak_resident_bytes", lambda: peak)
    monkeypatch.setattr(pandas_blocks, "_peak_resident_bytes", lambda: peak)
    monkeypatch.setattr(pandas_blocks, "_readings", lambda: (peak, peak))


def test_two_runs_differ_only_in_what_they_measured(weights_dir, tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    _build_tree(tree, _LEVELS)
    raw = _leaves_cfg(weights_dir, tree, tmp_path / "out").model_dump()
    run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="aggregate")

    # One config, so one stem on both sides. The manifest names its
    # statistics file, and each side's is read before the other's run
    # writes over it.
    written: dict[str, list[dict]] = {"reduce": [], "all": [], "all with leaves": []}
    for side, gb in (("a", 1.0), ("b", 2.0)):
        _reading(monkeypatch, gb)
        red = json.loads(json.dumps(raw))
        red["output"].update(stem="reduced", leaves_stem="statistics")
        red["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": 1}}
        run_pipeline(MonteCarloPipelineConfig.model_validate(red), stage="reduce")
        written["reduce"].append(
            json.loads((tmp_path / "out" / "reduced.manifest.json").read_text())
        )
        whole = json.loads(json.dumps(raw))
        whole["output"].update(stem="all", write_leaves=False)
        run_pipeline(MonteCarloPipelineConfig.model_validate(whole))
        written["all"].append(
            json.loads((tmp_path / "out" / "all.manifest.json").read_text())
        )
        # a run that writes its leaves names their manifest, whose bytes
        # hold the readings
        kept = json.loads(json.dumps(raw))
        kept["output"].update(dir=str(tmp_path / "kept"), stem="all")
        run_pipeline(MonteCarloPipelineConfig.model_validate(kept))
        written["all with leaves"].append(
            json.loads((tmp_path / "kept" / "all.manifest.json").read_text())
        )

    for stage, (a, b) in written.items():
        # the readings did reach the manifests, so the comparison judges them
        assert a != b, stage
        comparison = compare_manifests(a, b)
        assert comparison.equal, (stage, comparison.differences)


def _machine(monkeypatch, other: bool) -> None:
    """Every function that reports a machine field, left as the real
    machine gives it or patched to give another machine's answer."""
    if not other:
        return
    versions = {"pandas": "another"}
    for module in (manifest, montecarlo, pandas_blocks):
        monkeypatch.setattr(module, "collect_package_versions", lambda *a: versions)
    monkeypatch.setattr(manifest, "python_version", lambda: "another")
    monkeypatch.setattr(manifest, "collect_environment", lambda: {"machine": "another"})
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
    monkeypatch.setattr(pandas_blocks, "_start_method", lambda context: "another")
    monkeypatch.setattr(resident, "reading", lambda: "another reading")
    monkeypatch.setattr(zarr_io, "zarr_version", lambda: "another")


def _threads_of_this_process(max_workers, mp_context, initializer, initargs):
    """The reduce's pool, with its workers as threads of this process, so
    the readings fixed here reach them."""
    return ThreadPoolExecutor(
        max_workers=max_workers, initializer=initializer, initargs=initargs
    )


def _config(raw: dict, link) -> MonteCarloPipelineConfig:
    """The config of ``raw`` as a machine reads it. The other machine
    keeps the same files under another root, ``link``, which is a link
    to the root of the disk. Every part below the root is then the same
    on both machines, and the root's value is not."""
    if link is None:
        return MonteCarloPipelineConfig.model_validate(raw)

    def moved(value, at=()):
        if isinstance(value, dict):
            return {key: moved(inner, at + (key,)) for key, inner in value.items()}
        if isinstance(value, list):
            return [moved(inner, at) for inner in value]
        # where a run writes is under no root
        if isinstance(value, str) and value.startswith("/") and at[:1] != ("output",):
            return f"{link}{value}"
        return value

    return MonteCarloPipelineConfig.model_validate(
        {**moved(raw), "roots": {"disk": str(link)}}
    )


def _runs(tmp_path, weights_dir, monkeypatch) -> dict[str, list[dict]]:
    """The manifests made on the real machine and on another, with the
    memory this process reads the same on both. The other machine reads
    the same files under another root. The reduce with two
    workers is the one that records how its workers start, the weights
    build is the one that records the Python version, and the run over a
    zarr store records the zarr version in both its manifests."""
    # one target a row group, so the reduce has two blocks, and two
    # workers start only when there are two blocks for them
    monkeypatch.setattr(leaves, "TARGETS_PER_GROUP", 1)
    tree = tmp_path / "tree"
    _build_tree(tree, _LEVELS)
    write_store(tmp_path / "stores" / "damages_batch0.zarr", _dataset(0))
    raw = _leaves_cfg(weights_dir, tree, tmp_path / "out").model_dump()
    run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="aggregate")
    written: dict[str, list[dict]] = {}
    elsewhere = tmp_path / "elsewhere"
    elsewhere.symlink_to("/")
    for side, other in (("a", False), ("b", True)):
        link = elsewhere if other else None
        with monkeypatch.context() as m:
            _reading(m, 1.0)
            m.setattr(pandas_blocks, "ProcessPoolExecutor", _threads_of_this_process)
            _machine(m, other)
            for workers in (1, 2):
                red = json.loads(json.dumps(raw))
                # one stem on both sides, read before the other side's run
                red["output"].update(
                    stem=f"reduced_{workers}", leaves_stem="statistics"
                )
                red["reduce"] = {
                    "pandas": {"targets_per_block": 1, "n_workers": workers}
                }
                run_pipeline(_config(red, link), stage="reduce")
            whole = json.loads(json.dumps(raw))
            whole["output"].update(stem="all", write_leaves=False)
            run_pipeline(_config(whole, link))
            # a run that writes its leaves names their manifest by the
            # hash of its file, whose bytes hold the machine's fields
            kept = json.loads(json.dumps(raw))
            kept["output"].update(dir=str(tmp_path / "kept"), stem="all")
            run_pipeline(_config(kept, link))
            written.setdefault("whole run with leaves", []).append(
                json.loads((tmp_path / "kept" / "all.manifest.json").read_text())
            )
            (tmp_path / "kept").rename(tmp_path / f"kept_{side}")
            # built twice at one path, so the two configs hash alike
            build = tmp_path / "weights"
            build.mkdir()
            _weights_artifact(build, ["T1", "T2"])
            weights_manifest = build / "weights_out" / "weights.manifest.json"
            written.setdefault("weights", []).append(
                json.loads(weights_manifest.read_text())
            )
            build.rename(tmp_path / f"weights_{side}")
            # at one path on both sides, and the run writes no leaves, so
            # neither manifest holds a path or a hash of the other's
            store_out = tmp_path / "store_out"
            store_raw = _raw(weights_dir, tmp_path / "stores", store_out)
            store_raw["output"]["write_leaves"] = False
            run_pipeline(_config(store_raw, link))
            store_raw["output"]["write_leaves"] = True
            run_pipeline(_config(store_raw, link), stage="aggregate")
            written.setdefault("store run", []).append(
                json.loads((store_out / "statistics.manifest.json").read_text())
            )
            written.setdefault("store leaves", []).append(
                json.loads(
                    (
                        store_out / "leaves" / "statistics.leaves.manifest.json"
                    ).read_text()
                )
            )
            store_out.rename(tmp_path / f"store_out_{side}")
        for what, stem in (
            ("reduce with one worker", "reduced_1"),
            ("reduce with two workers", "reduced_2"),
            ("whole run", "all"),
        ):
            written.setdefault(what, []).append(
                json.loads((tmp_path / "out" / f"{stem}.manifest.json").read_text())
            )
    return written


def _names(path: str) -> set[str]:
    return set(path.replace("]", "").replace("[", ".").split("."))


@needs("xarray", "zarr")
def test_two_machines_differ_only_in_what_describes_them(
    weights_dir, tmp_path, monkeypatch
):
    reached: set[str] = set()
    for what, (a, b) in _runs(tmp_path, weights_dir, monkeypatch).items():
        with monkeypatch.context() as m:
            m.setattr(manifest, "MEASURED_FIELDS", frozenset())
            m.setattr(manifest, "MACHINE_FIELDS", frozenset())
            changed = compare_manifests(a, b).differences
        # a machine field declared as measured would be missing here
        assert compare_manifests(a, b).differences == changed, what
        # and one left undeclared would sit under no machine field
        for path in changed:
            assert _names(path) & MACHINE_FIELDS, (what, path)
            reached |= _names(path) & MACHINE_FIELDS
        assert compare_manifests(a, b, across_machines=True).equal, what
    # every machine field changed with the machine. Each has a reporter
    # the test patches, but for the roots, which the other machine's
    # config declares.
    assert reached == MACHINE_FIELDS
