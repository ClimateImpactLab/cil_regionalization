"""The threads a run's readers take, set in each process that reads and
recorded beside the measurements, whatever the shell that launched it."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pytest

from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from cil_regionalization.threads import IO_THREADS, reader_threads
from tests.integration import test_montecarlo_pipeline as pipeline_tests


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    """The pipeline tests' artifact, T1 and T2 over u1 and u2."""
    return pipeline_tests._weights_artifact(tmp_path, ["T1", "T2"])


@pytest.fixture
def one_target_a_group(monkeypatch):
    """Two targets make two row groups, so a reduce has two blocks."""
    from cil_regionalization import leaves

    monkeypatch.setattr(leaves, "TARGETS_PER_GROUP", 1)


@pytest.fixture(autouse=True)
def pools():
    """Arrow's pools as they were, since a run in this process sets them."""
    cpu, io = pa.cpu_count(), pa.io_thread_count()
    yield
    pa.set_cpu_count(cpu)
    pa.set_io_thread_count(io)


@pytest.mark.usefixtures("one_target_a_group")
def test_the_reduce_workers_take_their_share_whatever_launched_them(
    weights_dir, tmp_path, monkeypatch
):
    """The launching shell says seven threads. A spawned worker starts
    with them, and it went red with the workers left that way."""
    raw, _, out = pipeline_tests.TestReduce()._aggregated(weights_dir, tmp_path)
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.setenv("ARROW_IO_THREADS", "7")
    pipeline_tests.TestReduce._reduce(
        raw, stem="two", memory_gb=2 * pipeline_tests._ONE_GROUP_GB, n_workers=2
    )
    manifest = json.loads((out / "two.manifest.json").read_text())
    assert manifest["reduce"]["blocks"] == 2
    # the blocks ran in workers, which only a pool of them names
    assert manifest["reduce"]["block_size"]["start_method"] is not None
    record = manifest["reduce"]["block_size"]["threads"]
    share = reader_threads(2)["threads"]
    assert record["workers"] == 2 and record["threads"] == share
    assert record["arrow_cpu_threads"] == share
    assert record["arrow_io_threads"] == IO_THREADS
    assert record["launch_environment"]["OMP_NUM_THREADS"] == "7"


def test_a_run_in_one_process_sets_its_own_pools(weights_dir, tmp_path):
    """It went red with the aggregate's setup leaving the pools as they
    were."""
    raw, _, out = pipeline_tests.TestReduce()._aggregated(weights_dir, tmp_path)
    pa.set_cpu_count(3)
    pa.set_io_thread_count(3)
    raw["output"]["dir"] = str(tmp_path / "again")
    run_pipeline(MonteCarloPipelineConfig.model_validate(raw))
    alone = reader_threads(1)["threads"]
    assert pa.cpu_count() == alone and pa.io_thread_count() == IO_THREADS


def test_the_manifests_record_the_aggregate_threads(weights_dir, tmp_path):
    raw, _, out = pipeline_tests.TestReduce()._aggregated(weights_dir, tmp_path)
    raw["run"]["n_workers"] = 2
    raw["output"].update(dir=str(tmp_path / "two_workers"), write_leaves=True)
    run_pipeline(MonteCarloPipelineConfig.model_validate(raw))
    two = tmp_path / "two_workers"
    stats = json.loads((two / "statistics.manifest.json").read_text())
    leaves = json.loads(
        (two / "leaves" / "statistics.leaves.manifest.json").read_text()
    )
    assert stats["aggregate_threads"] == leaves["aggregate_threads"]
    assert stats["aggregate_threads"]["workers"] == 2
    assert stats["aggregate_threads"]["threads"] == reader_threads(2)["threads"]
