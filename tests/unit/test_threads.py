"""The threads Arrow's readers take, from the allotted CPUs."""

from __future__ import annotations

import os

import pyarrow as pa
import pytest

from cil_regionalization import threads
from cil_regionalization.threads import IO_THREADS, pin_reader_threads, reader_threads


@pytest.fixture(autouse=True)
def pools():
    """Arrow's pools as they were, since setting them is for the process."""
    cpu, io = pa.cpu_count(), pa.io_thread_count()
    yield
    pa.set_cpu_count(cpu)
    pa.set_io_thread_count(io)


def _allotted(monkeypatch, n: int) -> None:
    monkeypatch.setattr(
        os, "sched_getaffinity", lambda pid: set(range(n)), raising=False
    )


@pytest.mark.parametrize("workers,share", [(16, 1), (4, 4), (5, 3), (32, 1), (1, 16)])
def test_a_worker_takes_its_share_of_the_allotment(monkeypatch, workers, share):
    """It went red with the node's count in place of the allotment."""
    _allotted(monkeypatch, 16)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    record = reader_threads(workers)
    assert record["threads"] == share and record["io_threads"] == IO_THREADS
    assert record["allotted_cpus"] == 16 and record["workers"] == workers


def test_both_pools_are_set_whatever_the_launching_environment_said(monkeypatch):
    """The launching variables are recorded and not followed. The IO pool
    is IO_THREADS and not the CPU share. It went red with the pools left
    as Arrow sized them, and with the IO pool at the CPU share."""
    _allotted(monkeypatch, 16)
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.setenv("ARROW_IO_THREADS", "5")
    pa.set_cpu_count(7)
    pa.set_io_thread_count(5)
    record = pin_reader_threads(4)
    assert pa.cpu_count() == 4 and pa.io_thread_count() == IO_THREADS
    assert record["arrow_cpu_threads"] == 4
    assert record["arrow_io_threads"] == record["io_threads"] == IO_THREADS
    assert record["launch_environment"]["OMP_NUM_THREADS"] == "7"
    assert record["launch_environment"]["ARROW_IO_THREADS"] == "5"
    assert record["memory_pool"] == pa.default_memory_pool().backend_name


@pytest.mark.parametrize("unreadable", ["absent", "raises"])
def test_without_an_allotment_it_is_one_and_never_the_node(monkeypatch, unreadable):
    """It went red with the node's count taken when the platform does
    not say."""
    if unreadable == "absent":
        monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    else:

        def refused(pid):
            raise OSError("not allowed")

        monkeypatch.setattr(os, "sched_getaffinity", refused, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    record = reader_threads(1)
    assert record["threads"] == 1 and record["allotted_cpus"] is None
    assert record["from"].startswith("one, since the platform does not say")
    assert threads.allotted_cpus() is None


def test_no_worker_is_refused():
    with pytest.raises(ValueError, match="at least one process reads"):
        reader_threads(0)
