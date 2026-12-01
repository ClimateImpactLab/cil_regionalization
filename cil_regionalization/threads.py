"""The threads Arrow's readers take in a process of the pipeline, from
the CPUs the process was allotted and not from the environment that
launched it.

Arrow sizes its CPU pool from OMP_NUM_THREADS or the node's CPUs and its
IO pool from ARROW_IO_THREADS, so a run left to it holds as much memory
as the shell it was submitted from allows. Each process that reads sets
its CPU pool to its share of the allotment and its IO pool to
``IO_THREADS`` instead. The allocator is recorded and not set, since
choosing one is a measurement of its own, so the memory of two runs
compares only when their allocators match.
"""

from __future__ import annotations

import os
from typing import Optional

import pyarrow as pa

# What Arrow would otherwise size its pools or pick its allocator from,
# recorded as the run found them.
_LAUNCH_VARIABLES = (
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "ARROW_IO_THREADS",
    "ARROW_DEFAULT_MEMORY_POOL",
)


def allotted_cpus() -> Optional[int]:
    """The CPUs this process may run on, or None where the platform does
    not say, as macOS does not."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


# Arrow's own size for the IO pool. The CPU pool is what moves the memory a
# reader holds, the IO pool is what moves the time it takes to read. Written
# here rather than read from the env so a submitting shell cannot change what
# a run does.
IO_THREADS = 8


def reader_threads(workers: int) -> dict:
    """The record of the threads one of ``workers`` processes that read at
    once takes, its share of the allotted CPUs and at least one for the CPU
    pool and ``IO_THREADS`` for the IO pool. Where the platform does not say
    which CPUs the process was allotted the CPU pool is one, and never the
    node's count."""
    if workers < 1:
        raise ValueError(f"workers is {workers}; at least one process reads")
    allotted = allotted_cpus()
    if allotted is None:
        threads = 1
        source = (
            "one, since the platform does not say which CPUs the process was allotted"
        )
    else:
        threads = max(1, allotted // workers)
        source = "the allotted CPUs shared among the workers that read at once"
    return {
        "threads": threads,
        "io_threads": IO_THREADS,
        "allotted_cpus": allotted,
        "workers": workers,
        "from": source,
        "memory_pool": pa.default_memory_pool().backend_name,
        "launch_environment": {
            name: os.environ.get(name) for name in _LAUNCH_VARIABLES
        },
    }


def pin_reader_threads(workers: int) -> dict:
    """`reader_threads` set as the size of Arrow's CPU and IO pools in
    this process, with the sizes the pools then report."""
    record = reader_threads(workers)
    pa.set_cpu_count(record["threads"])
    pa.set_io_thread_count(record["io_threads"])
    return {
        **record,
        "arrow_cpu_threads": pa.cpu_count(),
        "arrow_io_threads": pa.io_thread_count(),
    }
