"""The pandas backend, with the statistics taken one block of targets at
a time.

A block is a run of consecutive row groups, sized so that a worker is
planned to hold no more than its share of ``memory_gb``, or of the size
``targets_per_block`` declares. A worker reads its block from every leaf
file and pools it with `stats.pooled_statistics`, so the numbers are
those of `stats`.

The size of a block rests on an estimate of the bytes a kept row takes,
calibrated on resident memory. The first block is built alone, in a
worker of its own, and measured as the growth of that worker's peak
resident memory, and the manifest records the estimate and the
measurement side by side. On Linux a run sized by the estimate is
refused when the measurement of a block large enough to judge is more
than 1.25 times the estimate. On macOS the measurement is recorded and
not judged, since the same block has read there several times more
from one fresh worker to the next, for a cause not found. In a single
process that has already done other work the peak
cannot be put down to the block, so there is no measurement and no
judgement.
"""

# `stats.pooled_statistics` needs every member of a target at once and
# nothing of any other target, which is why the targets can be taken a
# block at a time.

from __future__ import annotations

import multiprocessing
import os
import statistics
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from cil_regionalization import leaves as leaf_format
from cil_regionalization import resident
from cil_regionalization.combine import combine as combine_frames
from cil_regionalization.manifest import collect_package_versions
from cil_regionalization.reduce.base import (
    PandasReduceOptions,
    ReduceBackend,
    ReduceRequest,
    RegroupSpec,
)
from cil_regionalization.resident import peak_resident_bytes as _peak_resident_bytes
from cil_regionalization.threads import pin_reader_threads, reader_threads
from cil_regionalization.resident import readings as _readings
from cil_regionalization.apply import DENOMINATOR_COLUMN, NUMERATOR_COLUMN, SHARE_COLUMN
from cil_regionalization.stats import (
    GroupError,
    UnweightedModelWeightsWarning,
    _behind,
    _exact_group_sums,
    _float_values,
    PARTIAL_NAMED,
    _plain,
    _window_label,
    over_whole_windows,
    partial_record,
    partial_windows,
    pooled_statistics,
    window_means,
    window_years,
)
from cil_regionalization.workers import WorkerDied, shut_down_broken

# What a block is planned to take for a row it keeps, and for each
# dimension that row has of its own, set from a calibration on macOS.
# Every run records what its blocks took in its manifest under
# reduce.block_size. A worker killed for memory costs the pass, and a
# block that is smaller than it had to be costs opens.
BYTES_PER_ROW = 240
BYTES_PER_DIMENSION = 40
# The kept rows a first block needs for its measurement to be judged.
# Below it the fixed cost of pooling a block outweighs what its rows
# take, and the measurement is recorded and not judged.
JUDGED_ROWS = 100_000
# A first block is refused when it takes more than this many times the
# estimate a kept row. It is a tolerance on the judged block standing for
# the others, not a correction of the estimate. Every block of a run is
# sized to the same budget and does the same work, so a first block well
# above the estimate says the estimate is wrong for that data, not that
# one block was unusual. That is why the tolerance can be tight, with
# room for the spread between workers' first blocks and not for an
# estimate that is wrong. A first block is judged on Linux alone, as
# `_not_judged_here` says.
REFUSED_ABOVE = 1.25
# Why a first block run in the process that planned the run has no
# measurement.
_SHARED_PEAK = (
    "the first block ran in the process that planned the run, whose peak "
    "resident memory includes what it did before, so the block's share of "
    "the peak cannot be told"
)
# Why a worker whose peak did not rise has none either. A block that
# fits in memory the worker already held, as a small one can in what the
# worker's setup freed, leaves the peak where it was.
_FLAT_PEAK = (
    "the worker's peak resident memory did not rise over the block, so the "
    "block fit in memory the worker already held and the peak says nothing "
    "of it"
)


# Why a worker's later block has no measurement of its own.
_LATER_BLOCK = (
    "a later block reuses memory its worker already holds, so its growth is "
    "what it needed beyond an earlier block and not its own footprint"
)


def _start_method(context) -> str:
    """How ``context`` starts worker processes, as the manifest records
    it."""
    return context.get_start_method()


def _not_judged_here() -> str | None:
    """Why a first block is not judged where this runs, or None on
    Linux, where it is. On macOS the same block has read several times
    more from one fresh worker to the next, for a cause not found, so a
    refusal there would be one against noise."""
    if sys.platform.startswith("linux"):
        return None
    return (
        f"a first block is judged only on Linux, and this ran on "
        f"{sys.platform}. On macOS the same block has read several times more "
        f"from one fresh worker to the next, for a cause not found, so its "
        f"measurement is recorded and not judged"
    )


def bytes_per_row(request: ReduceRequest) -> int:
    """The bytes a block is planned to take for each row it keeps,
    `BYTES_PER_ROW` and `BYTES_PER_DIMENSION` more for each dimension
    of the leaf and for its share, which is planned at a dimension's
    allowance. A regroup also plans that allowance for each column it
    holds for a row beyond what a plain reduce holds, which
    `_regroup_columns` names."""
    columns = (
        len(request.dimensions) + int(request.has_share) + _regroup_columns(request)
    )
    return BYTES_PER_ROW + BYTES_PER_DIMENSION * columns


def _regroup_columns(request: ReduceRequest) -> int:
    """The columns a regroup holds for each row it keeps beyond what a
    plain reduce holds. A ratio's are its numerator and denominator as
    read and the two sums `_regrouped` takes of them, and a total's the
    sum of its value, and either holds the share behind its value. A
    plain reduce reads a ratio's parts only while it leaves out the rows
    with no denominator, and holds none of them after."""
    if request.regroup is None:
        return 0
    return (4 if request.has_parts else 1) + 1


def kept_share(request: ReduceRequest) -> float:
    """The rows a block keeps of a row group, as a share of the group's
    rows in the leaf files. Under "window_mean" a leaf keeps its rows
    at one time value once for each of its windows, counted by its own
    windows and time values, since two leaves may differ in both.
    Otherwise a leaf keeps its rows inside its windows, and a row inside
    two windows counts twice.

    The leaves' year profile counts every row of a file. That includes a
    ratio leaf's rows whose denominator sums to zero, which the reduce
    drops, and under a regroup each target's rows, which it groups into
    fewer. So the plan over-reserves for them and never under-reserves."""
    kept = total = 0.0
    for leaf in request.leaves:
        if request.time_reduction != "window_mean":
            values = np.asarray(leaf.profile["values"], dtype=np.float64)
            rows = np.asarray(leaf.profile["rows"], dtype=np.float64)
            kept += sum(
                rows[(values >= start) & (values <= end)].sum()
                for _, start, end in leaf.windows
            )
        else:
            n_times = max(len(leaf.profile["values"]), 1)
            kept += leaf.rows / n_times * len(leaf.windows)
        total += leaf.rows
    return kept / total if total else 0.0


def unit_needs(rows_per_group, share: float, row_bytes: float) -> np.ndarray:
    """The bytes each row group is planned to take, its rows kept at
    ``share`` and counted as ``row_bytes`` a row."""
    return np.asarray(rows_per_group, dtype=np.float64) * share * row_bytes


def choose_blocks(
    rows_per_group, share: float, bytes_per_worker: float, row_bytes: float
) -> list[tuple[int, int]]:
    """Consecutive row groups packed into blocks of at most
    ``bytes_per_worker``, as (first, stop) pairs, with a kept row
    counted as ``row_bytes``. A block never starts on a group that holds
    nothing, so the empty groups before the first that holds rows are
    left out, and a later empty group joins the block before it.
    Raises if one group alone does not fit."""
    need = unit_needs(rows_per_group, share, row_bytes)
    if len(need) and need.max() > bytes_per_worker:
        raise _TooSmall(float(need.max()))
    blocks: list[tuple[int, int]] = []
    first, held = None, 0.0
    for g, size in enumerate(need.tolist()):
        if first is not None and held + size > bytes_per_worker:
            blocks.append((first, g))
            first, held = None, 0.0
        if size == 0.0 and first is None:
            continue
        if first is None:
            first = g
        held += size
    if first is not None:
        blocks.append((first, len(need)))
    return blocks


def fixed_blocks(rows_per_group, groups_per_block: int) -> list[tuple[int, int]]:
    """Consecutive row groups in blocks of ``groups_per_block``, as
    (first, stop) pairs. The empty groups before the first that holds
    rows are left out, as in `choose_blocks`, and the last block may be
    shorter."""
    rows = np.asarray(rows_per_group, dtype=np.float64)
    held = np.flatnonzero(rows > 0)
    if not len(held):
        return []
    start, end = int(held[0]), len(rows)
    return [
        (first, min(first + groups_per_block, end))
        for first in range(start, end, groups_per_block)
    ]


def block_starts(request: ReduceRequest) -> np.ndarray | None:
    """Under a regroup, the row groups a block may start at. They are
    those whose first target is the first of its group, since a block
    holds every row of the groups in it. None without a regroup."""
    if request.regroup is None:
        return None
    per_group = request.footer["targets_per_group"]
    firsts = np.arange(len(request.rows_per_group)) * per_group
    return np.flatnonzero(request.regroup.lead_array[firsts] == firsts)


def _whole_groups(blocks, starts: np.ndarray, n_groups: int) -> list[tuple[int, int]]:
    """``blocks`` with each one's end moved on to the next row group a
    block may start at, and those it then covers dropped."""
    bounds = np.append(starts, n_groups)
    out, end = [], 0
    for first, stop in blocks:
        first = max(first, end)
        if first >= stop:
            continue
        end = int(bounds[np.searchsorted(bounds, stop)])
        out.append((first, end))
    return out


class _TooSmall(ValueError):
    def __init__(self, largest_group: float) -> None:
        super().__init__(largest_group)
        self.largest_group = largest_group


class PandasBlocks(ReduceBackend):
    kind = "pandas"

    def __init__(self, options: PandasReduceOptions | None = None) -> None:
        self.options = options or PandasReduceOptions()

    def check_options(self) -> None:
        if self.options.memory_gb is None and self.options.targets_per_block is None:
            raise ValueError(
                "reducing leaves by blocks needs a memory budget. Set "
                "[reduce.pandas] memory_gb to what all the workers may "
                "hold together, or declare the size of a block in "
                "targets_per_block."
            )

    def _plan(self, request: ReduceRequest) -> dict:
        self.check_options()
        n_workers = self.options.n_workers or request.n_workers
        share = kept_share(request)
        row_bytes = bytes_per_row(request)
        kept = np.asarray(request.rows_per_group, dtype=np.float64) * share
        starts = block_starts(request)
        declared = self.options.targets_per_block
        if declared is not None:
            per_group = request.footer["targets_per_group"]
            if declared % per_group:
                raise ValueError(
                    f"[reduce.pandas] targets_per_block = {declared} is not a "
                    f"whole number of the leaves' row groups, which hold "
                    f"{per_group} targets each"
                )
            blocks = fixed_blocks(request.rows_per_group, declared // per_group)
            if starts is not None:
                blocks = _whole_groups(blocks, starts, len(kept))
            return {
                "by": "declared",
                "blocks": blocks,
                "n_workers": max(1, min(n_workers, len(blocks))),
                "per_worker_gb": None,
                "share": share,
                "row_bytes": row_bytes,
                "rows_in_largest_block": int(
                    max((kept[a:b].sum() for a, b in blocks), default=0)
                ),
                "groups_in_largest_block": max((b - a for a, b in blocks), default=0),
            }
        per_worker = self.options.memory_gb * 1e9 / n_workers
        # the row groups between two starts go into a block whole
        units = (
            np.asarray(request.rows_per_group, dtype=np.float64)
            if starts is None
            else np.add.reduceat(
                np.asarray(request.rows_per_group, dtype=np.float64), starts
            )
        )
        try:
            if starts is None:
                blocks = choose_blocks(units, share, per_worker, row_bytes)
            else:
                bounds = np.append(starts, len(kept)).tolist()
                blocks = [
                    (bounds[a], bounds[b])
                    for a, b in choose_blocks(units, share, per_worker, row_bytes)
                ]
        except _TooSmall as error:
            needed = error.largest_group * n_workers / 1e9
            smallest = (
                f"one row group of {request.footer['targets_per_group']} targets"
                if starts is None
                else "the smallest block that splits no group of targets"
            )
            raise ValueError(
                f"[reduce.pandas] memory_gb = {self.options.memory_gb:g} gives "
                f"each of {n_workers} workers {per_worker / 1e9:.3g} GB, and "
                f"{smallest} needs {error.largest_group / 1e9:.3g} GB. The "
                f"smallest budget that runs with {n_workers} workers is "
                f"{needed:.3g} GB."
            ) from None
        needs = unit_needs(units, share, row_bytes)
        return {
            "by": "estimate",
            "blocks": blocks,
            "n_workers": max(1, min(n_workers, len(blocks))),
            "per_worker_gb": per_worker / 1e9,
            "largest_unit_gb": float(needs.max()) / 1e9 if len(needs) else 0.0,
            "share": share,
            "row_bytes": row_bytes,
            "rows_in_largest_block": int(
                max((kept[a:b].sum() for a, b in blocks), default=0)
            ),
            "groups_in_largest_block": max((b - a for a, b in blocks), default=0),
        }

    def describe(self, request: ReduceRequest) -> dict:
        plan = self._plan(request)
        per_group = request.footer["targets_per_group"]
        n_blocks, n_leaves = len(plan["blocks"]), len(request.leaves)
        declared = plan["by"] == "declared"
        if declared:
            budget = (
                f"reduce: pandas, blocks of {self.options.targets_per_block} "
                f"targets as declared, over {plan['n_workers']} workers"
            )
            sized = (
                "  sized as declared, not from memory_gb. The first block is "
                "measured, and the measurement is recorded and not judged."
            )
        else:
            budget = (
                f"reduce: pandas, {self.options.memory_gb:g} GB over "
                f"{plan['n_workers']} workers, "
                f"{plan['per_worker_gb']:.3g} GB a worker"
            )
            largest = (
                f"the largest row group, of {per_group} "
                f"{'target' if per_group == 1 else 'targets'},"
                if request.regroup is None
                else "the largest block that splits no group of targets"
            )
            margin = (
                f"  {largest} needs {plan['largest_unit_gb']:.3g} GB of the "
                f"{plan['per_worker_gb']:.3g} GB a worker has, "
                f"{plan['largest_unit_gb'] / plan['per_worker_gb']:.2f} of it"
            )
            allowed = (
                (["each dimension of a leaf"] if request.dimensions else [])
                + (["its share"] if request.has_share else [])
                + (
                    ["each column the regroup holds"]
                    if request.regroup is not None
                    else []
                )
            )
            sized = (
                f"  sized at {plan['row_bytes']} bytes a row, "
                + (
                    f"{BYTES_PER_ROW} and {BYTES_PER_DIMENSION} for "
                    + " and for ".join(allowed)
                    + ", "
                    if allowed
                    else ""
                )
                + f"with "
                f"{plan['share']:.4g} of a group's rows kept"
                f"{', each with its year' if request.time_reduction != 'window_mean' else ''}. "
                f"The rows of a "
                f"group are known summed over the leaves, so this takes "
                f"every leaf to spread its rows over the groups alike. The "
                f"first block is measured in a worker of its own, and "
                + (
                    f"the run is refused if it takes more than {REFUSED_ABOVE} "
                    f"times that."
                    if _not_judged_here() is None
                    else f"on {sys.platform} it is recorded and not judged."
                )
            )
        return {
            "kind": self.kind,
            "engine": collect_package_versions(("pandas", "numpy", "pyarrow")),
            "options": {
                "memory_gb": self.options.memory_gb,
                "targets_per_block": self.options.targets_per_block,
                "n_workers": plan["n_workers"],
            },
            "blocks": n_blocks,
            "targets_in_largest_block": plan["groups_in_largest_block"] * per_group,
            "rows_in_largest_block": plan["rows_in_largest_block"],
            "opens_per_leaf": n_blocks,
            "opens": n_blocks * n_leaves,
            "per_worker_gb": plan["per_worker_gb"],
            "bytes_per_row": plan["row_bytes"],
            "kept_share": plan["share"],
            "text": [
                budget,
                *([] if declared else [margin]),
                f"  {n_blocks} blocks of up to "
                f"{plan['groups_in_largest_block'] * per_group} targets and "
                f"{plan['rows_in_largest_block']:,} rows",
                f"  {n_blocks} opens a leaf, {n_blocks * n_leaves:,} in all",
                sized,
                _threads_line(plan["n_workers"]),
            ],
        }

    def run(self, request: ReduceRequest) -> tuple[pd.DataFrame, dict]:
        plan = self._plan(request)
        if plan["by"] == "declared":
            warnings.warn(
                f"[reduce.pandas] targets_per_block = "
                f"{self.options.targets_per_block} declares the size of a "
                f"block, so the blocks are not sized from a memory budget, "
                f"and the measurement of the first block is recorded and not "
                f"judged",
                UserWarning,
                stacklevel=2,
            )
        sizing: dict = {}

        def judge(first: dict) -> None:
            sizing.update(_block_size_record(request, plan, first))
            if sizing["refused"]:
                raise ValueError(_too_heavy(request, plan, sizing))

        results = _run_blocks(request, plan["blocks"], plan["n_workers"], judge)
        frames = [r["stats"] for r in results if len(r["stats"])]
        if not frames:
            raise ValueError("reduce: the leaves hold no row inside any window")
        stats = pd.concat(frames, ignore_index=True)
        sizing.pop("refused", None)
        # every block measured and recorded, and none of it judged
        every = sorted(
            (_block_reading(r) for r in results), key=lambda e: e["block"][0]
        )
        sizing.update(
            every_block=every,
            over_every_block=_over_every_block(every, plan["row_bytes"]),
        )
        report = {
            **{k: v for k, v in self.describe(request).items() if k != "text"},
            "block_size": sizing,
            "failed_opens": sum(r["failed_opens"] for r in results),
            "max_worker_peak_gb": max(r["peak_gb"] for r in results),
            "rows_pooled": sum(r["rows"] for r in results),
        }
        if request.regroup is not None:
            # (leaf, lead) of each group whose every row in a leaf had a
            # denominator summing to zero, for the regroup's own record
            report["zero_denominator"] = sorted(
                pair for r in results for pair in r.get("zero_denominator", ())
            )
        if request.whole_spans:
            report["partial_windows"] = partial_record(
                r["partial_windows"]
                for r in sorted(results, key=lambda r: r["block"][0])
            )
        return stats[request.columns], report


def _threads_line(n_workers: int) -> str:
    """What the dry run says of the threads each worker's readers take."""
    record = reader_threads(n_workers)
    return (
        f"  Arrow's readers take {record['threads']} "
        f"{'thread' if record['threads'] == 1 else 'threads'} in each of "
        f"{n_workers} {'worker' if n_workers == 1 else 'workers'}, from "
        f"{record['from']}."
    )


def _block_size_record(request: ReduceRequest, plan: dict, first: dict) -> dict:
    """The manifest's account of how the blocks were sized, the estimate
    and the measurement of the first block side by side, and whether the
    run is refused for it. Without a measurement the run is not judged,
    and off Linux the measurement is recorded and not judged."""
    rows, growth = first["rows"], first["resident_growth_bytes"]
    unavailable = first["measure_unavailable"]
    measured = growth / rows if rows and growth is not None else None
    not_judged_here = _not_judged_here()
    judged = (
        plan["by"] == "estimate"
        and unavailable is None
        and measured is not None
        and rows >= JUDGED_ROWS
        and not_judged_here is None
    )
    return {
        "by": plan["by"],
        "targets_per_block": (
            plan["groups_in_largest_block"] * request.footer["targets_per_group"]
            if plan["by"] == "declared"
            else None
        ),
        "estimate_bytes_per_row": plan["row_bytes"],
        "measured_bytes_per_row": measured,
        "measured_rows": rows,
        "measured_growth_bytes": growth,
        # Under fork a worker counts the pages it shares with the process
        # that started it as its own, so its peaks overstate what it alone
        # holds. That errs on the side of the budget, and the growth, the
        # difference of two peaks that both count them, is exact.
        "worker_setup_peak_bytes": first["worker_setup_peak_bytes"],
        "peak_after_block_bytes": first["peak_after_block_bytes"],
        "measured_block": list(first["block"]),
        "start_method": first["start_method"],
        # what the measurement holds for, since the memory a block takes
        # follows the threads its readers decode with
        "threads": first["threads"],
        "measure": (
            f"the growth of the peak resident memory of the worker that built "
            f"the first block, read as {resident.reading() or 'nothing'} on "
            f"{sys.platform}, from the peak once it had set itself up and "
            f"before it read the block, to the end of the block. Under fork "
            f"both peaks count the pages the worker shares with the process "
            f"that started it, so they overstate what it alone holds, and the "
            f"growth is unaffected"
        ),
        "unavailable": unavailable,
        "judged": judged,
        "not_judged_here": not_judged_here,
        "judged_from_rows": JUDGED_ROWS,
        "refused_above": REFUSED_ABOVE,
        "refused": judged and measured > REFUSED_ABOVE * plan["row_bytes"],
    }


def _too_heavy(request: ReduceRequest, plan: dict, sizing: dict) -> str:
    """The refusal of a run whose first block took more than
    `REFUSED_ABOVE` times the estimate, with the largest declared block
    that fits at the measured size."""
    per_group = request.footer["targets_per_group"]
    first, stop = sizing["measured_block"]
    targets = (stop - first) * per_group
    per_target = sizing["measured_growth_bytes"] / targets
    fits = int(plan["per_worker_gb"] * 1e9 // per_target) // per_group * per_group
    way_out = (
        f"At the measured size a block of {fits} targets fits a worker."
        if fits
        else f"At the measured size not one row group of {per_group} targets "
        f"fits a worker, so memory_gb has to be raised."
    )
    return (
        f"reduce: the first block, row groups {first} to {stop - 1}, took "
        f"{sizing['measured_bytes_per_row']:.0f} bytes a kept row over "
        f"{sizing['measured_rows']:,} rows, more than {REFUSED_ABOVE} times "
        f"the {sizing['estimate_bytes_per_row']} bytes a row the blocks were "
        f"sized at, so a block can take more than a worker's "
        f"{plan['per_worker_gb']:.3g} GB. No statistics were written. The "
        f"measure is the growth of the worker's peak resident memory over "
        f"the block. Declare the size of a block in "
        f"[reduce.pandas] targets_per_block, in place of memory_gb. "
        f"{way_out}"
    )


def _run_blocks(request: ReduceRequest, blocks, n_workers: int, judge) -> list[dict]:
    """Every block's result, in any order. The first block is built
    alone and measured, and handed to ``judge``, which may raise, before
    any other is. The first block that fails stops the run, and a
    worker that dies raises `WorkerDied`."""
    # A process pool executor, because a `multiprocessing.Pool` would
    # wait for ever for a worker that died.
    if not blocks:
        return []
    first, rest = blocks[0], blocks[1:]
    if n_workers == 1:
        _init_worker(request, own_process=False, readers=1)
        results = [_measured_block(first)]
        results[0]["start_method"] = None
        judge(results[0])
        _log_block(results, len(blocks))
        for block in rest:
            results.append(_read_block(block))
            _log_block(results, len(blocks))
        return results
    results = []
    # the platform's own, fork on Linux, named so the manifest can say it
    context = multiprocessing.get_context()
    executor = ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=context,
        initializer=_init_worker,
        initargs=(request, True, n_workers),
    )
    try:
        results.append(
            _collect(executor.submit(_measured_block, first), first, executor)
        )
        results[0]["start_method"] = _start_method(context)
        judge(results[0])
        _log_block(results, len(blocks))
        futures = {executor.submit(_read_block, block): block for block in rest}
        for future in as_completed(futures):
            results.append(_collect(future, futures[future], executor))
            _log_block(results, len(blocks))
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    return results


def _collect(future, block, executor) -> dict:
    """The result of a block's future. Raises `WorkerDied` if a worker
    died, saying how the workers ended, which is not always memory."""
    first, stop = block
    try:
        return future.result()
    except BrokenProcessPool:
        ended, killed = shut_down_broken(executor)
        memory = (
            " Raise [reduce.pandas] memory_gb only if the node has it. "
            "Otherwise lower it, which makes the blocks smaller."
            if killed
            else ""
        )
        # Every block not back fails at once, so this one was not
        # necessarily the dead worker's.
        raise WorkerDied(
            f"reduce: a worker died with row groups {first} to {stop - 1} "
            f"among the blocks not back, {ended}. No statistics were "
            f"written.{memory}"
        ) from None


def _measured_block(block: tuple[int, int]) -> dict:
    """`_read_block`, with the growth of the process's peak resident
    memory over the block under 'resident_growth_bytes', or None and the
    reason under 'measure_unavailable'. The growth is taken from the peak
    once the worker has set itself up and before it reads the block, so
    what the worker holds for every block, its imports and its target
    table, is outside it."""
    result = _read_block(block)
    result["threads"] = _STATE["threads"]
    setup = result["reading"]["peak_before_bytes"]
    peak = result["reading"]["peak_after_bytes"]
    growth, unavailable = _growth(setup, peak, _STATE["own_process"])
    result.update(
        worker_setup_peak_bytes=setup,
        peak_after_block_bytes=peak,
        resident_growth_bytes=growth,
        measure_unavailable=unavailable,
    )
    return result


def _read_block(block: tuple[int, int]) -> dict:
    """`_reduce_block`, with the process's peak resident memory before and
    after the block and its resident memory before it under 'reading'."""
    # One reading, so the resident memory is of the moment of the peak and
    # not above it. Read one after the other, the resident memory of a
    # process at its peak came out above the peak read before it,
    # and a block that added nothing was taken to have grown by zero.
    peak_before, resident_before = _readings()
    result = _reduce_block(block)
    peak_after = _peak_resident_bytes()
    _STATE["blocks_read"] = _STATE.get("blocks_read", 0) + 1
    result["reading"] = {
        "peak_before_bytes": peak_before,
        "resident_before_bytes": resident_before,
        "peak_after_bytes": peak_after,
        "nth_in_process": _STATE["blocks_read"],
        "own_process": _STATE["own_process"],
    }
    return result


def _block_reading(result: dict) -> dict:
    """A block's entry in the manifest, with what the block itself grew
    the resident memory by, or None and why. Only a worker's first block
    has a growth. A later one reuses what its worker freed and still
    holds, and a block run in the process that planned the run reuses
    what the planning freed. The growth is read off the peak after the
    block, and only a block whose peak rose above both the peak and the
    resident memory before it has one, so it is never zero. It is taken
    from the resident memory before the block where that is read, and
    elsewhere from the peak once the worker had set itself up."""
    reading, rows = result["reading"], result["rows"]
    before = reading["peak_before_bytes"]
    resident_before = reading["resident_before_bytes"]
    after = reading["peak_after_bytes"]
    growth = base = unavailable = None
    if not rows:
        unavailable = "the block kept no rows"
    elif before is None or after is None:
        unavailable = resident.why_not_read()
    elif not reading["own_process"]:
        unavailable = _SHARED_PEAK
    elif reading["nth_in_process"] > 1:
        unavailable = _LATER_BLOCK
    elif after <= before or (resident_before is not None and after <= resident_before):
        # a growth is read only above both readings before the block, so
        # it is never zero
        unavailable = _FLAT_PEAK
    elif resident_before is not None:
        growth, base = after - resident_before, "the resident memory before it"
    else:
        growth, base = after - before, "the peak once the worker had set itself up"
    return {
        "block": list(result["block"]),
        "rows": rows,
        "pid": result.get("pid"),
        "nth_in_process": reading["nth_in_process"],
        "peak_before_bytes": before,
        "resident_before_bytes": resident_before,
        "peak_after_bytes": after,
        "growth_bytes": growth,
        "bytes_per_row": growth / rows if growth is not None else None,
        "growth_from": base,
        "unavailable": unavailable,
    }


def _over_every_block(entries: list[dict], estimate: float) -> dict:
    """What the measured blocks of a run say beside the estimate, which
    are each worker's first block, so the spread is between workers. The
    heaviest of all the blocks is not known, since it may be a block that
    could not be measured, so ``first_over_heaviest_measured`` is the
    run's first block over the heaviest measured one and not over the
    heaviest of all. With no block measured the figures are None and
    ``unavailable`` says so. None of it is judged."""
    measured = [e for e in entries if e["bytes_per_row"] is not None]
    summary = {
        "blocks": len(entries),
        "measured": len(measured),
        "unavailable": None,
        "bytes_per_row_min": None,
        "bytes_per_row_median": None,
        "bytes_per_row_max": None,
        "heaviest_measured_block": None,
        "heaviest_measured_over_estimate": None,
        "first_over_heaviest_measured": None,
    }
    if not measured:
        # nothing to divide by, so no figure is taken
        summary["unavailable"] = (
            "no block was measured, and each block's entry under every_block says why"
        )
        return summary
    per_row = sorted(e["bytes_per_row"] for e in measured)
    heaviest = max(measured, key=lambda e: e["bytes_per_row"])
    first = entries[0]["bytes_per_row"]
    summary.update(
        bytes_per_row_min=per_row[0],
        bytes_per_row_median=statistics.median(per_row),
        bytes_per_row_max=per_row[-1],
        heaviest_measured_block=heaviest["block"],
        heaviest_measured_over_estimate=per_row[-1] / estimate if estimate else None,
        first_over_heaviest_measured=(
            first / per_row[-1] if first is not None else None
        ),
    )
    return summary


def _growth(
    started: int | None, peak: int | None, own_process: bool
) -> tuple[int | None, str | None]:
    """The growth of the peak resident memory over the first block, or
    None and why it cannot be read off the peak."""
    if not own_process:
        return None, _SHARED_PEAK
    if started is None or peak is None:
        return None, resident.why_not_read()
    if peak <= started:
        return None, _FLAT_PEAK
    return peak - started, None


def _log_block(results: list[dict], n_blocks: int) -> None:
    last = results[-1]
    per_row = _block_reading(last)["bytes_per_row"]
    grew = "" if per_row is None else f", {per_row:.0f} bytes a kept row"
    print(
        f"reduce: block {len(results)}/{n_blocks}, row groups "
        f"{last['block'][0]}-{last['block'][1] - 1}, {last['rows']:,} rows, "
        f"worker peak {last['peak_gb']:.2f}G{grew}",
        flush=True,
    )


_STATE: dict = {}


def _init_worker(
    request: ReduceRequest, own_process: bool = True, readers: int = 1
) -> None:
    """Load what every block needs, and set the threads Arrow's readers
    take to this worker's share of the allotted CPUs, one of ``readers``
    processes that read at once. ``own_process`` is False where the
    blocks run in the process that planned the run, whose peak resident
    memory is not the worker's own."""
    # a forked worker starts with the state of the process it came from,
    # and a spawned one with the pools of the environment that launched it
    _STATE.update(
        own_process=own_process,
        blocks_read=0,
        threads=pin_reader_threads(readers),
    )
    targets = leaf_format.TargetTable.read(
        Path(request.leaves_root) / request.targets_file
    )
    if targets.digest != request.footer["target_digest"]:
        raise ValueError(
            f"the target table {request.targets_file} is not the one the "
            f"leaves were written with"
        )
    _STATE.update(request=request, targets=targets)


def _peak_gb() -> float:
    peak = _peak_resident_bytes()
    return float("nan") if peak is None else peak / 1e9


def _group(frame: pd.DataFrame, time_col: str, value_col: str) -> list[str]:
    """The columns that say which group of a leaf a row is in: all but
    the time, the value and the share."""
    return [c for c in frame.columns if c not in (time_col, value_col, SHARE_COLUMN)]


def _share(frame: pd.DataFrame) -> list[str]:
    """The share's column, last, if ``frame`` holds it."""
    return [SHARE_COLUMN] if SHARE_COLUMN in frame.columns else []


def _leaf_rows(
    request: ReduceRequest, leaf, frame: pd.DataFrame, partial: dict
) -> pd.DataFrame | None:
    """One leaf's rows of a block reduced to its window means, under the
    labels the request gives its windows, a group in ``partial`` with no
    value in the window it covers in part. None if no window of the leaf
    has a row here."""
    times = frame[request.time_col]
    # one call for the distinct spans that have rows in this slice
    spans: dict[tuple[float, float], list[str]] = {}
    for label, start, end in leaf.windows:
        spans.setdefault((start, end), []).append(label)
    present = [span for span in spans if times.between(span[0], span[1]).any()]
    if not present:
        return None
    reduced = over_whole_windows(
        window_means,
        frame,
        partial,
        present,
        time_col=request.time_col,
        value_col=request.value_col,
        summation=request.summation,
    )
    named = {_window_label(*span): spans[span] for span in present}
    if any(labels != [made] for made, labels in named.items()):
        pieces = []
        for label, start, end in leaf.windows:
            if (start, end) not in present:
                continue
            piece = reduced[reduced["window"] == _window_label(start, end)]
            pieces.append(piece.assign(window=label))
        reduced = pd.concat(pieces, ignore_index=True)
    return reduced


def _leaf_years(
    request: ReduceRequest, leaf, frame: pd.DataFrame, partial: dict
) -> pd.DataFrame | None:
    """One leaf's rows of a block that lie inside its windows, each
    with its time value and under the label the request gives its
    window, a group in ``partial`` with no value in the window it
    covers in part. A row inside two windows comes back twice. None if
    no window of the leaf has a row here."""
    time_col, value_col = request.time_col, request.value_col
    times = frame[time_col]
    labels = list(request.window_labels)
    pieces = []
    for label, start, end in leaf.windows:
        inside = times.between(start, end).to_numpy()
        if not inside.any():
            continue
        piece = _blanked(frame, partial.get((start, end)), value_col)[inside]
        # one code a row, as for the levels
        piece.insert(
            len(piece.columns),
            "window",
            pd.Categorical.from_codes(
                np.full(len(piece), labels.index(label), dtype=np.int32),
                categories=labels,
            ),
        )
        pieces.append(piece)
    if not pieces:
        return None
    kept = pieces[0] if len(pieces) == 1 else pd.concat(pieces, ignore_index=True)
    group = _group(frame, time_col, value_col)
    return kept[group + ["window", time_col, value_col] + _share(frame)]


# the column of a member row that says which bin member its leaf is
_BIN = "bin_member_code"


def _by_id(request: ReduceRequest, group: dict) -> dict:
    """``group`` with the target's ordinal replaced by its id fields,
    from the target table."""
    if leaf_format.ORDINAL_COLUMN not in group:
        return group
    rest = {k: v for k, v in group.items() if k != leaf_format.ORDINAL_COLUMN}
    ids = _STATE["targets"].ids[int(group[leaf_format.ORDINAL_COLUMN])]
    return {**dict(zip(request.id_fields, ids)), **rest}


def _leaf_span(
    request: ReduceRequest, leaf, frame: pd.DataFrame, partial: dict
) -> pd.DataFrame | None:
    """One leaf's rows of a block inside its one window, with their time
    value, which stays a column of the statistics, a group in
    ``partial`` with no value in the window it covers in part. None if
    the window has no row here."""
    ((_, start, end),) = leaf.windows
    inside = frame[request.time_col].between(start, end).to_numpy()
    if not inside.any():
        return None
    frame = _blanked(frame, partial.get((start, end)), request.value_col)
    group = _group(frame, request.time_col, request.value_col)
    return frame.loc[
        inside, group + [request.time_col, request.value_col] + _share(frame)
    ]


def _with_counts(
    stats: pd.DataFrame, members: list[pd.DataFrame], request: ReduceRequest
) -> pd.DataFrame:
    """The statistics with the counts that come from ``members``, which
    holds one row for each member with a value in a window. Under
    "pooled" the count `pooled_statistics` gave is the rows
    behind a statistic and becomes 'n_sample', and 'n_members' is the
    rows of ``members`` behind it. 'n_bin_members' is the distinct bin
    members among those rows."""
    if request.time_reduction == "pooled":
        stats = stats.rename(columns={"n_members": "n_sample"})
    identity = [
        c
        for c in stats.columns
        if c
        not in (
            "statistic",
            request.value_col,
            "plain_median",
            "n_members",
            "n_sample",
            "n_models",
            SHARE_COLUMN,
        )
    ]
    grouped = _plain_labels(pd.concat(members, ignore_index=True)).groupby(
        identity, sort=False, observed=True
    )
    counts = []
    if request.time_reduction == "pooled":
        counts.append(grouped.size().rename("n_members"))
    if request.include_n_bin_members:
        counts.append(grouped[_BIN].nunique().rename("n_bin_members"))
    names = [count.name for count in counts]
    stats = stats.merge(
        pd.concat(counts, axis=1).reset_index(),
        on=identity,
        how="left",
        validate="many_to_one",
    )
    for name in names:
        stats[name] = stats[name].fillna(0).astype(np.int64)
    return stats


def _blanked(frame: pd.DataFrame, partial, value_col: str) -> pd.DataFrame:
    """``frame`` with no value in the rows ``partial`` marks, the rows of
    the groups that cover a window in part. ``frame`` itself where there
    are none."""
    if partial is None:
        return frame
    values = frame[value_col].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    values[partial.rows] = np.nan
    return frame.assign(**{value_col: values})


def _partial_named(request: ReduceRequest, leaf, partial: dict) -> tuple[int, list]:
    """How many groups of a leaf's rows cover one of its windows in part,
    window by window, and the first of them, each with its leaf, its
    window, where it is and the years it has a value in. They have no
    value in that window."""
    count, named = 0, []
    for label, start, end in leaf.windows:
        found = partial.get((start, end))
        if found is None:
            continue
        count += len(found.groups)
        for row in found.groups.head(PARTIAL_NAMED - len(named)).to_dict("records"):
            years = int(row.pop("years"))
            ordinal = row.pop(leaf_format.ORDINAL_COLUMN)
            ids = _STATE["targets"].ids[int(ordinal)]
            where = {**dict(zip(request.id_fields, ids)), **row}
            named.append(
                {
                    "leaf": "/".join(leaf.levels),
                    "window": label,
                    "at": {k: _plain(v) for k, v in where.items()},
                    "years": years,
                    "of": window_years(start, end),
                }
            )
    return count, named


def _regrouped(
    frame: pd.DataFrame,
    spec: RegroupSpec,
    *,
    value_col: str,
    summation: str,
    drop=(),
) -> tuple[pd.DataFrame, np.ndarray]:
    """One leaf's rows with its targets grouped as ``spec`` says, year by
    year, and the leads of the groups whose every row has a denominator
    summing to zero.

    A ratio's group is the sum of its numerators over the sum of its
    denominators, and a total's the sum of its values. A group has no
    value in a row where fewer of its targets have one than ``spec``
    counts on. A target with no row that year, or lacking one side of its
    ratio, has none. A row whose denominator sums to zero is left out, as
    `apply_weights` leaves it out. The groups whose leads are in
    ``drop`` are left out. With a basis in ``spec``, the share is the
    basis behind the value over the group's whole basis. Without one it
    is the smallest share of its targets, one without a value counting
    0."""
    ordinal_col = leaf_format.ORDINAL_COLUMN
    ordinals = frame[ordinal_col].to_numpy()
    lead = spec.lead_array[ordinals]
    if len(drop):
        keep = ~np.isin(lead, np.asarray(drop, dtype=np.int64))
        if not keep.all():
            frame = frame.loc[keep].reset_index(drop=True)
            ordinals, lead = ordinals[keep], lead[keep]
    parts = (value_col, SHARE_COLUMN, NUMERATOR_COLUMN, DENOMINATOR_COLUMN)
    keys = [c for c in frame.columns if c != ordinal_col and c not in parts]
    ratio = spec.kind == "ratio"
    if ratio:
        num = _float_values(frame[NUMERATOR_COLUMN])
        den = _float_values(frame[DENOMINATOR_COLUMN])
        has = ~np.isnan(num) & ~np.isnan(den)
        summed = {
            "_num": np.where(has, num, np.nan),
            "_den": np.where(has, den, np.nan),
        }
    else:
        values = _float_values(frame[value_col])
        has = ~np.isnan(values)
        summed = {"_x": values}
    share = _float_values(frame[SHARE_COLUMN])
    if spec.basis is not None:
        summed["_behind"] = np.where(
            has, spec.basis_array[ordinals] * np.nan_to_num(share, nan=0.0), 0.0
        )
    work = frame[keys].copy()
    work.insert(0, ordinal_col, lead.astype(frame[ordinal_col].dtype))
    grouped = work.groupby(
        [ordinal_col] + keys, sort=False, observed=True, dropna=False
    )
    gid = grouped.ngroup().to_numpy()
    out = grouped.size().reset_index().drop(columns=0)
    n = len(out)
    if summation == "exact":
        sums = {k: _exact_group_sums(v, gid, n)[0] for k, v in summed.items()}
    else:
        sums = (
            pd.DataFrame(summed)
            .groupby(gid, sort=True)
            .sum(min_count=1)
            .to_dict("series")
        )
        sums = {k: v.to_numpy() for k, v in sums.items()}
    with_value = np.bincount(gid, weights=has, minlength=n)
    group_lead = out[ordinal_col].to_numpy()
    whole = with_value == spec.expected_array[group_lead]
    with np.errstate(invalid="ignore", divide="ignore"):
        if ratio:
            zero = whole & (sums["_den"] == 0.0)
            out[value_col] = np.where(
                whole & ~zero, sums["_num"] / sums["_den"], np.nan
            )
        else:
            zero = np.zeros(n, dtype=bool)
            out[value_col] = np.where(whole, sums["_x"], np.nan)
        if spec.basis is not None:
            short = np.bincount(gid, weights=~has | (share != 1.0), minlength=n)
            total = spec.group_basis[group_lead]
            # a target counted as zero that holds basis leaves it short
            complete = whole & (short == 0) & (spec.uncounted_basis[group_lead] == 0)
            out[SHARE_COLUMN] = np.where(
                total == 0.0,
                np.nan,
                np.where(complete, 1.0, sums["_behind"] / total),
            )
        else:
            own = np.where(has, np.nan_to_num(share, nan=0.0), 0.0)
            smallest = pd.Series(own).groupby(gid, sort=True).min().to_numpy()
            out[SHARE_COLUMN] = np.where(whole, smallest, 0.0)
    gone = pd.Series(zero).groupby(group_lead, sort=True).all()
    if zero.any():
        out = out.loc[~zero].reset_index(drop=True)
    return out, gone.index.to_numpy()[gone.to_numpy()]


def _without_zero_denominators(table: pa.Table) -> pa.Table:
    """A ratio leaf's rows less those whose denominator sums to zero, and
    without the denominator. They are the rows the leaf held before it
    kept both sums, which have no ratio. It works on the table read, so
    no frame ever holds the denominator."""
    keep = pc.fill_null(pc.not_equal(table[DENOMINATOR_COLUMN], 0.0), True)
    if not pc.all(keep).as_py():
        table = table.filter(keep)
    return table.select([n for n in table.column_names if n != DENOMINATOR_COLUMN])


def _combined_member(
    request: ReduceRequest, leaf, first: int, stop: int, read: list[str]
) -> tuple[pd.DataFrame | None, int]:
    """One member's rows of a block, each run's leaf added with its sign,
    inside the member's windows, and the failed opens. Targets left out
    of the member's combination are dropped, and a target a run counts
    as zero takes 0 in that run. None if no run has a row here. Raises
    if a run lacks a row another has, naming the run, the target and
    the time, since a window mean over fewer years is another
    quantity."""
    runs = request.combine
    dropped = np.fromiter(set(request.combine_drop) | set(leaf.drop), dtype=np.int64)
    frames, failed_opens = [], 0
    for part in leaf.parts:
        run = runs[part.run]
        table, failed = leaf_format.read_groups(
            Path(run.root) / part.file,
            first,
            stop,
            expect={
                **run.footer,
                "rows": part.rows,
                "levels": dict(zip(request.level_names, leaf.levels)),
            },
            columns=read,
        )
        failed_opens += failed
        if request.has_parts:
            table = _without_zero_denominators(table)
        frame = table.to_pandas()
        times = frame[request.time_col]
        inside = np.zeros(len(frame), dtype=bool)
        for _, start, end in leaf.windows:
            inside |= times.between(start, end).to_numpy()
        kept = inside & ~np.isin(frame[leaf_format.ORDINAL_COLUMN].to_numpy(), dropped)
        frames.append(frame[kept].reset_index(drop=True))
    # a ratio's denominator is read only to drop its zero rows
    read = [c for c in read if c != DENOMINATOR_COLUMN]
    keys = [c for c in read if c not in (request.value_col, SHARE_COLUMN)]
    present = pd.concat([f[keys] for f in frames], ignore_index=True).drop_duplicates()
    if present.empty:
        return None, failed_opens
    for i, part in enumerate(leaf.parts):
        run = runs[part.run]
        lacking = present.merge(frames[i][keys], on=keys, how="left", indicator=True)
        lacking = lacking[lacking["_merge"] == "left_only"].drop(columns="_merge")
        if lacking.empty:
            continue
        zero = np.fromiter(set(run.zero) | set(part.zero), dtype=np.int64)
        counted = np.isin(lacking[leaf_format.ORDINAL_COLUMN].to_numpy(), zero)
        if not counted.all():
            row = lacking[~counted].iloc[0].to_dict()
            ordinal = int(row.pop(leaf_format.ORDINAL_COLUMN))
            time = row.pop(request.time_col)
            target = dict(zip(request.id_fields, _STATE["targets"].ids[ordinal]))
            at = f" at {row}" if row else ""
            raise ValueError(
                f"input {run.name!r} has no row for target {target}{at} in "
                f"{time.item() if hasattr(time, 'item') else time} in member "
                f"{'/'.join(leaf.levels)}, and its leaves manifest does not "
                f"leave the target out. A window mean over fewer years is "
                f"another quantity, so the runs have to hold the same rows "
                f"inside the windows."
            )
        # An extensive run with no weight in a target holds none of it.
        # Its share is no share, so the combination takes the others'.
        filled = lacking.assign(**{request.value_col: 0.0})
        if SHARE_COLUMN in read:
            filled[SHARE_COLUMN] = np.nan
        filled = filled[read]
        frames[i] = pd.concat([frames[i], filled], ignore_index=True)
    combined = combine_frames(
        frames,
        signs=[runs[part.run].sign for part in leaf.parts],
        value_col=request.value_col,
        summation=request.summation,
        names=[f"input {runs[part.run].name!r}" for part in leaf.parts],
    )
    return combined, failed_opens


def _plain_labels(frame: pd.DataFrame) -> pd.DataFrame:
    for name in frame.columns:
        if isinstance(frame[name].dtype, pd.CategoricalDtype):
            frame[name] = frame[name].astype(str)
    return frame


def _reduce_block(block: tuple[int, int]) -> dict:
    """The statistics of one block of targets, as `_pool_block` gives
    them. A refusal names a target by its id fields."""
    try:
        return _pool_block(block)
    except GroupError as error:
        # the frames name a target by its ordinal, the reader by its id
        raise error.naming(_by_id(_STATE["request"], error.group)) from None


def _pool_block(block: tuple[int, int]) -> dict:
    request: ReduceRequest = _STATE["request"]
    first, stop = block
    root = Path(request.leaves_root)
    regroup = request.regroup
    read = [leaf_format.ORDINAL_COLUMN] + [
        c["name"]
        for c in request.schema
        if c["name"] not in request.leaf_id_fields
        and c["name"] not in (leaf_format.ORDINAL_COLUMN, NUMERATOR_COLUMN)
        and c["name"] != DENOMINATOR_COLUMN
    ]
    if request.has_parts:
        # a regroup sums both sides, and a reduce needs the denominator
        # only to drop the rows where it sums to zero
        read += [NUMERATOR_COLUMN] if regroup is not None else []
        read.append(DENOMINATOR_COLUMN)
    level_values = [
        list(dict.fromkeys(leaf.levels[i] for leaf in request.leaves))
        for i in range(len(request.level_names))
    ]
    weighted = request.weighted
    pooled = request.time_reduction == "pooled"
    per_year = request.time_reduction == "per_year"
    count_bins = request.include_n_bin_members
    count_members = (pooled and request.include_n_members) or count_bins
    bins = list(dict.fromkeys(leaf.bin_member for leaf in request.leaves))
    frames, members, failed_opens = [], [], 0
    zero_denominator = []
    partial_count, partial_first = 0, []
    for index, leaf in enumerate(request.leaves):
        if leaf.parts is None:
            table, failed = leaf_format.read_groups(
                root / leaf.file,
                first,
                stop,
                expect={
                    **request.footer,
                    "rows": leaf.rows,
                    "levels": dict(zip(request.level_names, leaf.levels)),
                },
                columns=read,
            )
            failed_opens += failed
            if request.has_parts and regroup is None:
                table = _without_zero_denominators(table)
            if table.num_rows == 0:
                # nothing to turn into a frame
                continue
            frame = table.to_pandas()
            if regroup is not None:
                frame, gone = _regrouped(
                    frame,
                    regroup,
                    value_col=request.value_col,
                    summation=request.summation,
                    drop=leaf.drop,
                )
                # a block holds every row of its groups, so a group none
                # of whose rows is left here has none in the leaf
                zero_denominator += [(index, int(lead)) for lead in gone]
                if frame.empty:
                    continue
        else:
            frame, failed = _combined_member(request, leaf, first, stop, read)
            failed_opens += failed
            if frame is None:
                continue
        partial = {}
        if request.whole_spans:
            partial = partial_windows(
                frame,
                time_col=request.time_col,
                value_col=request.value_col,
                windows=[(start, end) for _, start, end in leaf.windows],
            )
            if partial:
                count, named = _partial_named(request, leaf, partial)
                partial_count += count
                partial_first += named[: PARTIAL_NAMED - len(partial_first)]
        if per_year:
            reduced = _leaf_span(request, leaf, frame, partial)
        else:
            reduced = (_leaf_years if pooled else _leaf_rows)(
                request, leaf, frame, partial
            )
        if reduced is None:
            continue
        pieces = [reduced]
        if count_members:
            # A leaf's rows are members of their own, since every level
            # is either pooled or kept. So the members are counted leaf
            # by leaf, from far fewer rows than the block pools, and they
            # are the members the statistics are taken over.
            behind = _behind(
                _float_values(reduced[request.value_col]),
                leaf.model_weight if weighted else None,
            )
            with_value = reduced.loc[
                behind,
                [
                    c
                    for c in reduced.columns
                    if c not in (request.time_col, request.value_col, SHARE_COLUMN)
                ],
            ]
            # a window mean is one row a member already
            pieces.append(with_value.drop_duplicates() if pooled else with_value.copy())
        for piece in pieces:
            at = list(piece.columns).index(request.time_col if per_year else "window")
            for i, name in enumerate(request.level_names):
                # one code a row and the leaf's value once, not a string
                # a row
                piece.insert(
                    at + i,
                    name,
                    pd.Categorical.from_codes(
                        np.full(
                            len(piece),
                            level_values[i].index(leaf.levels[i]),
                            dtype=np.int32,
                        ),
                        categories=level_values[i],
                    ),
                )
        if len(pieces) > 1:
            if count_bins:
                pieces[1].insert(
                    len(pieces[1].columns), _BIN, bins.index(leaf.bin_member)
                )
            members.append(pieces[1])
        if request.time_reduction == "window_mean":
            reduced["window"] = pd.Categorical(
                reduced["window"], categories=list(request.window_labels)
            )
        if weighted:
            reduced["model_weight"] = leaf.model_weight
        frames.append(reduced)

    rows = sum(len(f) for f in frames)
    if not frames:
        # `pooled_statistics` is not asked about nothing
        return {
            "block": block,
            "stats": pd.DataFrame(),
            "rows": 0,
            "failed_opens": failed_opens,
            "peak_gb": round(_peak_gb(), 2),
            "zero_denominator": zero_denominator,
            "partial_windows": (partial_count, partial_first),
        }
    combined = pd.concat(frames, ignore_index=True)
    del frames
    with warnings.catch_warnings():
        # the parent says it once
        warnings.simplefilter("ignore", UnweightedModelWeightsWarning)
        stats = pooled_statistics(
            combined,
            sample_dims=list(request.sample_dims)
            + ([request.time_col] if pooled else []),
            value_col=request.value_col,
            quantiles=list(request.quantiles),
            include_mean=request.include_mean,
            weight_col="model_weight" if weighted else None,
            include_n_members=request.include_n_members,
            model_dims=list(request.model_dims) if request.include_n_members else None,
            quantile_method=request.quantile_method,
            summation=request.summation,
        )
    del combined
    stats = _plain_labels(stats)
    if count_members:
        stats = _with_counts(stats, members, request)
    # the ids go on last, one lookup a statistics row
    per_group = request.footer["targets_per_group"]
    block_ids = _STATE["targets"].ids[first * per_group : stop * per_group]
    ordinals = stats.pop(leaf_format.ORDINAL_COLUMN).to_numpy() - first * per_group
    id_types = _STATE["targets"].id_types
    for i, field in enumerate(request.id_fields):
        # in the type the weights artifact gave the field
        kind = object if id_types[i] == "string" else np.dtype(id_types[i])
        ids = np.array([row[i] for row in block_ids], dtype=kind)
        stats.insert(i, field, ids[ordinals])
    return {
        "block": block,
        "stats": stats,
        "rows": rows,
        "failed_opens": failed_opens,
        "peak_gb": round(_peak_gb(), 2),
        "pid": os.getpid(),
        "zero_denominator": zero_denominator,
        "partial_windows": (partial_count, partial_first),
    }
