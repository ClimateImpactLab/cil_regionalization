"""How the pandas backend sizes its blocks, without leaves."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from cil_regionalization.apply import SHARE_COLUMN
from cil_regionalization.leaves import ORDINAL_COLUMN
from cil_regionalization.reduce.base import (
    LeafRequest,
    PandasReduceOptions,
    ReduceRequest,
    RegroupSpec,
)
from cil_regionalization.apply import DENOMINATOR_COLUMN, NUMERATOR_COLUMN
from cil_regionalization.reduce.pandas_blocks import (
    BYTES_PER_DIMENSION,
    BYTES_PER_ROW,
    PandasBlocks,
    bytes_per_row,
    fixed_blocks,
)


def _request(
    rows_per_group, *, leaves=(), regroup=None, targets_per_group=128, parts=False
):
    """A real request, so a plan that reads another of its fields finds
    it. Its leaves are of the current format with no dimension of their
    own, and none is listed unless given. With ``parts`` they are a
    ratio's, with its numerator and denominator."""
    return ReduceRequest(
        leaves_root="",
        leaves=leaves,
        footer={"targets_per_group": targets_per_group},
        targets_file="",
        rows_per_group=tuple(rows_per_group),
        schema=tuple(
            {"name": name}
            for name in (ORDINAL_COLUMN, "year", "value", SHARE_COLUMN)
            + ((NUMERATOR_COLUMN, DENOMINATOR_COLUMN) if parts else ())
        ),
        id_fields=(),
        level_names=(),
        time_col="year",
        value_col="value",
        window_labels=(),
        sample_dims=(),
        quantiles=(),
        quantile_method="linear",
        summation="fast",
        time_reduction="window_mean",
        regroup=regroup,
    )


class TestDeclaredBlocks:
    def test_runs_of_whole_row_groups_from_the_first_that_holds_rows(self):
        assert fixed_blocks([0, 0, 5, 5, 0, 5, 5], 2) == [(2, 4), (4, 6), (6, 7)]
        assert fixed_blocks([0, 0], 2) == []

    def test_a_declared_size_is_a_whole_number_of_row_groups(self):
        plan = PandasBlocks(PandasReduceOptions(targets_per_block=256))._plan(
            _request([10, 10, 10])
        )
        assert plan["by"] == "declared" and plan["blocks"] == [(0, 2), (2, 3)]
        with pytest.raises(
            ValueError,
            match="targets_per_block = 200 is not a whole number of the "
            "leaves' row groups, which hold 128 targets each",
        ):
            PandasBlocks(PandasReduceOptions(targets_per_block=200))._plan(
                _request([10, 10])
            )

    def test_a_budget_or_a_declared_size_is_needed(self):
        with pytest.raises(ValueError, match="or declare the size of a block"):
            PandasBlocks(PandasReduceOptions())._plan(_request([10]))


class TestRegroupBlocks:
    """Under a regroup a block holds every row of the groups in it. With
    two targets a row group, group 2 to 4 spans row groups 1 and 2, so
    no block starts at row group 2."""

    REGROUP = RegroupSpec(
        kind="extensive",
        id_fields=("iso", "adm1"),
        lead=(0, 0, 2, 2, 2, 5),
        counted=(True,) * 6,
    )

    def _request(self, rows_per_group):
        """One leaf keeping every row, each planned at `bytes_per_row`."""
        leaf = LeafRequest(
            file="leaf.parquet",
            levels=("a",),
            windows=(("2050", 2050, 2050),),
            rows=sum(rows_per_group),
            profile={"values": [2050], "rows": [sum(rows_per_group)]},
        )
        return _request(
            rows_per_group, leaves=(leaf,), regroup=self.REGROUP, targets_per_group=2
        )

    def test_a_declared_block_runs_on_to_the_end_of_its_last_group(self):
        """It went red with the blocks (0, 1), (1, 2) and (2, 3)."""
        plan = PandasBlocks(PandasReduceOptions(targets_per_block=2))._plan(
            self._request([10, 10, 10])
        )
        assert plan["blocks"] == [(0, 1), (1, 3)]

    def test_a_block_sized_from_memory_never_splits_a_group(self):
        """A budget of two row groups. It went red with (0, 2) and
        (2, 3)."""
        request = self._request([10, 10, 10])
        plan = PandasBlocks(
            PandasReduceOptions(
                memory_gb=2 * 10 * bytes_per_row(request) / 1e9, n_workers=1
            )
        )._plan(request)
        assert plan["blocks"] == [(0, 1), (1, 3)]

    def test_a_budget_under_the_row_groups_of_one_group_is_refused(self):
        request = self._request([10, 10, 10])
        with pytest.raises(ValueError, match="splits no group of targets needs"):
            PandasBlocks(
                PandasReduceOptions(
                    memory_gb=10 * bytes_per_row(request) / 1e9, n_workers=1
                )
            )._plan(request)


class TestRegroupRowBytes:
    """A regroup holds for each row it keeps, beyond what a plain reduce
    holds, a ratio's two parts as read, the sums it groups and the share
    behind them, each planned at a dimension's allowance. They went red
    with a regroup planned as a plain reduce."""

    @staticmethod
    def _spec(kind):
        return RegroupSpec(
            kind=kind, id_fields=("iso", "adm1"), lead=(0, 0), counted=(True, True)
        )

    def test_a_plain_reduce_is_planned_as_it_was(self):
        """The same for a ratio's leaves, whose two parts it reads only
        while it leaves out the rows with no denominator."""
        for parts in (False, True):
            got = bytes_per_row(_request([10], parts=parts))
            assert got == BYTES_PER_ROW + BYTES_PER_DIMENSION

    def test_a_ratio_regroup_plans_its_parts_their_sums_and_its_share(self):
        got = bytes_per_row(_request([10], parts=True, regroup=self._spec("ratio")))
        assert got == BYTES_PER_ROW + 6 * BYTES_PER_DIMENSION

    def test_a_total_regroup_plans_its_sum_and_its_share(self):
        got = bytes_per_row(_request([10], regroup=self._spec("extensive")))
        assert got == BYTES_PER_ROW + 3 * BYTES_PER_DIMENSION


class TestGrowth:
    """When the growth of a peak says something of the first block."""

    def test_a_peak_that_rose_gives_its_growth(self):
        from cil_regionalization.reduce.pandas_blocks import _growth

        assert _growth(10**9, 10**9 + 5, own_process=True) == (5, None)

    def test_a_peak_that_did_not_rise_gives_no_measure(self):
        """As when the block fits in memory the worker already held. It
        went red with a growth of zero recorded."""
        from cil_regionalization.reduce.pandas_blocks import _FLAT_PEAK, _growth

        assert _growth(10**9, 10**9, own_process=True) == (None, _FLAT_PEAK)
        assert "did not rise over the block" in _FLAT_PEAK

    def test_the_process_that_planned_the_run_gives_no_measure(self):
        from cil_regionalization.reduce.pandas_blocks import _SHARED_PEAK, _growth

        assert _growth(10**9, 2 * 10**9, own_process=False) == (None, _SHARED_PEAK)

    def test_a_peak_not_read_gives_no_measure_and_says_why(self, monkeypatch):
        import sys

        from cil_regionalization.reduce.pandas_blocks import _growth

        monkeypatch.setattr(sys, "platform", "freebsd14")
        assert _growth(None, None, own_process=True) == (
            None,
            "the peak resident memory of a process is not read on freebsd14",
        )

    def test_the_growth_leaves_out_what_the_worker_set_up(self, monkeypatch):
        """The setup raises the peak by 100 and the block by 10, and the
        growth is the block's. It went red with the peak taken as the
        worker started, which gave 110."""
        from cil_regionalization.reduce import pandas_blocks

        peak = [1_000]

        def read(path):
            peak[0] += 100
            return SimpleNamespace(digest="d")

        def block(rows):
            peak[0] += 10
            return {"block": rows, "rows": 1}

        monkeypatch.setattr(pandas_blocks, "_STATE", {})
        monkeypatch.setattr(pandas_blocks, "_peak_resident_bytes", lambda: peak[0])
        monkeypatch.setattr(pandas_blocks, "_readings", lambda: (peak[0], None))
        monkeypatch.setattr(pandas_blocks, "_reduce_block", block)
        monkeypatch.setattr(
            pandas_blocks.leaf_format.TargetTable, "read", staticmethod(read)
        )
        pandas_blocks._init_worker(
            SimpleNamespace(
                leaves_root="/", targets_file="t", footer={"target_digest": "d"}
            )
        )
        got = pandas_blocks._measured_block((0, 1))
        assert got["worker_setup_peak_bytes"] == 1_100
        assert got["resident_growth_bytes"] == 10


def _result(rows=100, before=1000, resident=None, after=1600, nth=1, own=True):
    return {
        "block": (4, 5),
        "rows": rows,
        "pid": 7,
        "reading": {
            "peak_before_bytes": before,
            "resident_before_bytes": resident,
            "peak_after_bytes": after,
            "nth_in_process": nth,
            "own_process": own,
        },
    }


class TestEveryBlock:
    """What `_block_reading` records of each block, none of it judged."""

    def test_a_block_that_raised_the_peak_grew_from_the_resident_memory(self):
        """A worker's first block, from the resident memory before it and
        not from the peak. It went red with the growth taken from that
        peak, 600 here."""
        from cil_regionalization.reduce.pandas_blocks import _block_reading

        got = _block_reading(_result(resident=400))
        assert got["growth_bytes"] == 1200 and got["bytes_per_row"] == 12
        assert got["growth_from"] == "the resident memory before it"
        assert got["unavailable"] is None and got["block"] == [4, 5]

    def test_a_block_that_rose_above_the_peak_but_not_the_resident_has_none(self):
        """The floors failure: the block ran in a process at its peak, its
        resident memory read after the peak came out above it, and
        the block added nothing, so the peak after equalled the resident
        memory before. It went red with that counted as a growth of
        zero."""
        from cil_regionalization.reduce.pandas_blocks import _FLAT_PEAK, _block_reading

        got = _block_reading(
            _result(before=1000 * 1024, resident=1001 * 1024, after=1001 * 1024)
        )
        assert got["growth_bytes"] is None and got["bytes_per_row"] is None
        assert got["unavailable"] == _FLAT_PEAK

    def test_a_block_that_did_not_raise_the_peak_has_no_growth(self):
        from cil_regionalization.reduce.pandas_blocks import _FLAT_PEAK, _block_reading

        got = _block_reading(_result(resident=400, after=1000))
        assert got["growth_bytes"] is None and got["unavailable"] == _FLAT_PEAK

    def test_without_the_resident_memory_from_the_setup_peak(self):
        """As on macOS, a worker's first block from the peak once the
        worker had set itself up."""
        from cil_regionalization.reduce.pandas_blocks import _block_reading

        first = _block_reading(_result(nth=1))
        assert first["growth_bytes"] == 600
        assert first["growth_from"] == "the peak once the worker had set itself up"

    @pytest.mark.parametrize("resident", [None, 400])
    def test_a_later_block_in_a_worker_is_recorded_with_the_reason(self, resident):
        """Even when its peak rose. It reuses what its worker freed and
        still holds, so its growth is not its footprint. It went red with
        a later block that raised its worker's peak counted as measured."""
        from cil_regionalization.reduce.pandas_blocks import (
            _LATER_BLOCK,
            _block_reading,
        )

        later = _block_reading(_result(nth=2, resident=resident))
        assert later["growth_bytes"] is None and later["bytes_per_row"] is None
        assert (
            later["unavailable"]
            == _LATER_BLOCK
            == (
                "a later block reuses memory its worker already holds, so its growth "
                "is what it needed beyond an earlier block and not its own footprint"
            )
        )

    def test_a_block_run_where_the_run_was_planned_is_not_measured(self):
        """It reuses what the planning freed. It went red with such a block
        measured from the resident memory before it."""
        from cil_regionalization.reduce.pandas_blocks import (
            _SHARED_PEAK,
            _block_reading,
        )

        got = _block_reading(_result(nth=1, own=False, resident=400))
        assert got["growth_bytes"] is None and got["unavailable"] == _SHARED_PEAK

    def test_a_block_without_rows_or_without_a_reading_has_no_growth(self):
        from cil_regionalization.reduce.pandas_blocks import _block_reading

        assert _block_reading(_result(rows=0))["unavailable"] == (
            "the block kept no rows"
        )
        assert _block_reading(_result(before=None))["growth_bytes"] is None

    def test_the_summary_of_every_block(self):
        """Over the measured blocks only, the first being the one that
        starts the run. The median is not the mean here."""
        from cil_regionalization.reduce.pandas_blocks import _over_every_block

        entries = [
            {"block": [0, 1], "bytes_per_row": 100.0},
            {"block": [1, 2], "bytes_per_row": None},
            {"block": [2, 3], "bytes_per_row": 400.0},
            {"block": [3, 4], "bytes_per_row": 200.0},
        ]
        assert _over_every_block(entries, 250) == {
            "blocks": 4,
            "measured": 3,
            "unavailable": None,
            "bytes_per_row_min": 100.0,
            "bytes_per_row_median": 200.0,
            "bytes_per_row_max": 400.0,
            "heaviest_measured_block": [2, 3],
            "heaviest_measured_over_estimate": 1.6,
            "first_over_heaviest_measured": 0.25,
        }

    def test_a_summary_with_nothing_measured_says_so(self):
        """Every figure None and the reason given. It went red with the
        summary returned without the reason."""
        from cil_regionalization.reduce.pandas_blocks import _over_every_block

        got = _over_every_block([{"block": [0, 1], "bytes_per_row": None}], 250)
        assert got["blocks"] == 1 and got["measured"] == 0
        assert got["unavailable"] == (
            "no block was measured, and each block's entry under every_block says why"
        )
        figures = {
            k: v
            for k, v in got.items()
            if k not in ("blocks", "measured", "unavailable")
        }
        assert figures and set(figures.values()) == {None}


class TestJudged:
    """What `_block_size_record` makes of a first block, judged as on
    Linux, the one platform where it is judged."""

    PLAN = {"by": "estimate", "row_bytes": 280, "groups_in_largest_block": 1}

    @pytest.fixture(autouse=True)
    def _as_on_linux(self, monkeypatch):
        from cil_regionalization.reduce import pandas_blocks

        monkeypatch.setattr(pandas_blocks, "_not_judged_here", lambda: None)

    @staticmethod
    def _first(rows, growth, unavailable=None):
        return {
            "block": (0, 4),
            "rows": rows,
            "resident_growth_bytes": growth,
            "worker_setup_peak_bytes": None if growth is None else 10**9,
            "peak_after_block_bytes": None if growth is None else 10**9 + growth,
            "measure_unavailable": unavailable,
            "start_method": "fork",
            "threads": {"threads": 1},
        }

    def _record(self, first, plan=None):
        from cil_regionalization.reduce.pandas_blocks import _block_size_record

        return _block_size_record(_request([10]), plan or self.PLAN, first)

    def test_more_than_1_25_times_the_estimate_is_refused(self):
        """It went red with the tolerance at 2."""
        got = self._record(self._first(200_000, 200_000 * 351))
        assert got["judged"] and got["refused"] and got["refused_above"] == 1.25
        assert got["measured_bytes_per_row"] == 351

    @pytest.mark.parametrize("per_row", [281, 350])
    def test_up_to_1_25_times_the_estimate_is_judged_and_passes(self, per_row):
        """1.25 times the estimate of 280 is 350 exactly. It went red when
        once the estimate was refused."""
        got = self._record(self._first(200_000, 200_000 * per_row))
        assert got["judged"] and not got["refused"]

    def test_below_the_judged_rows_is_recorded_and_not_judged(self):
        got = self._record(self._first(99_999, 99_999 * 10_000))
        assert not got["judged"] and not got["refused"]
        assert got["measured_bytes_per_row"] == 10_000

    def test_without_a_measure_nothing_is_judged(self):
        got = self._record(self._first(200_000, None, unavailable="why"))
        assert got["measured_bytes_per_row"] is None and got["unavailable"] == "why"
        assert not got["judged"] and not got["refused"]

    def test_a_declared_size_is_never_judged(self):
        plan = {**self.PLAN, "by": "declared"}
        got = self._record(self._first(200_000, 200_000 * 10_000), plan)
        assert got["by"] == "declared" and not got["judged"]
        assert got["targets_per_block"] == 128

    def test_the_refusal_names_a_block_that_fits(self):
        from cil_regionalization.reduce.pandas_blocks import _too_heavy

        sizing = self._record(self._first(200_000, 200_000 * 600))
        # 4 row groups of 128 targets took 120 MB, so a target 234,375
        # bytes, and a worker of 1 GB holds 4,266 targets, 33 row groups
        message = _too_heavy(
            _request([10]), {**self.PLAN, "per_worker_gb": 1.0}, sizing
        )
        assert message == (
            "reduce: the first block, row groups 0 to 3, took 600 bytes a kept "
            "row over 200,000 rows, more than 1.25 times the 280 bytes a row the "
            "blocks were sized at, so a block can take more than a worker's 1 "
            "GB. No statistics were written. The measure is the growth of the "
            "worker's peak resident memory over the block. Declare the size of "
            "a block in [reduce.pandas] targets_per_block, in place of "
            "memory_gb. At the measured size a block of 4224 targets fits a "
            "worker."
        )


class TestNotJudgedHere:
    """A first block is judged on Linux alone. Off it the measurement is
    recorded and the reason given."""

    @pytest.mark.parametrize("platform", ["darwin", "win32"])
    def test_off_linux_the_reason_names_the_platform(self, monkeypatch, platform):
        from cil_regionalization.reduce.pandas_blocks import _not_judged_here

        monkeypatch.setattr(sys, "platform", platform)
        assert _not_judged_here() == (
            f"a first block is judged only on Linux, and this ran on {platform}. "
            "On macOS the same block has read several times more from one "
            "fresh worker to the next, for a cause not found, so its "
            "measurement is recorded and not judged"
        )

    def test_on_linux_there_is_no_reason(self, monkeypatch):
        from cil_regionalization.reduce.pandas_blocks import _not_judged_here

        monkeypatch.setattr(sys, "platform", "linux")
        assert _not_judged_here() is None

    def test_on_macos_a_heavy_first_block_is_recorded_and_not_judged(self, monkeypatch):
        """Large enough to judge and far above the estimate. It went red
        with the platform left out of the judgement."""
        from cil_regionalization.reduce.pandas_blocks import _block_size_record

        monkeypatch.setattr(sys, "platform", "darwin")
        first = TestJudged._first(200_000, 200_000 * 10_000)
        got = _block_size_record(_request([10]), TestJudged.PLAN, first)
        assert got["measured_bytes_per_row"] == 10_000
        assert not got["judged"] and not got["refused"]
        assert got["not_judged_here"].startswith(
            "a first block is judged only on Linux, and this ran on darwin."
        )

    def test_on_linux_the_record_has_no_reason(self, monkeypatch):
        from cil_regionalization.reduce.pandas_blocks import _block_size_record

        monkeypatch.setattr(sys, "platform", "linux")
        first = TestJudged._first(200_000, 200_000 * 10_000)
        got = _block_size_record(_request([10]), TestJudged.PLAN, first)
        assert got["judged"] and got["refused"] and got["not_judged_here"] is None

    @pytest.mark.parametrize(
        "platform, ending",
        [
            ("linux", "the run is refused if it takes more than 1.25 times that."),
            ("darwin", "on darwin it is recorded and not judged."),
        ],
    )
    def test_the_dry_run_says_where_the_block_is_judged(
        self, monkeypatch, platform, ending
    ):
        """It went red with the refusal promised on every platform."""
        monkeypatch.setattr(sys, "platform", platform)
        text = PandasBlocks(PandasReduceOptions(memory_gb=1, n_workers=1)).describe(
            _request([10])
        )["text"]
        sized = [line for line in text if "is measured in a worker of its own" in line]
        assert len(sized) == 1 and sized[0].endswith(
            "The first block is measured in a worker of its own, and " + ending
        )
