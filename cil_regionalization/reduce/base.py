"""The request for statistics, the backend interface and its config.

A request says which leaves to pool and which statistics to take. It
holds no block sizes and no engine options, which are the backend's.
"""

# A second backend adds a module, a branch in `get_backend`, a name in
# the ``kind`` of `ReduceConfig` and an options field there.

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import cached_property
from typing import Literal, Optional

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from cil_regionalization.config import _Strict

# a statistics method pair, (quantile_method, summation)
Methods = tuple[str, str]
ALL_METHODS: frozenset[Methods] = frozenset(
    (q, s) for q in ("linear", "lower_step", "inverted_cdf") for s in ("fast", "exact")
)


class PandasReduceOptions(_Strict):
    """Options of the pandas backend. ``memory_gb`` is the memory all
    its workers may hold together, which the blocks are sized from, and
    ``targets_per_block`` declares their size instead. One of the two is
    needed and neither has a default. ``n_workers`` defaults to
    ``run.n_workers``.

    Blocks are sized from a planned number of bytes for each row kept,
    and ``--dry-run`` prints them. The first block is measured, and the
    manifest records the plan and the measurement under
    ``reduce.block_size``. On Linux a first block large enough to judge
    that takes more than a quarter over its plan stops the run, with
    nothing written. On macOS it is recorded and not judged. A declared
    ``targets_per_block`` is a whole number of the leaves' row groups,
    warns, and is recorded and not judged. A budget too small for one
    row group is found after the leaves are written, and a reduce then
    takes them with a larger one. The statistics have the same bits
    whatever the number of workers."""

    memory_gb: Optional[float] = Field(default=None, gt=0)
    # A whole number of the leaves' row groups. For an expert who has
    # measured a run, and the manifest records it as declared.
    targets_per_block: Optional[int] = Field(default=None, ge=1)
    n_workers: Optional[int] = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _one_way_to_size_the_blocks(self) -> "PandasReduceOptions":
        if self.memory_gb is not None and self.targets_per_block is not None:
            raise ValueError(
                "[reduce.pandas] takes memory_gb, which the blocks are sized "
                "from, or targets_per_block, which declares their size, not "
                "both"
            )
        return self


class ReduceConfig(_Strict):
    kind: Literal["pandas"] = "pandas"
    pandas: PandasReduceOptions = Field(default_factory=PandasReduceOptions)


@dataclass(frozen=True)
class LeafPart:
    """One run's leaf of a member that several runs combine. ``run`` is
    the run's place in `ReduceRequest.combine`, and ``zero`` the target
    ordinals this leaf counts as zero beyond those its run counts as
    zero in every leaf."""

    run: int
    file: str
    rows: int
    zero: tuple[int, ...] = ()


@dataclass(frozen=True)
class CombinedRun:
    """A run whose leaves a request combines with those of others.
    ``zero`` holds the target ordinals it counts as zero in every leaf,
    targets an extensive run leaves out for "no weight"."""

    name: str
    sign: int
    root: str
    footer: dict
    zero: tuple[int, ...] = ()


@dataclass(frozen=True)
class LeafRequest:
    """One leaf to pool. ``windows`` are this leaf's own, each a label
    with the first and last time value it covers. Two leaves may give
    one label different spans, and a leaf may lack a label another has.
    ``profile`` is the rows at each value of the time column.
    ``bin_member`` is the member the leaf is counted under in
    'n_bin_members', such as its climate model and scenario, and many
    leaves share one."""

    file: str
    levels: tuple[str, ...]
    windows: tuple[tuple[str, float, float], ...]
    rows: int
    profile: dict
    model_weight: Optional[float] = None
    bin_member: Optional[tuple[str, ...]] = None
    # A member several runs combine has a leaf of each in ``parts`` and
    # no ``file`` of its own. ``drop`` holds the target ordinals left out
    # of this member's combination beyond those every member leaves out,
    # and under a regroup the ordinals of the groups left out of the leaf.
    parts: Optional[tuple[LeafPart, ...]] = None
    drop: tuple[int, ...] = ()


@dataclass(frozen=True)
class RegroupSpec:
    """How the reduce groups each leaf's targets year by year, before
    its window means, as a country is taken from its states.

    ``id_fields`` are the leaves' own, of which the request's are a
    leading run. ``lead`` gives each target's ordinal the ordinal of the
    first target of its group, which the group goes by. ``counted``
    says of each target whether it holds rows, as all do but those left
    out for no weight, which count as zero. ``basis`` gives each
    target's basis by ordinal, or is None. ``kind`` is "ratio" or
    "extensive"."""

    kind: str
    id_fields: tuple[str, ...]
    lead: tuple[int, ...]
    counted: tuple[bool, ...]
    basis: Optional[tuple[float, ...]] = None

    def __post_init__(self) -> None:
        if self.kind not in ("ratio", "extensive"):
            raise ValueError(
                f"a regroup sums a ratio's two sides or a total, and kind is "
                f"{self.kind!r}"
            )

    @cached_property
    def lead_array(self) -> np.ndarray:
        return np.asarray(self.lead, dtype=np.int64)

    @cached_property
    def expected_array(self) -> np.ndarray:
        """How many of each group's targets hold rows, at its lead."""
        counted = np.asarray(self.counted, dtype=np.float64)
        return np.bincount(
            self.lead_array, weights=counted, minlength=len(self.lead)
        ).astype(np.int64)

    @cached_property
    def basis_array(self) -> np.ndarray:
        return np.asarray(self.basis, dtype=np.float64)

    @cached_property
    def group_basis(self) -> np.ndarray:
        """Each group's whole basis at its lead, that of every target."""
        return np.bincount(
            self.lead_array, weights=self.basis_array, minlength=len(self.lead)
        )

    @cached_property
    def uncounted_basis(self) -> np.ndarray:
        """The basis of each group's targets counted as zero, at its
        lead. A group is whole only where it is zero."""
        uncounted = ~np.asarray(self.counted, dtype=bool)
        return np.bincount(
            self.lead_array,
            weights=np.where(uncounted, self.basis_array, 0.0),
            minlength=len(self.lead),
        )


@dataclass(frozen=True)
class ReduceRequest:
    """Statistics wanted from a set of leaf files.

    ``leaves`` are in the order their members are pooled in, which
    decides the last bits of a mean under the "fast" sum.
    ``quantile_method`` and ``summation`` have no default.
    ``rows_per_group`` are those of ``leaves``, summed. The statistics
    come back with the columns of `columns`.

    ``time_reduction`` is "window_mean", "pooled" or "per_year". Under
    "pooled" no window mean is taken. Every row inside a window is a
    member of the sample with its own time value, and a row inside two
    windows is in both. Under "per_year" no window mean is taken either,
    a leaf has one window, and the time value of a row inside it is
    kept as a column of the statistics.

    ``include_n_bin_members`` adds a column 'n_bin_members', the
    distinct ``bin_member`` of the leaves behind a statistic. Under
    ``whole_spans`` a group of a leaf's rows that has a value for some
    years of one of its windows and not for all of them has no value in
    that window, as a group with a value in none of its years has none,
    so the member is left out of the statistics there and the counts
    say so. The report counts such groups under 'partial_windows' and
    names the first. Without it the years a group has are used.
    """

    leaves_root: str
    leaves: tuple[LeafRequest, ...]
    footer: dict
    targets_file: str
    rows_per_group: tuple[float, ...]
    schema: tuple[dict, ...]
    id_fields: tuple[str, ...]
    level_names: tuple[str, ...]
    time_col: str
    value_col: str
    window_labels: tuple[str, ...]
    sample_dims: tuple[str, ...]
    quantiles: tuple[float, ...]
    include_mean: bool = True
    include_n_members: bool = False
    model_dims: tuple[str, ...] = ()
    quantile_method: str = field(kw_only=True)
    summation: str = field(kw_only=True)
    time_reduction: str = field(kw_only=True)
    include_n_bin_members: bool = False
    whole_spans: bool = False
    n_workers: int = 1
    # the runs whose leaves are combined per member, and the target
    # ordinals every member's combination leaves out
    combine: Optional[tuple[CombinedRun, ...]] = None
    combine_drop: tuple[int, ...] = ()
    # the targets of each leaf grouped before the window means, the ids
    # then being ``id_fields``, a leading run of the leaves' own
    regroup: Optional[RegroupSpec] = None

    @property
    def methods(self) -> Methods:
        return (self.quantile_method, self.summation)

    @property
    def weighted(self) -> bool:
        return any(leaf.model_weight is not None for leaf in self.leaves)

    @property
    def has_share(self) -> bool:
        """Whether the leaves hold 'weight_share', as every leaf of the
        current format does."""
        from cil_regionalization.apply import SHARE_COLUMN

        return any(c["name"] == SHARE_COLUMN for c in self.schema)

    @property
    def has_parts(self) -> bool:
        """Whether the leaves are a ratio's, with its numerator and
        denominator. The reduce reads the denominator only to leave out
        the rows where it sums to zero."""
        from cil_regionalization.apply import DENOMINATOR_COLUMN

        return any(c["name"] == DENOMINATOR_COLUMN for c in self.schema)

    @property
    def leaf_id_fields(self) -> tuple[str, ...]:
        """The id fields the leaves hold, the request's own unless a
        regroup groups them."""
        return self.regroup.id_fields if self.regroup is not None else self.id_fields

    @property
    def dimensions(self) -> list[str]:
        """The leaf's own columns besides the target ordinal, the ids,
        the time, the value, the share and a ratio's two sums. Those that
        are not sample dimensions stay in the statistics."""
        from cil_regionalization.leaves import ORDINAL_COLUMN, VALUE_COLUMNS

        skipped = {
            ORDINAL_COLUMN,
            self.time_col,
            self.value_col,
            *VALUE_COLUMNS,
            *self.leaf_id_fields,
        }
        return [c["name"] for c in self.schema if c["name"] not in skipped]

    @property
    def columns(self) -> list[str]:
        """The columns of the statistics frame, in order, 'weight_share'
        last where the leaves hold it."""
        kept_levels = [n for n in self.level_names if n not in self.sample_dims]
        kept_dims = [n for n in self.dimensions if n not in self.sample_dims]
        return (
            list(self.id_fields)
            + kept_dims
            + kept_levels
            + ([self.time_col] if self.time_reduction == "per_year" else ["window"])
            + ["statistic", self.value_col, "plain_median"]
            + (["n_members"] if self.include_n_members else [])
            + (
                ["n_sample"]
                if self.include_n_members and self.time_reduction == "pooled"
                else []
            )
            + (["n_models"] if self.include_n_members else [])
            + (["n_bin_members"] if self.include_n_bin_members else [])
            + (["weight_share"] if self.has_share else [])
        )


class ReduceBackend(ABC):
    """Computes the statistics of a request.

    ``supports`` holds the method pairs whose statistics the backend
    gives to the last bit. The pipeline refuses a request outside them.
    """

    kind: str
    supports: frozenset[Methods] = ALL_METHODS

    def check_options(self) -> None:
        """Raise if the options rule out every request. The pipeline
        asks before it aggregates anything."""

    @abstractmethod
    def describe(self, request: ReduceRequest) -> dict:
        """What `run` would do, without doing it. ``engine`` holds the
        versions of the packages that compute the statistics, and
        ``text`` the lines a dry run prints."""

    @abstractmethod
    def run(self, request: ReduceRequest) -> tuple[pd.DataFrame, dict]:
        """The statistics, with the columns of ``request.columns`` in
        any row order, and a report for the manifest."""


def get_backend(config: ReduceConfig) -> ReduceBackend:
    """The backend ``config.kind`` names, with its options."""
    if config.kind == "pandas":
        from cil_regionalization.reduce.pandas_blocks import PandasBlocks

        return PandasBlocks(config.pandas)
    raise ValueError(f"unknown reduce backend {config.kind!r}")
