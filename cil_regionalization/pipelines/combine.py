"""The statistics of several runs combined per draw, as the sum of each
crop's run or one tree less another.

    cilreg pipeline combine.toml [--dry-run] [--verify-leaves]

A combine config names the leaves manifests of the runs in
``[[combine.input]]``, the operation in ``[combine]``, and the
statistics, output and reduce as a pipeline config does. Each member,
the leaves of the runs with the same tree level values, is combined
target by target and year by year inside its windows, and the reduce
stage takes the statistics of the combined members block by block. No
statistics are combined, and the combination writes none of its own
leaves.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from cil_regionalization import leaves as leaf_format
from cil_regionalization.config import _Strict
from cil_regionalization.manifest import (
    STATISTICS_MANIFEST_VERSION,
    collect_package_versions,
    file_record,
)
from cil_regionalization.model_weights import read_model_weights
from cil_regionalization.roots import check_paths, check_roots, declare_config_root
from cil_regionalization.pipelines.montecarlo import (
    _PLAIN_MEDIAN_MEANING,
    PipelineOutputConfig,
    PipelineResult,
    RunConfig,
    StatsConfig,
    _check_methods_supported,
    _in_declared_order,
    _load_leaves_document,
    _log_memory,
    _model_dims,
    _read_toml,
    _refuse_short_window,
    _resolved,
    _statistics_identity,
    _verify_leaves,
    _windows,
    _target_coverage,
    _write_parquet,
    leaf_file_rows,
)
from cil_regionalization.reduce import (
    CombinedRun,
    LeafPart,
    LeafRequest,
    ReduceConfig,
    ReduceRequest,
    get_backend,
)
from cil_regionalization.stats import (
    _quantile_label,
    _warn_if_unweighted_models,
    _window_label,
)

# what an input's operation does to it, in the order the inputs are given
SIGNS = {"sum": lambda n: [1] * n, "difference": lambda n: [1, -1]}

# why the combination leaves a target out of a member, beside each run's
# own reasons
NO_WEIGHT = "no weight"
LEFT_OUT_OF_AN_INPUT = "left out of an input"
# keys a leaves manifest has and a statistics manifest does not
_LEAVES_KEYS = ("aggregation_digest", "targets", "leaves", "schema", "profiles")


class CombineInput(_Strict):
    """A run to combine, by the leaves manifest its aggregation wrote,
    never by a statistics file. ``name`` is how the records and refusals
    call it."""

    name: str = Field(min_length=1)
    leaves_manifest: str = Field(min_length=1)


class CombineTable(_Strict):
    """``op`` "sum" adds two or more extensive runs, and "difference"
    takes the second of two runs of one kind from the first. ``members``
    "same" refuses runs whose members differ, and "common" combines the
    members every run has and records the others."""

    op: Literal["sum", "difference"]
    members: Literal["same", "common"] = "same"
    input: list[CombineInput]

    @model_validator(mode="after")
    def _inputs_fit_the_op(self) -> "CombineTable":
        n = len(self.input)
        if self.op == "sum" and n < 2:
            raise ValueError(
                f"a sum takes two or more inputs, and [combine] has {n}. A "
                f"run of its own is reduced by stage 'reduce'."
            )
        if self.op == "difference" and n != 2:
            raise ValueError(
                f"a difference takes two inputs, the first less the second, "
                f"and [combine] has {n}"
            )
        for field in ("name", "leaves_manifest"):
            values = [getattr(entry, field) for entry in self.input]
            twice = sorted({v for v in values if values.count(v) > 1})
            if twice:
                raise ValueError(
                    f"[[combine.input]] names {twice} twice as its {field}"
                )
        return self


class CombinePipelineConfig(_Strict):
    """The config of a combination of runs. ``[stats]`` decides the
    statistics of the combined members, whatever the runs' own were.
    ``[stats.warming_levels]`` is refused in this version, a limitation
    and not a rule, since members windowed by their warming levels have
    no tested path through a combination.

    The runs have to share their tree levels, their target table and
    their leaf columns. A member is the leaves of the runs with the same
    level values, and pairing them so is assumed and not checked, which
    the manifest says in words. A target an extensive run leaves out for
    "no weight" counts as zero in it, and one a run leaves out for
    another reason is left out as "left out of an input". A run that
    lacks a row another has inside a window is refused. A combination
    writes its statistics and their manifest and nothing else, and the
    manifest records each input by the hash of its leaves manifest, with
    its sign and its kind. `combine` is the same arithmetic on frames."""

    combine: CombineTable
    stats: StatsConfig
    output: PipelineOutputConfig
    reduce: ReduceConfig = Field(default_factory=ReduceConfig)
    run: RunConfig = Field(default_factory=RunConfig)
    # where this machine keeps what the run reads, each a name and an
    # absolute path, and in no identity
    roots: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _paths_under_roots(self) -> "CombinePipelineConfig":
        check_roots(self.roots)
        check_paths(self.roots, self.read_paths())
        return self

    def read_paths(self) -> dict[str, Optional[str]]:
        """Every path the run reads, by the setting that names it. Each
        rooted one has to lie under a declared root."""
        return {
            **{
                f"the leaves_manifest of input {i.name!r}": i.leaves_manifest
                for i in self.combine.input
            },
            "stats.model_weights": self.stats.model_weights,
        }

    @model_validator(mode="before")
    @classmethod
    def _no_warming_levels(cls, data):
        stats = data.get("stats") if isinstance(data, dict) else None
        if isinstance(stats, dict) and stats.get("warming_levels") is not None:
            raise ValueError(
                "[stats.warming_levels] is not built for a combination, a "
                "limitation of this version. Its members would take their "
                "periods from the GMST table the combination declares, with "
                "whole windows and the members counted at each level, as "
                "stage 'reduce' takes them, and that path has no test yet. "
                "Nothing in the runs' leaves stands in the way, since they "
                "hold every year."
            )
        return data

    @model_validator(mode="after")
    def _writes_statistics_only(self) -> "CombinePipelineConfig":
        if self.output.write_leaves or self.output.write_reduced:
            raise ValueError(
                "a combination writes its statistics and nothing else, so "
                "output.write_leaves and output.write_reduced stay false"
            )
        if self.output.leaves_stem is not None:
            raise ValueError(
                "output.leaves_stem names leaves to reduce, and a combination "
                "names its runs' leaves in [[combine.input]]"
            )
        return self


def load_combine_config(path: str | Path) -> CombinePipelineConfig:
    """The validated config of a combine TOML. Each input's
    ``leaves_manifest``, ``output.dir`` and ``stats.model_weights``
    given as relative paths resolve against the config file's
    directory."""
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"combine config not found: {p}")
    return _resolve(_read_toml(p), p.parent)


def _resolve(data: dict, base: Path) -> CombinePipelineConfig:
    relative: list[str] = []
    for section, key in (("output", "dir"), ("stats", "model_weights")):
        block = data.get(section)
        if isinstance(block, dict) and isinstance(block.get(key), str):
            block[key] = _resolved(
                block[key], base, None if section == "output" else relative
            )
    combine = data.get("combine")
    inputs = combine.get("input") if isinstance(combine, dict) else None
    for entry in inputs or []:
        if isinstance(entry, dict) and isinstance(entry.get("leaves_manifest"), str):
            entry["leaves_manifest"] = _resolved(
                entry["leaves_manifest"], base, relative
            )
    declare_config_root(data, base, relative)
    return CombinePipelineConfig.model_validate(data)


@dataclass(frozen=True)
class CombinePlan:
    """What a combination would do, as the lines a dry run prints."""

    lines: tuple[str, ...]

    def summary(self) -> str:
        return "\n".join(self.lines)


@dataclass(frozen=True)
class _Run:
    name: str
    sign: int
    path: Path
    document: dict
    sha256: str

    @property
    def kind(self) -> str:
        return self.document["aggregation"]["kind"]


def pairing_statement(levels: list[str]) -> str:
    """The plain words the manifest says the pairing in."""
    named = (
        levels[0] if len(levels) == 1 else ", ".join(levels[:-1]) + f" and {levels[-1]}"
    )
    return (
        f"A member of one run is combined with the member of every other run "
        f"that has the same value at each tree level, {named}. That pairing "
        f"is asserted and not checked. Where a level indexes draws each run "
        f"made on its own, such as batches drawn from each run's own "
        f"parameters, it combines independent draws."
    )


def _read_run(entry: CombineInput, sign: int) -> _Run:
    path = Path(entry.leaves_manifest)
    if not path.exists():
        raise ValueError(f"input {entry.name!r}: {path} is not there")
    document = json.loads(path.read_text())
    absent = [key for key in _LEAVES_KEYS if key not in document]
    if absent:
        raise ValueError(
            f"input {entry.name!r}: {path} is not a leaves manifest, since it "
            f"has no {absent}. Only the leaves of a run, written with "
            f"output.write_leaves = true, can be combined, never its "
            f"statistics."
        )
    document, sha256 = _load_leaves_document(path)
    if "target_coverage" not in document:
        raise ValueError(
            f"input {entry.name!r}: {path} was written before each leaf "
            f"recorded its targets left out. Aggregate the run again."
        )
    if "measured_by_weights" not in document["target_coverage"]:
        raise ValueError(
            f"input {entry.name!r}: {path} was written before the leaves "
            f"manifest named the targets measured by their weights. Aggregate "
            f"the run again."
        )
    return _Run(entry.name, sign, path, document, sha256)


def _check_runs(cfg: CombinePipelineConfig, runs: list[_Run]) -> None:
    """Raise if the runs cannot be combined member by member, naming the
    run and what differs."""
    first = runs[0]
    for run in runs[1:]:
        for what, of in (
            ("tree levels", lambda d: d["aggregation"]["levels"]),
            ("target table", lambda d: d["targets"]["digest"]),
            ("targets a row group", lambda d: d["targets_per_group"]),
            ("columns", lambda d: d["schema"]),
        ):
            if of(run.document) != of(first.document):
                raise ValueError(
                    f"input {run.name!r} has other {what} than {first.name!r}: "
                    f"{of(run.document)!r} and {of(first.document)!r}. Members "
                    f"are combined target by target, so the runs have to share "
                    f"their levels and their target table."
                )
    if cfg.combine.op == "sum":
        for run in runs:
            if run.kind != "extensive":
                raise ValueError(
                    f"a sum adds totals, and input {run.name!r} is {run.kind}. "
                    f"A sum of rates or of ratios is not a rate of anything."
                )
    elif runs[0].kind != runs[1].kind:
        raise ValueError(
            f"input {runs[0].name!r} is {runs[0].kind} and {runs[1].name!r} "
            f"{runs[1].kind}. A difference is taken between two runs of one kind."
        )
    check_stats(cfg.stats, first.document)


def check_stats(stats: StatsConfig, document: dict) -> None:
    """Raise if ``[stats]`` names a time column the leaves of a leaves
    manifest lack, or a level their tree does not have."""
    levels = document["aggregation"]["levels"]
    columns = [c["name"] for c in document["schema"]]
    if stats.time_col not in columns:
        raise ValueError(
            f"stats.time_col {stats.time_col!r} is not a column of the leaves "
            f"(they have {columns})"
        )
    for name, values in (
        ("stats.sample_dims", stats.sample_dims),
        ("stats.model_dims", stats.model_dims or []),
        (
            "stats.model_weight_level",
            [stats.model_weight_level] if stats.model_weight_level else [],
        ),
    ):
        strangers = [v for v in values if v not in levels]
        if strangers:
            raise ValueError(f"{name} {strangers} must be tree levels {levels}")


def _members(
    cfg: CombinePipelineConfig, runs: list[_Run]
) -> tuple[list[tuple], list[list]]:
    """The members to combine, in the first run's order, and those each
    run has beyond them. Raises under "same" if the runs' members
    differ."""
    ordered = [
        [tuple(entry["leaf"]) for entry in run.document["leaves"]] for run in runs
    ]
    first = ordered[0]
    if cfg.combine.members == "same":
        of_first = set(first)
        for run, own in zip(runs[1:], ordered[1:]):
            of_run = set(own)
            lacking = [m for m in first if m not in of_run]
            extra = [m for m in own if m not in of_first]
            if lacking:
                raise ValueError(
                    f"input {run.name!r} lacks {len(lacking)} of the "
                    f"{len(first)} members of {runs[0].name!r} (first: "
                    f'{"/".join(lacking[0])}). Declare members = "common" to '
                    f"combine the members every run has and record the others."
                )
            if extra:
                raise ValueError(
                    f"input {run.name!r} has {len(extra)} members "
                    f"{runs[0].name!r} lacks (first: {'/'.join(extra[0])}). "
                    f'Declare members = "common" to combine the members every '
                    f"run has and record the others."
                )
    shared = set(first).intersection(*map(set, ordered[1:]))
    members = [m for m in first if m in shared]
    if not members:
        raise ValueError("the runs have no member in common")
    dropped = [[list(m) for m in own if m not in shared] for own in ordered]
    return members, dropped


def _left_out(run: _Run, entry: dict) -> dict[str, set]:
    """The targets one of a run's leaves leaves out, by reason, those of
    every leaf with this leaf's own."""
    common = run.document["target_coverage"]["left_out"]
    own = entry["target_coverage"]["left_out"]
    return {
        reason: {tuple(k) for k in ids} | {tuple(k) for k in own.get(reason, [])}
        for reason, ids in common.items()
    }


def _classify(runs: list[_Run], left: list[dict[str, set]]) -> tuple[dict, list[set]]:
    """The targets a member's combination leaves out, by reason, and
    those each run counts as zero. A target every run leaves out for no
    weight is left out for no weight. One an extensive run leaves out
    for no weight counts as zero there, since the run holds none of it,
    and one left out for any other reason, or by a run of another kind,
    is left out of the combination."""
    out = {NO_WEIGHT: set(), LEFT_OUT_OF_AN_INPUT: set()}
    zero = [set() for _ in runs]
    every = set().union(*(set().union(*reasons.values()) for reasons in left))
    for target in every:
        why = [
            next((r for r, ids in reasons.items() if target in ids), None)
            for reasons in left
        ]
        if all(r == "no weight" for r in why):
            out[NO_WEIGHT].add(target)
        elif any(
            r is not None and not (r == "no weight" and run.kind == "extensive")
            for r, run in zip(why, runs)
        ):
            out[LEFT_OUT_OF_AN_INPUT].add(target)
        else:
            for i, r in enumerate(why):
                if r == "no weight":
                    zero[i].add(target)
    return out, zero


def _member_coverage(runs, members):
    """For each member, the targets its combination leaves out and those
    each run counts as zero, with each member's leaf entries. Its shares
    are on its rows, and `combine` takes the smallest of them."""
    listed = [{tuple(e["leaf"]): e for e in run.document["leaves"]} for run in runs]
    entries, out, zero = [], [], []
    cache: dict = {}
    for member in members:
        own = [listed[i][member] for i in range(len(runs))]
        entries.append(own)
        key = tuple(
            json.dumps(e["target_coverage"]["left_out"], sort_keys=True) for e in own
        )
        if key not in cache:
            cache[key] = _classify(runs, [_left_out(r, e) for r, e in zip(runs, own)])
        left, zeros = cache[key]
        out.append(left)
        zero.append(zeros)
    return entries, out, zero


def _plan(cfg: CombinePipelineConfig):
    """The runs, the request and what the records need."""
    signs = SIGNS[cfg.combine.op](len(cfg.combine.input))
    runs = [_read_run(entry, sign) for entry, sign in zip(cfg.combine.input, signs)]
    _check_runs(cfg, runs)
    first = runs[0]
    levels = first.document["aggregation"]["levels"]
    members, dropped = _members(cfg, runs)
    entries, left, zero = _member_coverage(runs, members)

    targets = leaf_format.TargetTable.read(
        first.path.parent / first.document["targets"]["file"]
    )
    ordinal = {ids: i for i, ids in enumerate(targets.ids)}

    def ordinals(ids) -> tuple[int, ...]:
        return tuple(sorted(ordinal[k] for k in ids))

    every_left = {
        reason: set.intersection(*(m[reason] for m in left)) for reason in left[0]
    }
    common_drop = set().union(*every_left.values())
    every_zero = [set.intersection(*(z[i] for z in zero)) for i in range(len(runs))]

    model_weights = None
    weight_level = None
    if cfg.stats.model_weights is not None:
        weight_level = levels.index(cfg.stats.model_weight_level)
        model_weights = read_model_weights(
            cfg.stats.model_weights, table_names=cfg.stats.model_weight_names
        )
        model_weights.check_whole(list(dict.fromkeys(m[weight_level] for m in members)))

    time_col = cfg.stats.time_col
    windows = tuple((_window_label(lo, hi), lo, hi) for lo, hi in _windows(cfg))
    leaves = []
    for member, own, member_left, member_zero in zip(members, entries, left, zero):
        for run, entry in zip(runs, own):
            profile = run.document["profiles"][entry["profile"]].get(time_col)
            if profile is None:
                raise ValueError(
                    f"input {run.name!r} has no profile of {time_col!r}, so the "
                    f"windows cannot be checked or the blocks sized"
                )
            for _, lo, hi in windows:
                if not any(lo <= value <= hi for value in profile["values"]):
                    raise ValueError(
                        f"window ({lo}, {hi}) selects no rows in input "
                        f"{run.name!r}, member {'/'.join(member)}"
                    )
                if cfg.stats.time_reduction != "per_year":
                    _refuse_short_window(
                        f"input {run.name!r}, member {'/'.join(member)}",
                        profile["values"],
                        lo,
                        hi,
                    )
        drop = set().union(*member_left.values()) - common_drop
        leaves.append(
            LeafRequest(
                file="",
                levels=member,
                windows=windows,
                # the rows the member's combination holds, as one run's
                rows=leaf_file_rows(own[0]),
                profile=first.document["profiles"][own[0]["profile"]][time_col],
                model_weight=(
                    model_weights.weight_of(member[weight_level])
                    if model_weights is not None
                    else None
                ),
                parts=tuple(
                    LeafPart(
                        run=i,
                        file=entry["file"],
                        rows=leaf_file_rows(entry),
                        zero=ordinals(member_zero[i] - every_zero[i]),
                    )
                    for i, entry in enumerate(own)
                ),
                drop=ordinals(drop),
            )
        )

    reasons = []
    if any(dropped):
        reasons.append(
            "the runs' members differ, and only the members every run has are combined"
        )
    # A block keeps each member's combination, as many rows as one run
    # keeps, and reads the runs' rows one member at a time, so it is sized
    # by the first run's rows of the members combined.
    chosen = set(members)
    listed = first.document["leaves"]
    kept = sum(leaf_file_rows(e) for e in listed if tuple(e["leaf"]) in chosen)
    every = sum(leaf_file_rows(e) for e in listed)
    rows_per_group = np.asarray(first.document["rows_per_group"], dtype=np.float64) * (
        kept / every if every else 0.0
    )
    if cfg.stats.time_reduction == "per_year":
        labels = [label for label, _, _ in windows]
    else:
        labels = list(dict.fromkeys(label for label, _, _ in windows))
    request = ReduceRequest(
        leaves_root=str(first.path.parent),
        leaves=tuple(leaves),
        footer=_footer(first.document),
        targets_file=first.document["targets"]["file"],
        rows_per_group=tuple(rows_per_group.tolist()),
        schema=tuple(first.document["schema"]),
        id_fields=tuple(first.document["targets"]["id_fields"]),
        level_names=tuple(levels),
        time_col=time_col,
        value_col=first.document["aggregation"]["value_col"],
        window_labels=tuple(labels),
        sample_dims=tuple(cfg.stats.sample_dims),
        quantiles=tuple(cfg.stats.quantiles),
        include_mean=cfg.stats.include_mean,
        include_n_members=cfg.stats.include_n_members or bool(reasons),
        model_dims=tuple(_model_dims(cfg, reasons, None)),
        quantile_method=cfg.stats.quantile_method,
        summation=cfg.stats.summation,
        time_reduction=cfg.stats.time_reduction,
        # a window mean is never over fewer years than its window
        whole_spans=cfg.stats.time_reduction == "window_mean",
        n_workers=cfg.run.n_workers,
        combine=tuple(
            CombinedRun(
                name=run.name,
                sign=run.sign,
                root=str(run.path.parent),
                footer=_footer(run.document),
                zero=ordinals(every_zero[i]),
            )
            for i, run in enumerate(runs)
        ),
        combine_drop=ordinals(common_drop),
    )
    measured = {
        tuple(key)
        for run in runs
        for key in run.document["target_coverage"]["measured_by_weights"]
    }
    coverage_common = {
        "basis": _basis(runs),
        "left_out": {
            reason: [list(k) for k in sorted(ids)] for reason, ids in every_left.items()
        },
        # a target one run measured by its weights is so in the result
        "measured_by_weights": [list(k) for k in sorted(measured)],
    }
    coverage_members = [
        {
            "left_out": {
                reason: [list(k) for k in sorted(ids - every_left[reason])]
                for reason, ids in member_left.items()
            },
        }
        for member_left in left
    ]
    zero_record = [set().union(*(z[i] for z in zero)) for i in range(len(runs))]
    return {
        "runs": runs,
        "members": members,
        "dropped": dropped,
        "entries": entries,
        "request": request,
        "reasons": reasons,
        "model_weights": model_weights,
        "weight_level": weight_level,
        "coverage": (coverage_common, coverage_members),
        "zero": zero_record,
        "levels": levels,
    }


def _footer(document: dict) -> dict:
    return {
        "format_version": document["format_version"],
        "targets_per_group": document["targets_per_group"],
        "n_targets": document["targets"]["n_targets"],
        "target_digest": document["targets"]["digest"],
        "aggregation_digest": document["aggregation_digest"],
    }


def _basis(runs: list[_Run]):
    """The column the runs' shares are taken against, one name if they
    share it and each run's otherwise."""
    bases = {run.name: run.document["target_coverage"]["basis"] for run in runs}
    return next(iter(bases.values())) if len(set(bases.values())) == 1 else bases


def _record(cfg: CombinePipelineConfig, planned: dict) -> dict:
    """The manifest's record of the combination. Its digest is of the
    operation, the member rule and each input's sign and the hash of
    what its leaves manifest says, in order. The hash of that manifest's
    file is recorded and is no part of it, since the file also holds how
    many processes aggregated the leaves."""
    runs = planned["runs"]
    said = [leaf_format.content_sha256(run.document) for run in runs]
    inputs = [
        {
            "name": run.name,
            "sign": run.sign,
            "leaves_manifest": str(run.path),
            "leaves_manifest_sha256": run.sha256,
            "leaves_manifest_content_sha256": said[i],
            "aggregation_digest": run.document["aggregation_digest"],
            "aggregation": run.document["aggregation"],
            "kind": run.kind,
            "value_col": run.document["aggregation"]["value_col"],
            "stem": run.document["stem"],
            "n_leaves": len(run.document["leaves"]),
            "members_dropped": planned["dropped"][i],
            "targets_counted_as_zero": {
                "count": len(planned["zero"][i]),
                "ids": [list(k) for k in sorted(planned["zero"][i])],
            },
        }
        for i, run in enumerate(runs)
    ]
    identity = {
        "op": cfg.combine.op,
        "members": cfg.combine.members,
        "inputs": [[run.sign, content] for run, content in zip(runs, said)],
    }
    return {
        "op": cfg.combine.op,
        "members": cfg.combine.members,
        "pairing": pairing_statement(planned["levels"]),
        "digest": leaf_format.canonical_digest(identity),
        "members_combined": len(planned["members"]),
        "inputs": inputs,
    }


def _ordered(
    frame: pd.DataFrame, cfg: CombinePipelineConfig, planned: dict
) -> pd.DataFrame:
    """``frame`` in the order it is written in, each level by the order
    of the first run's leaves."""
    stats = cfg.stats
    if stats.time_reduction == "per_year":
        first, last = stats.years
        time = {stats.time_col: list(range(first, last + 1))}
    else:
        time = {"window": [_window_label(lo, hi) for lo, hi in _windows(cfg)]}
    declared = {
        "statistic": (["mean"] if stats.include_mean else [])
        + [_quantile_label(q) for q in stats.quantiles],
        **{
            level: list(dict.fromkeys(m[i] for m in planned["members"]))
            for i, level in enumerate(planned["levels"])
        },
        **time,
    }
    return _in_declared_order(frame, declared, planned["request"].value_col)


def run_combine(
    cfg: CombinePipelineConfig, *, dry_run: bool = False, verify_leaves: bool = False
) -> CombinePlan | PipelineResult:
    """The statistics of the runs ``cfg`` names, combined per member,
    or under ``dry_run`` what would be combined and how the blocks are
    sized. Nothing is written if a check fails."""
    planned = _plan(cfg)
    runs, request = planned["runs"], planned["request"]
    backend = get_backend(cfg.reduce)
    _check_methods_supported(cfg, backend)
    lines = [
        f"combine: {cfg.combine.op} of {len(runs)} inputs, members "
        f"{cfg.combine.members}, {len(planned['members'])} members combined"
    ]
    for run, dropped in zip(runs, planned["dropped"]):
        lines.append(
            f"  {'+' if run.sign > 0 else '-'} {run.name}: {run.path} "
            f"({run.kind}, {len(run.document['leaves'])} leaves"
            + (f", {len(dropped)} not combined" if dropped else "")
            + ")"
        )
    lines += backend.describe(request)["text"]
    if dry_run:
        return CombinePlan(tuple(lines))

    for run, own in zip(runs, zip(*planned["entries"])):
        leaves_dir = run.path.parent
        for entry in own:
            file = leaves_dir / entry["file"]
            if not file.exists() or file.stat().st_size != entry["size"]:
                raise ValueError(
                    f"input {run.name!r}: leaf file {file} is not the one its "
                    f"leaves manifest lists"
                )
        if verify_leaves:
            _verify_leaves(leaves_dir, list(own), cfg.run.n_workers)
    for line in lines:
        print(line, flush=True)
    _warn_if_unweighted_models(
        cfg.stats.model_dims,
        planned["model_weights"] is not None,
        "stats.model_weights",
    )
    _log_memory("combine start")
    stats, report = backend.run(request)
    partial = report.pop("partial_windows", None)
    stats = stats[request.columns]
    first = runs[0].document
    for id_field, column in zip(request.id_fields, first["schema"][1:]):
        recorded = column["pandas"]
        if recorded.startswith(("int", "uint")):
            wanted = recorded
        elif recorded == "string":
            wanted = "string"
        else:
            wanted = pd.Series(["a"]).dtype
        stats[id_field] = stats[id_field].astype(wanted)
    common, members = planned["coverage"]
    targets = _target_coverage(stats, list(request.id_fields), common, members)
    stats = _ordered(stats, cfg, planned)

    out = Path(cfg.output.dir)
    out.mkdir(parents=True, exist_ok=True)
    stats_path = out / f"{cfg.output.stem}.parquet"
    manifest_path = out / f"{cfg.output.stem}.manifest.json"
    _write_parquet(stats, stats_path)
    model_weights = planned["model_weights"]
    record = _record(cfg, planned)
    made = _statistics_identity(
        {"combine_digest": record["digest"]}, cfg.stats, model_weights, None
    )
    manifest = {
        "manifest_version": STATISTICS_MANIFEST_VERSION,
        "stage": "combine",
        "statistics": file_record(stats_path, out),
        "combine": record,
        "statistics_identity": made,
        "statistics_digest": leaf_format.canonical_digest(made),
        "members": [list(m) for m in planned["members"]],
        "n_members_forced": planned["reasons"],
        "leaves_verified": verify_leaves,
        "reduce": report,
        **({"partial_windows": partial} if partial is not None else {}),
        "sample_dims": cfg.stats.sample_dims,
        "windows": (
            []
            if cfg.stats.time_reduction == "per_year"
            else [_window_label(lo, hi) for lo, hi in _windows(cfg)]
        ),
        "quantiles": cfg.stats.quantiles,
        "quantile_method": cfg.stats.quantile_method,
        "plain_median": _PLAIN_MEDIAN_MEANING,
        "summation": cfg.stats.summation,
        "time_reduction": cfg.stats.time_reduction,
        "years": list(cfg.stats.years) if cfg.stats.years else None,
        "target_coverage": targets,
        "model_weights": cfg.stats.model_weights,
        "model_weight_level": cfg.stats.model_weight_level,
        "model_weight_names": cfg.stats.model_weight_names,
        "model_dims": cfg.stats.model_dims,
        "model_weights_record": (
            model_weights.record(m[planned["weight_level"]] for m in planned["members"])
            if model_weights is not None
            else None
        ),
        "package_versions": collect_package_versions(),
    }
    leaf_format.write_document(manifest_path, manifest, cfg.roots)
    return PipelineResult(
        stats=stats,
        leaf_reports=[{"leaf": list(m)} for m in planned["members"]],
        paths={"statistics": str(stats_path), "manifest": str(manifest_path)},
    )


def is_combine_config(path: str | Path) -> bool:
    """Whether the TOML at ``path`` is a combine config, by its
    ``[combine]`` table."""
    return "combine" in _read_toml(Path(path))


def main(args: argparse.Namespace) -> int:
    """`cilreg pipeline` on a combine config."""
    if args.stage == "aggregate":
        raise SystemExit(
            "a combination aggregates nothing. It reduces the leaves its "
            "inputs name, so its stage is 'reduce' or 'all'."
        )
    cfg = load_combine_config(args.config)
    if args.dry_run:
        print(run_combine(cfg, dry_run=True).summary())
        return 0
    result = run_combine(cfg, verify_leaves=args.verify_leaves)
    print(
        f"combine: {len(result.leaf_reports)} members combined; statistics "
        f"rows={len(result.stats)}"
    )
    for kind_, path in result.paths.items():
        print(f"  wrote {kind_}: {path}")
    return 0


__all__ = [
    "CombineInput",
    "CombinePipelineConfig",
    "CombinePlan",
    "CombineTable",
    "load_combine_config",
    "pairing_statement",
    "run_combine",
]
