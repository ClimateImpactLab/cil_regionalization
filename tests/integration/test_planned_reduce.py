"""A dry run of stage "all" or "aggregate" plans the blocks of the
reduce from a leaf it aggregates and writes nothing of, by the reduce's
own code, so a budget the reduce refuses is refused before the
aggregate runs.

The plan from one leaf rests on a leaf's rows depending on its source's
structure and its weights and not on its values, and the tests of
`TestTheLayout` pin that.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from cil_regionalization.pipelines import montecarlo
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    _load_leaves_document,
    _model_weights,
    _reduce_request,
    get_backend,
    resolve_plan,
    run_pipeline,
)

from . import test_montecarlo_pipeline as pipeline_tests
from .test_file_units import _raw as _netcdf_raw
from .test_file_units import _tree as _netcdf_tree
from .test_montecarlo_pipeline import (
    _LEVELS,
    SOURCE_VERSION,
    _build_tree,
    _leaves_cfg,
    _weights_artifact,
)


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    return _weights_artifact(tmp_path, ["T1", "T2"])


@pytest.fixture(autouse=True)
def one_target_a_group(monkeypatch):
    """Two targets make two row groups."""
    from cil_regionalization import leaves

    monkeypatch.setattr(leaves, "TARGETS_PER_GROUP", 1)


_SAID = re.compile(
    r"  reduce: planned from leaf k0/z0, aggregated here in [0-9.]+ s and not "
    r"written\. The plan takes every leaf to hold these 2 targets and these "
    r"rows inside the windows\. The reduce plans again from the leaves the "
    r"aggregate writes\."
)
_TOO_SMALL = 1e-9


def _paths(root: Path) -> dict:
    """Every path under ``root``, a file by its sha256 and a folder by
    None, so a folder made empty counts as a write too."""
    return {
        str(p.relative_to(root)): (
            hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
        )
        for p in sorted(root.rglob("*"))
    }


def _reduce_lines(cfg: MonteCarloPipelineConfig) -> list[str]:
    """The lines the reduce plans its blocks with, from the leaves the
    run wrote, as a dry run's summary shows them."""
    plan = resolve_plan(cfg, "reduce")
    document, _ = _load_leaves_document(plan.leaves_manifest_path)
    request, _ = _reduce_request(cfg, plan, document, _model_weights(cfg))
    return [
        f"  {line.strip()}"
        for line in get_backend(cfg.reduce).describe(request)["text"]
    ]


def _planned(lines: list[str]) -> list[str]:
    """The lines a dry run gave after the one that says which leaf it
    planned from."""
    said = next(i for i, line in enumerate(lines) if _SAID.fullmatch(line))
    return lines[said + 1 :]


class TestThePlan:
    def test_the_dry_run_plans_the_blocks_the_reduce_plans_and_writes_nothing(
        self, weights_dir, tmp_path
    ):
        """It went red with the blocks planned only once the leaves are
        written."""
        raw, _ = pipeline_tests.TestPooledYears._raw(weights_dir, tmp_path)
        cfg = MonteCarloPipelineConfig.model_validate(raw)
        before = _paths(tmp_path)
        lines = run_pipeline(cfg, dry_run=True).summary().splitlines()
        assert _paths(tmp_path) == before
        planned = _planned(lines)
        run_pipeline(cfg)
        assert planned == _reduce_lines(cfg)

    def test_a_budget_the_reduce_refuses_is_refused_before_any_leaf_is_written(
        self, weights_dir, tmp_path
    ):
        """The same refusal the reduce gives once the leaves are written.
        It went red with the dry run refusing nothing."""
        raw, out = pipeline_tests.TestPooledYears._raw(
            weights_dir, tmp_path, memory_gb=_TOO_SMALL
        )
        cfg = MonteCarloPipelineConfig.model_validate(raw)
        before = _paths(tmp_path)
        with pytest.raises(
            ValueError,
            match=r"^pipeline: the run is refused before any leaf is written, "
            r"since its reduce refuses the blocks: \[reduce.pandas\] memory_gb = "
            r"1e-09 gives each of 1 workers",
        ) as refused:
            run_pipeline(cfg, dry_run=True)
        assert _paths(tmp_path) == before
        reason = str(refused.value).split("refuses the blocks: ", 1)[1]
        with pytest.raises(ValueError) as after:
            run_pipeline(cfg)
        assert str(after.value).startswith(reason)
        assert (out / "leaves").exists()

    def test_stage_aggregate_says_the_reduce_refuses_and_does_not_refuse(
        self, weights_dir, tmp_path
    ):
        """A later reduce may be given another config. It went red with
        nothing said of the reduce."""
        raw, _ = pipeline_tests.TestPooledYears._raw(
            weights_dir, tmp_path, memory_gb=_TOO_SMALL
        )
        cfg = MonteCarloPipelineConfig.model_validate(raw)
        before = _paths(tmp_path)
        lines = (
            run_pipeline(cfg, dry_run=True, stage="aggregate").summary().splitlines()
        )
        assert _paths(tmp_path) == before
        assert lines[-1].startswith(
            "  reduce: a stage 'reduce' with this config refuses these blocks: "
            "[reduce.pandas] memory_gb = 1e-09 gives each of 1 workers"
        )

    def test_stage_aggregate_with_no_budget_says_the_blocks_are_not_planned(
        self, weights_dir, tmp_path
    ):
        tree, out = tmp_path / "tree", tmp_path / "out"
        _build_tree(tree, _LEVELS)
        lines = (
            run_pipeline(
                _leaves_cfg(weights_dir, tree, out), dry_run=True, stage="aggregate"
            )
            .summary()
            .splitlines()
        )
        assert lines[-1].startswith(
            "  reduce: the blocks are not planned: reducing leaves by blocks "
            "needs a memory budget"
        )

    def test_per_year_says_the_refusal_and_does_not_refuse_on_it(
        self, weights_dir, tmp_path
    ):
        """Under per_year a leaf may hold part of its window, so the plan
        from one leaf is not the reduce's. It went red with nothing said
        of the reduce."""
        raw, _ = pipeline_tests.TestPerYear._raw(
            weights_dir, tmp_path, memory_gb=_TOO_SMALL
        )
        cfg = MonteCarloPipelineConfig.model_validate(raw)
        lines = run_pipeline(cfg, dry_run=True).summary().splitlines()
        assert lines[-2].startswith(
            "  reduce: with every leaf as this one, the plan is refused: "
            "[reduce.pandas] memory_gb = 1e-09"
        )
        assert lines[-1] == (
            "  reduce: the dry run does not refuse on it. Under "
            "stats.time_reduction = 'per_year' a leaf may hold part of its "
            "window, so its rows inside it need not be this leaf's. With "
            "--read-every-leaf it reads the structure of every leaf's sources "
            "and refuses where the plan is still refused."
        )
        before = _paths(tmp_path)
        with pytest.raises(
            ValueError,
            match=r"^--read-every-leaf gives no verdict: the structure of 6 of the "
            r"6 leaves cannot be read without their values, since only a NetCDF "
            r"leaf's or a store's can, so the plan is not confirmed\.$",
        ):
            run_pipeline(cfg, dry_run=True, read_every_leaf=True)
        assert _paths(tmp_path) == before

    def test_read_every_leaf_goes_with_a_dry_run(self, weights_dir, tmp_path):
        raw, _ = pipeline_tests.TestPooledYears._raw(weights_dir, tmp_path)
        cfg = MonteCarloPipelineConfig.model_validate(raw)
        for kwargs in ({}, {"stage": "reduce", "dry_run": True}):
            with pytest.raises(ValueError, match="read_every_leaf reads the leaves"):
                run_pipeline(cfg, read_every_leaf=True, **kwargs)


class TestEveryLeafRead:
    """A NetCDF tree in which one leaf lacks a region the others hold, so
    its leaves are of two structures."""

    @staticmethod
    def _cfg(
        weights_dir, tmp_path, memory_gb=1.0, time_reduction="pooled"
    ) -> MonteCarloPipelineConfig:
        xr = pytest.importorskip("xarray")
        tree = _netcdf_tree(tmp_path / "tree")
        for name in ("damages.nc4", "histclim.nc4"):
            path = tree / "k1" / "z2" / name
            with xr.open_dataset(path) as ds:
                one = ds.isel(spatial_thing=[0]).load()
            one.to_netcdf(path)
        raw = _netcdf_raw(weights_dir, tree, tmp_path / "out", write_leaves=True)
        raw["policies"] = {"on_absent_from_data": "skip"}
        raw["stats"]["time_reduction"] = time_reduction
        if time_reduction == "per_year":
            del raw["stats"]["windows"]
            raw["stats"]["years"] = [2050, 2081]
        raw["reduce"] = {"pandas": {"memory_gb": memory_gb}}
        return MonteCarloPipelineConfig.model_validate(raw)

    def test_each_leaf_is_planned_as_its_structure(self, weights_dir, tmp_path):
        """With every leaf read the plan is the reduce's, where every leaf
        as the first is not. It went red with no way to read every leaf."""
        cfg = self._cfg(weights_dir, tmp_path)
        as_first = run_pipeline(cfg, dry_run=True).summary().splitlines()
        before = _paths(tmp_path)
        read = (
            run_pipeline(cfg, dry_run=True, read_every_leaf=True).summary().splitlines()
        )
        assert _paths(tmp_path) == before
        said = next(i for i, line in enumerate(read) if _SAID.fullmatch(line))
        assert read[said + 1 : said + 3] == [
            "  reduce: read the structure of every leaf's sources, 2 in all by what "
            "a reduce keeps of a leaf: its regions, its other axes and its years "
            "inside the windows. Each leaf is planned as the leaf of its structure "
            "aggregated here.",
            "  reduce: aggregated a leaf of 1 more structures here, and wrote none",
        ]
        run_pipeline(cfg)
        assert read[said + 3 :] == _reduce_lines(cfg)
        assert _planned(as_first) != _reduce_lines(cfg)

    def test_more_structures_than_the_bound_give_no_verdict(
        self, weights_dir, tmp_path, monkeypatch
    ):
        """A leaf planned with no rows would make the plan too small, a
        false pass, so a check that cannot judge fails instead. It went
        red with those leaves counted as holding no rows."""
        monkeypatch.setattr(montecarlo, "STRUCTURES_AGGREGATED", 1)
        cfg = self._cfg(weights_dir, tmp_path)
        before = _paths(tmp_path)
        with pytest.raises(
            ValueError,
            match=r"^--read-every-leaf gives no verdict: the leaves are of 2 "
            r"structures, more than the 1 a dry run aggregates a leaf of, so the "
            r"plan is not confirmed\.$",
        ):
            run_pipeline(cfg, dry_run=True, read_every_leaf=True)
        assert _paths(tmp_path) == before

    def test_a_per_year_plan_read_over_every_leaf_is_refused_on(
        self, weights_dir, tmp_path
    ):
        cfg = self._cfg(
            weights_dir, tmp_path, memory_gb=_TOO_SMALL, time_reduction="per_year"
        )
        lines = run_pipeline(cfg, dry_run=True).summary().splitlines()
        assert lines[-1].startswith("  reduce: the dry run does not refuse on it.")
        before = _paths(tmp_path)
        with pytest.raises(ValueError, match="the run is refused before any leaf"):
            run_pipeline(cfg, dry_run=True, read_every_leaf=True)
        assert _paths(tmp_path) == before


class TestStoreRuns:
    """A store run reads its leaves' structure from the stores, at no
    cost, so it plans from every leaf's structure and refuses on it."""

    @staticmethod
    def _cfg(weights_dir, tmp_path, memory_gb=1.0) -> MonteCarloPipelineConfig:
        pytest.importorskip("zarr")
        from .test_zarr_stores import _dataset
        from .test_zarr_stores import _raw as _store_raw
        from .zarr_stores import write_store

        root = tmp_path / "stores"
        for batch in (0, 1):
            write_store(root / f"damages_batch{batch}.zarr", _dataset(batch))
        raw = _store_raw(
            weights_dir,
            root,
            tmp_path / "out",
            expect={
                "batch": ["batch0", "batch1"],
                "rcp": ["rcp45", "rcp85"],
                "gcm": ["g0", "g1", "g2"],
                "iam": ["IIASA GDP", "OECD Env-Growth"],
            },
        )
        raw["stats"]["time_reduction"] = "pooled"
        raw["reduce"] = {"pandas": {"memory_gb": memory_gb}}
        return MonteCarloPipelineConfig.model_validate(raw)

    def test_the_plan_is_read_from_the_stores_and_is_the_reduce_s(
        self, weights_dir, tmp_path
    ):
        """It went red with nothing planned before the leaves were
        written."""
        cfg = self._cfg(weights_dir, tmp_path)
        before = _paths(tmp_path)
        lines = run_pipeline(cfg, dry_run=True).summary().splitlines()
        assert _paths(tmp_path) == before
        read = next(i for i, line in enumerate(lines) if "in all by what" in line)
        assert lines[read].startswith(
            "  reduce: read the structure of every leaf's sources, 2 in all"
        )
        assert lines[read + 1] == (
            "  reduce: aggregated a leaf of 1 more structures here, and wrote none"
        )
        run_pipeline(cfg)
        assert lines[read + 2 :] == _reduce_lines(cfg)

    def test_a_budget_the_reduce_refuses_is_refused_from_the_stores(
        self, weights_dir, tmp_path
    ):
        cfg = self._cfg(weights_dir, tmp_path, memory_gb=_TOO_SMALL)
        before = _paths(tmp_path)
        with pytest.raises(ValueError, match="the run is refused before any leaf"):
            run_pipeline(cfg, dry_run=True)
        assert _paths(tmp_path) == before

    def test_more_stores_than_the_bound_are_planned_as_the_first(
        self, weights_dir, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(montecarlo, "STRUCTURES_AGGREGATED", 1)
        cfg = self._cfg(weights_dir, tmp_path)
        lines = run_pipeline(cfg, dry_run=True).summary().splitlines()
        assert (
            "  reduce: the leaves are of 2 structures, more than the 1 a dry run "
            "aggregates a leaf of, so every leaf is planned as the first"
        ) in lines


class TestTheLayout:
    """A leaf's rows depend on its source's structure and its weights,
    not on its values, since the reader keeps every row, NaN included.
    The plan from one leaf is exact by this. Each test fails if a reader
    drops a row for its value."""

    @staticmethod
    def _layouts(out: Path) -> set:
        document = json.loads(
            (out / "leaves" / "statistics.leaves.manifest.json").read_text()
        )
        layouts = set()
        for entry in document["leaves"]:
            meta = pq.ParquetFile(out / "leaves" / entry["file"]).metadata
            groups = tuple(
                meta.row_group(g).num_rows for g in range(meta.num_row_groups)
            )
            layouts.add(
                (
                    groups,
                    entry["rows_out"],
                    entry["rows_zero_denominator"],
                    entry["profile"],
                )
            )
        return layouts

    def test_a_parquet_leaf_with_no_value_in_places_keeps_its_rows(
        self, weights_dir, tmp_path
    ):
        import pandas as pd

        tree, out = tmp_path / "tree", tmp_path / "out"
        _build_tree(tree, _LEVELS)
        for leaf, unit, year in (("k0/z1", "u1", None), ("k1/z0", "u2", 2050)):
            path = tree / leaf / "damages.parquet"
            frame = pd.read_parquet(path)
            at = frame["unit_id"] == unit
            if year is not None:
                at &= frame["year"] == year
            frame.loc[at, "value"] = float("nan")
            frame.to_parquet(path, index=False)
        run_pipeline(_leaves_cfg(weights_dir, tree, out), stage="aggregate")
        assert len(self._layouts(out)) == 1

    def test_a_netcdf_leaf_with_no_value_in_places_keeps_its_rows(
        self, weights_dir, tmp_path
    ):
        xr = pytest.importorskip("xarray")
        tree = _netcdf_tree(tmp_path / "tree")
        for leaf, region, year in (("k0/z1", 0, None), ("k1/z0", 1, 2050)):
            for name in ("damages.nc4", "histclim.nc4"):
                path = tree / leaf / name
                with xr.open_dataset(path) as ds:
                    held = ds.load()
                at = held["spatial_thing"] == held["spatial_thing"].values[region]
                if year is not None:
                    at = at & (held["year"] == year)
                held["value"] = held["value"].where(~at)
                held.to_netcdf(path)
        out = tmp_path / "out"
        raw = _netcdf_raw(weights_dir, tree, out, write_leaves=True)
        run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="aggregate")
        assert len(self._layouts(out)) == 1


class TestOneLoad:
    """A dry run that plans from a leaf loads the weights and each join
    table once, for the join checks, the leaf and the join notes alike."""

    def test_a_dry_run_loads_the_weights_and_each_table_once(
        self, weights_dir, tmp_path, monkeypatch
    ):
        """It went red with each loaded three times."""
        from .test_ratio_leaves import _raw as _ratio_raw

        cfg = MonteCarloPipelineConfig.model_validate(_ratio_raw(tmp_path, weights_dir))
        calls = {"load_table": 0, "_load_artifact": 0}
        for name in calls:

            def counted(*args, _inner=getattr(montecarlo, name), _name=name, **kw):
                calls[_name] += 1
                return _inner(*args, **kw)

            monkeypatch.setattr(montecarlo, name, counted)
        lines = run_pipeline(cfg, dry_run=True, stage="aggregate").summary()
        assert calls == {"load_table": 1, "_load_artifact": 1}
        assert "reduce: planned from leaf k0/z0" in lines
        monkeypatch.undo()
        plan = resolve_plan(cfg, "aggregate")
        artifact = montecarlo._load_artifact(cfg.weights.dir, cfg.weights.stem)[0]
        notes = montecarlo._join_notes(
            montecarlo._joins_checked(cfg, plan, artifact)[0]
        )
        assert [line.strip() for line in lines.splitlines()[-len(notes) :]] == [
            note.strip() for note in notes
        ]


def test_the_command_line_refuses_each_option_where_it_reads_nothing(
    weights_dir, tmp_path, capsys
):
    from cil_regionalization.pipelines.montecarlo import main

    tree, out = tmp_path / "tree", tmp_path / "out"
    _build_tree(tree, _LEVELS)
    cfg_path = tmp_path / "pipeline.toml"
    cfg_path.write_text(
        f"""
[weights]
dir = "{weights_dir}"
weight = "area"

[tree]
root = "{tree}"
levels = ["kumquat", "zeppelin"]
filename = "damages.parquet"

[tree.expect]
kumquat = ["k0", "k1"]
zeppelin = ["z0", "z1", "z2"]

[data]
kind = "extensive"
version = "{SOURCE_VERSION}"

[stats]
sample_dims = ["kumquat", "zeppelin"]
time_col = "year"
quantile_method = "linear"
summation = "fast"
time_reduction = "pooled"
windows = [[2050, 2051]]

[output]
dir = "{out}"
write_leaves = true

[reduce.pandas]
memory_gb = 1
"""
    )
    for argv, said in (
        (
            ["--dry-run", "--leaves-from", str(cfg_path)],
            "--leaves-from goes with a regroup config",
        ),
        (["--read-every-leaf"], "--read-every-leaf goes with --dry-run"),
    ):
        with pytest.raises(SystemExit):
            main([str(cfg_path), *argv])
        assert said in capsys.readouterr().err
    assert main([str(cfg_path), "--dry-run"]) == 0
    assert "reduce: planned from leaf k0/z0" in capsys.readouterr().out
    with pytest.raises(ValueError, match="--read-every-leaf gives no verdict"):
        main([str(cfg_path), "--dry-run", "--read-every-leaf"])
    assert not out.exists()
