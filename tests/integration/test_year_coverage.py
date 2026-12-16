"""A leaf whose rows do not hold every year of a window is refused, on
the route of one stage, at the plan of the reduce and in a combination,
since a window over fewer years than its span is another quantity. A
year whose row holds no value is covered, and so is every year of a run
that keeps each year."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cil_regionalization.pipelines.combine import (
    CombinePipelineConfig,
    run_combine,
)
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from tests.integration.test_montecarlo_pipeline import (
    _LEVELS,
    _build_tree,
    _pipeline_cfg,
    _weights_artifact,
)
from tests import ROOTS

# what the refusal says of leaf k0/z0 without 2081, the last year of the
# second window
REFUSED = (
    r"leaf k0/z0 has no row for 1 of the 2 years 2080 to 2081 \(first: "
    r"\[2081\]\)\. A window over fewer years than its span is refused"
)


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    return _weights_artifact(tmp_path, ["T1", "T2"])


def _without_2081(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["year"] != 2081]


def _no_value_in_2081(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(value=frame["value"].where(frame["year"] != 2081))


def _tree(root: Path, change=None, leaf: str = "k0/z0") -> Path:
    _build_tree(root, _LEVELS)
    if change is not None:
        path = root / leaf / "damages.parquet"
        change(pd.read_parquet(path)).to_parquet(path, index=False)
    return root


def _raw(weights: Path, tree: Path, out: Path, **stats) -> dict:
    raw = _pipeline_cfg(weights, tree, out, levels=_LEVELS).model_dump()
    if stats.get("time_reduction") == "per_year":
        # a run that keeps each year has years and no windows
        del raw["stats"]["windows"]
    raw["stats"].update(**stats)
    raw["output"]["write_leaves"] = True
    raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": 1}}
    return raw


def _reduce(raw: dict, *, dry_run: bool = False):
    raw = {
        **raw,
        "output": {**raw["output"], "stem": "again", "leaves_stem": "statistics"},
    }
    return run_pipeline(
        MonteCarloPipelineConfig.model_validate(raw), stage="reduce", dry_run=dry_run
    )


class TestTheRefusal:
    def test_one_stage_refuses_a_leaf_without_a_year_of_a_window(
        self, tmp_path, weights_dir
    ):
        """It went red with the window mean of k0/z0 taken over 2080
        alone."""
        raw = _raw(
            weights_dir, _tree(tmp_path / "tree", _without_2081), tmp_path / "out"
        )
        with pytest.raises(ValueError, match=REFUSED):
            run_pipeline(MonteCarloPipelineConfig.model_validate(raw))

    def test_the_reduce_refuses_it_at_its_plan(self, tmp_path, weights_dir):
        """From the years the leaves manifest records, so the dry run says
        it before a block is read. It went red with the reduce run."""
        raw = _raw(
            weights_dir, _tree(tmp_path / "tree", _without_2081), tmp_path / "out"
        )
        run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="aggregate")
        with pytest.raises(ValueError, match=REFUSED):
            _reduce(raw, dry_run=True)
        with pytest.raises(ValueError, match=REFUSED):
            _reduce(raw)

    def test_pooled_years_refuse_it_too(self, tmp_path, weights_dir):
        """A window that pools its years would count k0/z0 for fewer of
        them. It went red with the window pooled."""
        raw = _raw(
            weights_dir,
            _tree(tmp_path / "tree", _without_2081),
            tmp_path / "out",
            time_reduction="pooled",
        )
        with pytest.raises(ValueError, match=REFUSED):
            run_pipeline(MonteCarloPipelineConfig.model_validate(raw))

    def test_a_combination_refuses_an_input_without_a_year(self, tmp_path, weights_dir):
        """Both inputs lack 2081 in k0/z0, so no row of one lacks a row of
        the other. It went red with the combination taken."""
        manifests = []
        for name in ("a", "b"):
            raw = _raw(
                weights_dir,
                _tree(tmp_path / f"{name}_tree", _without_2081),
                tmp_path / name,
            )
            raw["output"]["stem"] = name
            run_pipeline(
                MonteCarloPipelineConfig.model_validate(raw), stage="aggregate"
            )
            manifests.append(
                (name, tmp_path / name / "leaves" / f"{name}.leaves.manifest.json")
            )
        stats = {k: v for k, v in raw["stats"].items()}
        cfg = CombinePipelineConfig.model_validate(
            {
                "roots": ROOTS,
                "combine": {
                    "op": "sum",
                    "input": [
                        {"name": n, "leaves_manifest": str(p)} for n, p in manifests
                    ],
                },
                "stats": stats,
                "output": {"dir": str(tmp_path / "combined"), "stem": "combined"},
                "reduce": {"pandas": {"memory_gb": 1.0}},
            }
        )
        with pytest.raises(
            ValueError,
            match=r"input 'a', member k0/z0 has no row for 1 of the 2 years 2080 "
            r"to 2081 \(first: \[2081\]\)",
        ):
            run_combine(cfg)


class TestWhatIsCovered:
    @pytest.mark.parametrize("route", ["one stage", "two stages"])
    def test_a_year_whose_row_holds_no_value_is_covered(
        self, tmp_path, weights_dir, route
    ):
        """Its row is there, so the leaf has every year. The year drops out
        of that draw's mean, and nothing records it."""
        raw = _raw(
            weights_dir, _tree(tmp_path / "tree", _no_value_in_2081), tmp_path / "out"
        )
        if route == "one stage":
            stats = run_pipeline(MonteCarloPipelineConfig.model_validate(raw)).stats
        else:
            run_pipeline(
                MonteCarloPipelineConfig.model_validate(raw), stage="aggregate"
            )
            stats = _reduce(raw).stats
        assert set(stats["window"]) == {"2050-2051", "2080-2081"}

    def test_a_year_outside_every_window_is_not_asked_for(self, tmp_path, weights_dir):
        raw = _raw(
            weights_dir,
            _tree(tmp_path / "tree", _without_2081),
            tmp_path / "out",
            windows=[[2050, 2051]],
        )
        stats = run_pipeline(MonteCarloPipelineConfig.model_validate(raw)).stats
        assert set(stats["window"]) == {"2050-2051"}

    def test_a_run_that_keeps_each_year_is_not_refused(self, tmp_path, weights_dir):
        """It has no window to average. 2081 has the members that have it,
        and its count says so."""
        raw = _raw(
            weights_dir,
            _tree(tmp_path / "tree", _without_2081),
            tmp_path / "out",
            time_reduction="per_year",
            years=[2080, 2081],
            include_n_members=True,
        )
        stats = run_pipeline(MonteCarloPipelineConfig.model_validate(raw)).stats
        members = stats.groupby("year")["n_members"].unique()
        assert members[2080].tolist() == [6] and members[2081].tolist() == [5]
