"""What a run's statistics manifest records about itself. It says what
made the statistics without the leaves manifest, names every file it
describes with its size and sha256, says which version of the document
it is, and holds one hash over everything that made the statistics,
composed from the aggregation's hash and the statistics settings."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from cil_regionalization.leaves import canonical_digest
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    StatsConfig,
    run_pipeline,
)
from tests.integration.test_montecarlo_pipeline import (
    _LEVELS,
    _build_tree,
    _pipeline_cfg,
    _weights_artifact,
)
from tests.integration.test_weight_share_statistics import (
    TestSharePerStatistic as _Shares,
)
from tests.integration.weights_tables import write_table
from tests import under_disk


@pytest.fixture
def weights_dir(tmp_path):
    return _weights_artifact(tmp_path, ["T1", "T2"])


def _document(path: Path) -> dict:
    return json.loads(path.read_text())


def _statistics(out: Path, stem: str = "statistics") -> dict:
    return _document(out / f"{stem}.manifest.json")


def _leaves(out: Path) -> dict:
    return _document(out / "leaves" / "statistics.leaves.manifest.json")


def _record_of(path: Path, folder: Path) -> dict:
    return {
        "file": path.relative_to(folder).as_posix(),
        "size": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _raw(weights_dir, tree, out, **output) -> dict:
    raw = _pipeline_cfg(weights_dir, tree, out, levels=_LEVELS).model_dump()
    raw["output"].update(output)
    raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": 1}}
    return raw


def _run(raw: dict, **kwargs):
    return run_pipeline(MonteCarloPipelineConfig.model_validate(raw), **kwargs)


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "tree"
    _build_tree(root, _LEVELS)
    return root


class TestWhatMadeTheStatistics:
    def test_a_run_without_leaves_records_the_identity_its_leaves_would_have(
        self, tmp_path, weights_dir, tree
    ):
        """It went red with no identity in the statistics manifest."""
        _run(_raw(weights_dir, tree, tmp_path / "bare"))
        _run(_raw(weights_dir, tree, tmp_path / "kept", write_leaves=True))
        bare, kept = _statistics(tmp_path / "bare"), _leaves(tmp_path / "kept")
        assert bare["aggregation"] == kept["aggregation"]
        assert bare["aggregation_digest"] == kept["aggregation_digest"]
        assert bare["aggregation_digest"] == canonical_digest(bare["aggregation"])
        assert bare["paths"] == kept["paths"]
        assert bare["group_col"] is None

    def test_a_reduce_records_the_identity_of_the_leaves_it_pooled(
        self, tmp_path, weights_dir
    ):
        _, out = _Shares._run(tmp_path, weights_dir, route="two")
        reduced, leaves = _statistics(out, "again"), _leaves(out)
        assert reduced["aggregation"] == leaves["aggregation"]
        assert reduced["aggregation_digest"] == leaves["aggregation_digest"]
        # where the aggregate read from is the leaves manifest's to say
        assert "paths" not in reduced

    def test_a_run_without_weights_records_an_identity_without_them(
        self, tmp_path, tree
    ):
        raw = _raw(None, tree, tmp_path / "out")
        raw.pop("weights")
        raw["stats"]["model_dims"] = None
        _run(raw)
        manifest = _statistics(tmp_path / "out")
        assert "weight" not in manifest["aggregation"]
        assert "artifact" not in manifest["aggregation"]
        assert manifest["aggregation_digest"] == canonical_digest(
            manifest["aggregation"]
        )
        assert manifest["paths"] == {"tree_root": under_disk(tree)}


class TestEveryFileItNames:
    def test_the_statistics_file_by_its_size_and_hash(
        self, tmp_path, weights_dir, tree
    ):
        """It went red with the file named by nothing but its stem."""
        out = tmp_path / "out"
        _run(_raw(weights_dir, tree, out, write_reduced=True))
        manifest = _statistics(out)
        assert manifest["statistics"] == _record_of(out / "statistics.parquet", out)
        assert manifest["reduced"] == _record_of(
            out / "statistics.reduced.parquet", out
        )

    def test_a_reduce_names_its_statistics_file(self, tmp_path, weights_dir):
        _, out = _Shares._run(tmp_path, weights_dir, route="two")
        manifest = _statistics(out, "again")
        assert manifest["statistics"] == _record_of(out / "again.parquet", out)
        assert manifest["reduced"] is None

    def test_a_file_that_is_not_the_one_named_shows(self, tmp_path, weights_dir, tree):
        """As a run that dies between its two writes leaves the new
        statistics beside the old manifest."""
        out = tmp_path / "out"
        _run(_raw(weights_dir, tree, out))
        before = _statistics(out)["statistics"]
        raw = _raw(weights_dir, tree, tmp_path / "other")
        raw["stats"]["quantiles"] = [0.5]
        _run(raw)
        (tmp_path / "other" / "statistics.parquet").replace(out / "statistics.parquet")
        assert _record_of(out / "statistics.parquet", out) != before

    def test_a_leaf_file_of_a_run_without_weights_by_its_size_and_hash(
        self, tmp_path, tree
    ):
        raw = _raw(None, tree, tmp_path / "out", write_leaves=True)
        raw.pop("weights")
        raw["stats"]["model_dims"] = None
        _run(raw)
        out = tmp_path / "out"
        entries = _statistics(out)["leaves"]
        assert len(entries) == 6
        for entry in entries:
            path = out / entry["output"]["file"]
            assert entry["output"] == _record_of(path, out)


class TestTheVersion:
    def test_every_statistics_manifest_says_its_version(self, tmp_path, weights_dir):
        from cil_regionalization.manifest import STATISTICS_MANIFEST_VERSION

        _, out = _Shares._run(tmp_path, weights_dir, route="two")
        assert _statistics(out, "again")["manifest_version"] == (
            STATISTICS_MANIFEST_VERSION
        )
        one, _ = _Shares._run(tmp_path, weights_dir, route="one")
        assert _statistics(tmp_path / "one")["manifest_version"] == (
            STATISTICS_MANIFEST_VERSION
        )

    def test_the_leaves_manifest_keeps_its_layout_version_apart(
        self, tmp_path, weights_dir
    ):
        """A change to what the manifest holds does not touch the leaf
        files, so their layout's version stays."""
        from cil_regionalization import leaves as leaf_format

        _, out = _Shares._run(tmp_path, weights_dir, route="two")
        leaves = _leaves(out)
        assert leaves["manifest_version"] == leaf_format.MANIFEST_VERSION
        assert leaves["format_version"] == leaf_format.FORMAT_VERSION == 6


class TestWhatMadeTheStatisticsInOneHash:
    def test_it_is_the_aggregation_hash_with_the_statistics_settings(
        self, tmp_path, weights_dir, tree
    ):
        out = tmp_path / "out"
        raw = _raw(weights_dir, tree, out)
        _run(raw)
        manifest = _statistics(out)
        identity = manifest["statistics_identity"]
        assert identity["aggregation_digest"] == manifest["aggregation_digest"]
        assert identity["stats"] == StatsConfig.model_validate(raw["stats"]).identity()
        assert manifest["statistics_digest"] == canonical_digest(identity)

    @pytest.mark.parametrize("warming", [False, True])
    def test_every_setting_a_config_gives_is_in_it(self, warming):
        """Walked over the fields of the settings' own model, so a field
        added later is in it with nothing to list. A file it names is in
        it by its hash beside it, and not by its path."""
        raw = {
            "sample_dims": ["kumquat", "zeppelin"],
            "model_dims": ["zeppelin"],
            "time_col": "year",
            "quantile_method": "lower_step",
            "summation": "fast",
            "time_reduction": "window_mean",
            "windows": [[2050, 2051]],
            "quantiles": [0.5],
            "include_n_members": True,
            "model_weights": "/nowhere/weights.tsv",
            "model_weight_level": "zeppelin",
        }
        if warming:
            # model weights and warming levels do not go together
            for name in ("model_weights", "model_weight_level"):
                raw.pop(name)
            raw["windows"] = []
            raw["warming_levels"] = {
                "gmst": "/nowhere/gmst.csv",
                "member": ["zeppelin"],
                "reference_period": [1986, 2005],
                "offset": 0.61,
                "half_width": 0.25,
                "smoothing": "unknown",
                "join": "declared",
                "periods": [
                    {
                        "gmst_span": [2040, 2059],
                        "impact_span": [2040, 2059],
                        "levels": [2.0],
                    }
                ],
            }
        stats = StatsConfig.model_validate(raw)
        identity = stats.identity()
        assert "/nowhere" not in json.dumps(identity)
        for name in StatsConfig.model_fields:
            if getattr(stats, name) is None or name == "model_weights":
                assert name not in identity, name
            else:
                assert name in identity, name
        if warming:
            for name in type(stats.warming_levels).model_fields:
                assert (name in identity["warming_levels"]) == (name != "gmst"), name

    def test_two_runs_that_differ_in_a_setting_differ(
        self, tmp_path, weights_dir, tree
    ):
        _run(_raw(weights_dir, tree, tmp_path / "a"))
        raw = _raw(weights_dir, tree, tmp_path / "b")
        raw["stats"]["quantiles"] = [0.5]
        _run(raw)
        a, b = _statistics(tmp_path / "a"), _statistics(tmp_path / "b")
        assert a["aggregation_digest"] == b["aggregation_digest"]
        assert a["statistics_digest"] != b["statistics_digest"]

    def test_both_routes_record_one_identity(self, tmp_path, weights_dir):
        """Stage 'all' and a reduce over the same leaves, with the same
        settings, made the same statistics."""
        _Shares._run(tmp_path, weights_dir, route="one")
        _Shares._run(tmp_path, weights_dir, route="two")
        one = _statistics(tmp_path / "one")
        two = _statistics(tmp_path / "two", "again")
        assert one["statistics_digest"] == two["statistics_digest"]

    def test_a_reduce_of_fewer_leaves_differs(self, tmp_path, weights_dir):
        _Shares._run(tmp_path, weights_dir, route="two")
        raw = _raw(weights_dir, tmp_path / "tree", tmp_path / "two", write_leaves=True)
        raw["policies"] = {"on_absent_from_data": "skip"}
        raw["stats"]["include_n_members"] = True
        raw["output"].update(stem="fewer", leaves_stem="statistics")
        raw["tree"]["exclude"] = [["k1", "*"]]
        _run(raw, stage="reduce")
        all_six = _statistics(tmp_path / "two", "again")
        fewer = _statistics(tmp_path / "two", "fewer")
        assert fewer["aggregation_digest"] == all_six["aggregation_digest"]
        assert fewer["statistics_digest"] != all_six["statistics_digest"]


def _without_basis(weights_dir: Path, target: str) -> None:
    """The weights with no raw basis behind ``target``, as a target fed
    by the area fallback alone has none."""
    path = weights_dir / "weights.parquet"
    frame = pd.read_parquet(path)
    frame.loc[frame["target_id"] == target, "area_raw"] = 0.0
    write_table(weights_dir, frame)


class TestTargetsMeasuredByTheirWeights:
    def test_both_manifests_name_them(self, tmp_path, weights_dir, tree):
        """It went red with nothing naming T2, whose share of 1 is a
        share of its weights."""
        _without_basis(weights_dir, "T2")
        out = tmp_path / "out"
        _run(_raw(weights_dir, tree, out, write_leaves=True))
        assert _statistics(out)["target_coverage"]["measured_by_weights"] == {
            "count": 1,
            "ids": [["T2"]],
        }
        assert _leaves(out)["target_coverage"]["measured_by_weights"] == [["T2"]]

    def test_with_a_basis_behind_every_target_they_name_none(
        self, tmp_path, weights_dir, tree
    ):
        out = tmp_path / "out"
        _run(_raw(weights_dir, tree, out, write_leaves=True))
        assert _statistics(out)["target_coverage"]["measured_by_weights"] == {
            "count": 0,
            "ids": [],
        }
        assert _leaves(out)["target_coverage"]["measured_by_weights"] == []
