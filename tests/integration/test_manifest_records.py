"""What a run's manifests hold of its leaves. A leaf's record lists the
targets it leaves out and counts those with no basis in any of its
years, and holds no share, since a share is taken over the years of a
window, which the aggregate does not know. Where a leaves manifest is
written, the statistics manifest names it by path and hash and keeps
only what is of its own run."""

from __future__ import annotations

import hashlib
import json
import logging

import pandas as pd
import pytest

from cil_regionalization import leaves as leaf_format
from cil_regionalization.leaves import read_leaf_footer
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from tests.integration.test_montecarlo_pipeline import (
    _LEVELS,
    _build_tree,
    _leaves_manifest,
    _pipeline_cfg,
    _weights_artifact,
)
from tests.integration.test_weight_share_statistics import (
    TestSharePerStatistic as _Shares,
    _edit,
    _without,
)

# T2 has no value in 2080, and its basis in every other year
OUTSIDE = [("k0/z0/damages.parquet", _without("u2", 2080))]
# u2 is the only unit of T2, so without it T2 has no basis in any year
NO_BASIS = [("k0/z0/damages.parquet", _without("u2"))]


@pytest.fixture
def weights_dir(tmp_path):
    return _weights_artifact(tmp_path, ["T1", "T2"])


def _statistics_manifest(out, stem="statistics") -> dict:
    return json.loads((out / f"{stem}.manifest.json").read_text())


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _records(out) -> dict:
    return {
        tuple(e["leaf"]): e["target_coverage"] for e in _leaves_manifest(out)["leaves"]
    }


class TestALeafsRecord:
    def test_it_lists_the_targets_left_out_and_holds_no_share(
        self, tmp_path, weights_dir
    ):
        """It went red with each leaf listing every target below a share
        of 1 over all its years, a year outside the window included."""
        _, out = _Shares._run(tmp_path, weights_dir, OUTSIDE, windows=[[2050, 2051]])
        for record in _records(out).values():
            assert sorted(record) == ["left_out", "n_without_basis"]
            assert record["n_without_basis"] == 0

    def test_it_counts_the_targets_with_no_basis_in_any_year(
        self, tmp_path, weights_dir
    ):
        """T1 keeps u1, so it is on part of its basis and is not counted.
        It went red with no count."""
        _, out = _Shares._run(tmp_path, weights_dir, NO_BASIS)
        counts = {leaf: r["n_without_basis"] for leaf, r in _records(out).items()}
        assert counts == {leaf: int(leaf == ("k0", "z0")) for leaf in counts}

    def test_a_run_without_leaves_keeps_its_records(self, tmp_path, weights_dir):
        tree, out = tmp_path / "tree", tmp_path / "out"
        _build_tree(tree, _LEVELS)
        _edit(tree, *NO_BASIS[0])
        raw = _pipeline_cfg(weights_dir, tree, out, levels=_LEVELS).model_dump()
        raw["policies"] = {"on_absent_from_data": "skip"}
        run_pipeline(MonteCarloPipelineConfig.model_validate(raw))
        manifest = _statistics_manifest(out)
        assert manifest["leaves_manifest"] is None and "leaf_runs" not in manifest
        assert len(manifest["leaves"]) == 6
        for entry in manifest["leaves"]:
            assert sorted(entry["target_coverage"]) == ["left_out", "n_without_basis"]
            assert "worker_peak_gb" in entry and "coverage" in entry


class TestTheStatisticsManifest:
    def test_the_reduce_names_the_leaves_manifest_and_copies_none_of_it(
        self, tmp_path, weights_dir
    ):
        """It went red with every leaf entry copied whole."""
        _, out = _Shares._run(tmp_path, weights_dir, route="two")
        manifest = _statistics_manifest(out, "again")
        leaves = out / "leaves" / "statistics.leaves.manifest.json"
        assert "leaves" not in manifest
        assert manifest["leaves_manifest"] == f"leaves/{leaves.name}"
        assert manifest["leaves_manifest_sha256"] == _sha256(leaves)
        assert manifest["n_leaves"] == 6
        assert manifest["leaves_left_out"] == []

    def test_a_run_that_writes_leaves_names_them_and_keeps_its_own(
        self, tmp_path, weights_dir
    ):
        """What the run alone knows of each leaf, the rows it reduced to
        and the memory its worker took, stays. It went red with every
        leaf entry copied whole and the leaves manifest named by path
        alone."""
        _, out = _Shares._run(tmp_path, weights_dir)
        manifest = _statistics_manifest(out)
        leaves = out / "leaves" / "statistics.leaves.manifest.json"
        assert "leaves" not in manifest
        assert manifest["leaves_manifest"] == f"leaves/{leaves.name}"
        assert manifest["leaves_manifest_sha256"] == _sha256(leaves)
        assert manifest["n_leaves"] == 6
        runs = manifest["leaf_runs"]
        assert [tuple(r["leaf"]) for r in runs] == list(_records(out))
        assert all(
            sorted(r) == ["leaf", "rows_reduced", "worker_peak_gb"] for r in runs
        )


class TestThePrintedLine:
    @staticmethod
    def _said(caplog, tmp_path, weights_dir, edits) -> str:
        with caplog.at_level(logging.WARNING):
            _Shares._run(tmp_path, weights_dir, edits, windows=[[2050, 2051]])
        return " ".join(r.getMessage() for r in caplog.records)

    def test_a_leaf_says_no_share(self, caplog, tmp_path, weights_dir):
        """It went red with the line saying T1 and T2 rest on part of
        their basis, from 2080, a year the window does not take."""
        assert "rest on part" not in self._said(caplog, tmp_path, weights_dir, OUTSIDE)

    def test_a_target_with_no_basis_in_any_year_is_said(
        self, caplog, tmp_path, weights_dir
    ):
        said = self._said(caplog, tmp_path, weights_dir, NO_BASIS)
        assert "1 of 6 leaves: 1 have no area_raw in any year" in said
        assert "rest on part" not in said


class TestTheFormat:
    def test_leaves_are_written_in_version_6(self, tmp_path, weights_dir):
        _, out = _Shares._run(tmp_path, weights_dir)
        manifest = _leaves_manifest(out)
        assert manifest["format_version"] == 6
        entry = manifest["leaves"][0]
        assert read_leaf_footer(out / "leaves" / entry["file"])["format_version"] == 6

    def test_a_reduce_reads_version_4_leaves_and_their_lists(
        self, tmp_path, weights_dir, monkeypatch
    ):
        """Leaves written in version 4, whose records list their partial
        targets, are reduced to the statistics of version 5 leaves. It
        went red with version 5 refused or not written."""
        statistics = {}
        for version in (4, 5):
            with monkeypatch.context() as patched:
                patched.setattr(leaf_format, "FORMAT_VERSION", version)
                _Shares._run(tmp_path / f"v{version}", weights_dir, NO_BASIS)
            out = tmp_path / f"v{version}" / "one"
            path = out / "leaves" / "statistics.leaves.manifest.json"
            manifest = json.loads(path.read_text())
            assert manifest["format_version"] == version
            if version == 4:
                # as version 4 wrote them
                for entry in manifest["leaves"]:
                    entry["target_coverage"].pop("n_without_basis", None)
                    entry["target_coverage"]["partial"] = [[["T2"], 0.0]]
                path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
            raw = _pipeline_cfg(
                weights_dir, tmp_path / f"v{version}" / "tree", out, levels=_LEVELS
            ).model_dump()
            raw["policies"] = {"on_absent_from_data": "skip"}
            raw["stats"]["include_n_members"] = True
            raw["output"].update(
                write_leaves=True, stem="again", leaves_stem="statistics"
            )
            raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": 1}}
            cfg = MonteCarloPipelineConfig.model_validate(raw)
            statistics[version] = run_pipeline(cfg, stage="reduce").stats
        assert len(statistics[5]) > 0
        pd.testing.assert_frame_equal(statistics[4], statistics[5], check_exact=True)
