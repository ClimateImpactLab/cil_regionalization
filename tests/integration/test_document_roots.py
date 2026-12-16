"""A document names its roots once and holds no absolute path below
them, so two runs under two roots write documents that compare."""

from __future__ import annotations

import hashlib
import itertools
import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from cil_regionalization import leaves as leaf_format
from cil_regionalization.manifest import STATISTICS_MANIFEST_VERSION, compare_manifests
from cil_regionalization.pipelines import montecarlo
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from tests import absolute, from_the_disk
from tests.integration.test_combine import (
    _artifact,
    _combine,
    _combine_raw,
    _manifest,
    _model_weights,
    _tree,
)
from tests.integration.test_combine import _leaves as _aggregated
from tests.integration.test_montecarlo_pipeline import (
    _LEVELS,
    _last_first_waves,
    _pipeline_cfg,
)

PLAN_ORDER = [list(values) for values in itertools.product(*_LEVELS.values())]


def _two(tmp_path: Path) -> Path:
    """One tree and one weights folder under two folders laid out the
    same, and where the weights are below each."""
    one = tmp_path / "one"
    below = _artifact(one / "w", ["T1", "T2"]).relative_to(one)
    _tree(one / "tree")
    shutil.copytree(one, tmp_path / "two")
    return below


def _cfg(folder: Path, below: Path, *, write_leaves=True, n_workers=1):
    raw = _pipeline_cfg(
        folder / below,
        folder / "tree",
        folder / "out",
        levels=_LEVELS,
        n_workers=n_workers,
    ).model_dump()
    raw["roots"] = {"data": str(folder)}
    raw["output"].update(write_leaves=write_leaves, stem="run")
    raw["reduce"] = {"pandas": {"memory_gb": 1.0}}
    return MonteCarloPipelineConfig.model_validate(raw)


def _leaves(folder: Path) -> dict:
    return json.loads(
        (folder / "out" / "leaves" / "run.leaves.manifest.json").read_text()
    )


def _statistics(folder: Path) -> dict:
    return json.loads((folder / "out" / "run.manifest.json").read_text())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestTwoFolders:
    """The clause itself: one config run under two folders laid out the
    same, each declared as the value of one root."""

    def test_their_documents_compare_but_for_the_roots(self, tmp_path):
        """Went red with every path written from the root of the disk."""
        below = _two(tmp_path)
        for name in ("one", "two"):
            run_pipeline(_cfg(tmp_path / name, below, n_workers=2))
        leaves = {name: _leaves(tmp_path / name) for name in ("one", "two")}
        statistics = {name: _statistics(tmp_path / name) for name in ("one", "two")}
        for documents in (leaves, statistics):
            assert documents["one"].pop("roots") == {"data": str(tmp_path / "one")}
            assert documents["two"].pop("roots") == {"data": str(tmp_path / "two")}
        assert compare_manifests(leaves["one"], leaves["two"]).differences == ()
        # the statistics manifest names the leaves manifest by the hash of
        # its file too, whose bytes hold the root's value
        assert compare_manifests(statistics["one"], statistics["two"]).differences == (
            "leaves_manifest_sha256",
        )

    def test_each_names_its_leaves_manifest_by_the_same_hash(self, tmp_path):
        """The hash of what the leaves manifest says, beside the hash
        of its file, which holds the root's value. Went red with the
        file's hash alone."""
        below = _two(tmp_path)
        for name in ("one", "two"):
            run_pipeline(_cfg(tmp_path / name, below, n_workers=2))
        one, two = _statistics(tmp_path / "one"), _statistics(tmp_path / "two")
        assert one["leaves_manifest_content_sha256"] == leaf_format.content_sha256(
            _leaves(tmp_path / "one")
        )
        assert (
            one["leaves_manifest_content_sha256"]
            == two["leaves_manifest_content_sha256"]
        )
        for name, statistics in (("one", one), ("two", two)):
            assert statistics["leaves_manifest_sha256"] == _sha256(
                tmp_path / name / "out" / statistics["leaves_manifest"]
            )
        assert one["leaves_manifest_sha256"] != two["leaves_manifest_sha256"]
        assert compare_manifests(one, two, across_machines=True).equal

    def test_across_machines_they_are_equal_with_their_roots_in(self, tmp_path):
        """Went red with the table of roots judged across machines."""
        below = _two(tmp_path)
        for name in ("one", "two"):
            run_pipeline(_cfg(tmp_path / name, below, n_workers=2))
        one, two = _leaves(tmp_path / "one"), _leaves(tmp_path / "two")
        assert compare_manifests(one, two).differences == ("roots.data",)
        across = compare_manifests(one, two, across_machines=True)
        assert across.equal
        assert ("roots", one["roots"], two["roots"]) in across.machine

    def test_a_leaf_file_says_nothing_of_the_machine(self, tmp_path):
        """Went red with the footer's sources from the root of the disk,
        which made a leaf's bytes those of its folder."""
        below = _two(tmp_path)
        for name in ("one", "two"):
            run_pipeline(_cfg(tmp_path / name, below))
        one, two = _leaves(tmp_path / "one"), _leaves(tmp_path / "two")
        assert [e["sha256"] for e in one["leaves"]] == [
            e["sha256"] for e in two["leaves"]
        ]
        entry = one["leaves"][0]
        leaf = tmp_path / "one" / "out" / "leaves" / entry["file"]
        footer = json.loads(pq.read_metadata(leaf).metadata[leaf_format.LEAF_KEY])
        assert footer["format_version"] == leaf_format.FORMAT_VERSION == 6
        assert footer["sources"] == [
            {"root": "data", "path": "tree/k0/z0/damages.parquet"}
        ]
        assert entry["sources"] == footer["sources"]


class TestNothingBelowIsAbsolute:
    def test_a_run_that_writes_its_leaves(self, tmp_path):
        below = _two(tmp_path)
        run_pipeline(_cfg(tmp_path / "one", below))
        leaves, statistics = _leaves(tmp_path / "one"), _statistics(tmp_path / "one")
        assert absolute(leaves) == [] and absolute(statistics) == []
        assert leaves["paths"]["tree_root"] == {"root": "data", "path": "tree"}
        assert leaves["paths"]["weights_dir"] == {"root": "data", "path": str(below)}
        # what the run wrote is named from the document's own folder
        assert statistics["leaves_manifest"] == "leaves/run.leaves.manifest.json"
        assert statistics["leaves_manifest_sha256"] == _sha256(
            tmp_path / "one" / "out" / statistics["leaves_manifest"]
        )

    def test_a_run_that_writes_no_leaves(self, tmp_path):
        below = _two(tmp_path)
        run_pipeline(_cfg(tmp_path / "one", below, write_leaves=False))
        statistics = _statistics(tmp_path / "one")
        assert absolute(statistics) == []
        assert statistics["leaves"][0]["path"] == {
            "root": "data",
            "path": "tree/k0/z0/damages.parquet",
        }

    def test_a_reduce_names_the_leaves_manifest_and_copies_no_path(self, tmp_path):
        """Went red with the leaves manifest's paths copied into the
        reduce's own document."""
        below = _two(tmp_path)
        cfg = _cfg(tmp_path / "one", below)
        run_pipeline(cfg, stage="aggregate")
        run_pipeline(cfg, stage="reduce")
        statistics = _statistics(tmp_path / "one")
        assert absolute(statistics) == []
        assert "paths" not in statistics
        assert statistics["leaves_manifest"] == "leaves/run.leaves.manifest.json"
        assert statistics[
            "leaves_manifest_content_sha256"
        ] == leaf_format.content_sha256(_leaves(tmp_path / "one"))
        assert statistics["manifest_version"] == 3

    def test_a_reduce_reads_a_leaves_manifest_of_version_2(self, tmp_path):
        """Leaves written before, whose manifest names every path from
        the root of the disk and has no table of roots."""
        below = _two(tmp_path)
        cfg = _cfg(tmp_path / "one", below)
        run_pipeline(cfg, stage="aggregate")
        path = tmp_path / "one" / "out" / "leaves" / "run.leaves.manifest.json"
        document = json.loads(path.read_text())
        assert document["manifest_version"] == 3
        document = from_the_disk(document)
        document["manifest_version"] = 2
        assert absolute(document) != []
        path.write_text(json.dumps(document, indent=2, sort_keys=True))
        run_pipeline(cfg, stage="reduce")
        statistics = _statistics(tmp_path / "one")
        assert absolute(statistics) == [] and statistics["n_leaves"] == 6


class TestTheNotesOfAReduce:
    """A reduce notes a path that moved since the leaves were written,
    and its notes are kept in its document."""

    def test_one_place_under_another_name_is_no_note(self, tmp_path):
        """Went red with the root's name compared, which noted weights
        and a tree that had not moved."""
        below = _two(tmp_path)
        cfg = _cfg(tmp_path / "one", below)
        run_pipeline(cfg, stage="aggregate")
        raw = cfg.model_dump()
        raw["roots"] = {"other": str(tmp_path / "one")}
        run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="reduce")
        assert _statistics(tmp_path / "one")["notes"] == []

    def test_a_place_under_no_root_is_said_and_not_given(self, tmp_path):
        """Leaves written before, whose manifest names the weights from
        the root of the disk, at a place no root of the reduce holds. It
        went red with that place written into the note."""
        below = _two(tmp_path)
        cfg = _cfg(tmp_path / "one", below)
        run_pipeline(cfg, stage="aggregate")
        path = tmp_path / "one" / "out" / "leaves" / "run.leaves.manifest.json"
        document = from_the_disk(json.loads(path.read_text()))
        document["manifest_version"] = 2
        document["paths"]["weights_dir"] = "/nowhere/weights"
        path.write_text(json.dumps(document, indent=2, sort_keys=True))
        with pytest.warns(UserWarning, match="weights_dir was a place under no root"):
            run_pipeline(cfg, stage="reduce")
        statistics = _statistics(tmp_path / "one")
        assert statistics["notes"] == [
            "weights_dir was a place under no root the config declares when "
            f"the leaves were written and is '{below} under the root data' in "
            "the config. Paths are recorded and not compared."
        ]

    def test_weights_that_are_gone_are_said_under_their_root(self, tmp_path):
        """Went red with the whole path in the note's text."""
        below = _two(tmp_path)
        cfg = _cfg(tmp_path / "one", below)
        run_pipeline(cfg, stage="aggregate")
        shutil.rmtree(tmp_path / "one" / below)
        with pytest.warns(UserWarning, match="the weights artifact is not at"):
            run_pipeline(cfg, stage="reduce")
        notes = _statistics(tmp_path / "one")["notes"]
        assert len(notes) == 1 and str(tmp_path) not in notes[0]
        assert f"is not at '{below} under the root data'." in notes[0]


class TestTheOrderOfTheLeaves:
    """A document lists its leaves in the plan's order, whatever order
    they finished in."""

    def test_a_run_that_writes_no_leaves(self, tmp_path, monkeypatch):
        """Went red with the leaves in the order they finished."""
        below = _two(tmp_path)
        monkeypatch.setattr(montecarlo, "run_in_waves", _last_first_waves)
        run_pipeline(_cfg(tmp_path / "one", below, write_leaves=False, n_workers=2))
        statistics = _statistics(tmp_path / "one")
        assert [entry["leaf"] for entry in statistics["leaves"]] == PLAN_ORDER

    def test_a_run_that_writes_its_leaves(self, tmp_path, monkeypatch):
        below = _two(tmp_path)
        monkeypatch.setattr(montecarlo, "run_in_waves", _last_first_waves)
        run_pipeline(_cfg(tmp_path / "one", below, n_workers=2))
        statistics = _statistics(tmp_path / "one")
        assert [entry["leaf"] for entry in statistics["leaf_runs"]] == PLAN_ORDER


class TestACombination:
    def test_its_document_names_the_roots_of_its_inputs(self, tmp_path):
        """Two inputs under two roots and a table of model weights under
        a third. Went red with each named from the root of the disk."""
        weights = _artifact(tmp_path / "w", ["T1", "T2"])
        a = _aggregated(tmp_path / "first", "a", weights)
        b = _aggregated(tmp_path / "second", "b", weights, scale=3.0, offset=5.0)
        (tmp_path / "third").mkdir()
        raw = _combine_raw(
            tmp_path,
            [("a", a), ("b", b)],
            op="difference",
            stats=_model_weights(tmp_path / "third"),
        )
        raw["roots"] = {
            name: str(tmp_path / name) for name in ("first", "second", "third")
        }
        _combine(raw)
        manifest = _manifest(tmp_path)
        assert absolute(manifest) == []
        assert manifest["roots"] == raw["roots"]
        assert [i["leaves_manifest"] for i in manifest["combine"]["inputs"]] == [
            {"root": "first", "path": "a/leaves/a.leaves.manifest.json"},
            {"root": "second", "path": "b/leaves/b.leaves.manifest.json"},
        ]
        weights_table = {"root": "third", "path": "model_weights.tsv"}
        assert manifest["model_weights"] == weights_table
        assert manifest["model_weights_record"]["path"] == weights_table
        assert manifest["manifest_version"] == STATISTICS_MANIFEST_VERSION == 3


class TestWhatACombinationIsMadeOf:
    """A combined run names each input by the hash of what its leaves
    manifest says, and its identity is made of those."""

    @staticmethod
    def _inputs(tmp_path: Path) -> Path:
        """One weights folder and the trees of two inputs under two
        folders laid out the same, and where the weights are below
        each."""
        one = tmp_path / "one"
        below = _artifact(one / "w", ["T1", "T2"]).relative_to(one)
        _tree(one / "a_tree")
        _tree(one / "b_tree", scale=3.0, offset=5.0)
        shutil.copytree(one, tmp_path / "two")
        return below

    @staticmethod
    def _combined(folder: Path, below: Path, workers: int) -> dict:
        inputs = []
        for name in ("a", "b"):
            raw = _pipeline_cfg(
                folder / below, folder / f"{name}_tree", folder / name, levels=_LEVELS
            ).model_dump()
            raw["roots"] = {"data": str(folder)}
            raw["output"].update(write_leaves=True, stem=name)
            raw["run"]["n_workers"] = workers
            run_pipeline(MonteCarloPipelineConfig.model_validate(raw))
            inputs.append(
                (name, folder / name / "leaves" / f"{name}.leaves.manifest.json")
            )
        raw = _combine_raw(folder, inputs, op="difference")
        raw["roots"] = {"data": str(folder)}
        _combine(raw)
        return _manifest(folder)

    def test_its_identity_does_not_move_with_how_its_inputs_were_aggregated(
        self, tmp_path
    ):
        """One process and then two, under two folders. The leaves
        manifest records the processes, so the hash of its file moves
        and the hash of what it says does not. Went red with the
        identity made of the file's hash, which gave two combined runs
        of the same leaves two identities."""
        below = self._inputs(tmp_path)
        one = self._combined(tmp_path / "one", below, workers=1)
        two = self._combined(tmp_path / "two", below, workers=2)
        for a, b in zip(one["combine"]["inputs"], two["combine"]["inputs"]):
            assert a["leaves_manifest_sha256"] != b["leaves_manifest_sha256"]
            assert (
                a["leaves_manifest_content_sha256"]
                == b["leaves_manifest_content_sha256"]
            )
        assert one["combine"]["digest"] == two["combine"]["digest"]
        assert one["statistics_digest"] == two["statistics_digest"]
        assert one["statistics"]["sha256"] == two["statistics"]["sha256"]
        assert compare_manifests(one, two, across_machines=True).equal

    def test_its_identity_moves_with_what_an_input_says(self, tmp_path):
        below = self._inputs(tmp_path)
        shutil.rmtree(tmp_path / "two" / "b_tree")
        _tree(tmp_path / "two" / "b_tree", scale=4.0, offset=5.0)
        one = self._combined(tmp_path / "one", below, workers=1)
        other = self._combined(tmp_path / "two", below, workers=1)
        assert (
            one["combine"]["inputs"][0]["leaves_manifest_content_sha256"]
            == other["combine"]["inputs"][0]["leaves_manifest_content_sha256"]
        )
        assert one["combine"]["digest"] != other["combine"]["digest"]
        assert one["statistics_digest"] != other["statistics_digest"]

    def test_its_identity_is_of_the_inputs_signs_and_what_they_say(self, tmp_path):
        from cil_regionalization.leaves import canonical_digest

        below = self._inputs(tmp_path)
        record = self._combined(tmp_path / "one", below, workers=1)["combine"]
        assert record["digest"] == canonical_digest(
            {
                "op": "difference",
                "members": "same",
                "inputs": [
                    [entry["sign"], entry["leaves_manifest_content_sha256"]]
                    for entry in record["inputs"]
                ],
            }
        )
