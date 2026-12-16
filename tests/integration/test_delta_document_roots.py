"""The delta path's three documents name their roots once and hold no
path from the root of the disk below them."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from cil_regionalization import leaves as leaf_format
from cil_regionalization.manifest import compare_manifests
from cil_regionalization.pipelines import delta
from tests import absolute, from_the_disk
from tests.integration.test_delta_leaf import config
from tests.integration.test_delta_mixture import refused
from tests.integration.test_delta_plan import build
from tests.integration.test_delta_total import made, total_config, two_runs


def _under(folder: Path, name: str = "data") -> dict:
    """The config of `build` under ``folder``, with that folder as its
    one root."""
    raw = build(made(folder))
    raw["roots"] = {name: str(folder)}
    return raw


def _leaves_path(folder: Path) -> Path:
    return folder / "out" / "leaves" / "delta.leaves.manifest.json"


def _leaves(folder: Path) -> dict:
    return json.loads(_leaves_path(folder).read_text())


def _statistics(folder: Path) -> dict:
    return json.loads((folder / "out" / "delta.manifest.json").read_text())


def _as_format_1(path: Path) -> None:
    """Rewrite the leaves manifest at ``path`` as one written before:
    every path from the root of the disk, no table of roots, format 1."""
    document = from_the_disk(json.loads(path.read_text()))
    document["format"] = 1
    assert absolute(document) != []
    path.write_text(json.dumps(document, indent=2, sort_keys=True))


class TestARun:
    def test_its_two_documents_name_their_roots(self, tmp_path):
        """Went red with every path the run read written from the root
        of the disk."""
        folder = tmp_path / "one"
        raw = _under(folder)
        delta.run_delta(config(raw), stage="all")
        leaves, statistics = _leaves(folder), _statistics(folder)
        assert absolute(leaves) == [] and absolute(statistics) == []
        assert leaves["roots"] == statistics["roots"] == {"data": str(folder)}
        for tree in ("gradient", "central"):
            assert leaves["trees"][tree]["root"] == {"root": "data", "path": tree}
        assert leaves["weights"]["dir"] == {
            "root": "data",
            "path": Path(raw["weights"]["dir"]).relative_to(folder).as_posix(),
        }
        assert {join["name"]: join["path"] for join in leaves["joins"]} == {
            join["name"]: {
                "root": "data",
                "path": Path(join["path"]).relative_to(folder).as_posix(),
            }
            for join in raw["join"]
        }
        assert statistics["model_weights"]["path"] == {
            "root": "data",
            "path": "models.tsv",
        }
        assert leaves["format"] == delta.LEAVES_FORMAT == 2
        assert statistics["format"] == delta.STATISTICS_FORMAT == 2

    def test_under_two_folders_its_documents_compare_but_for_the_roots(self, tmp_path):
        """One run under two folders laid out the same. Went red with
        the paths from the root of the disk, and with the seconds each
        leaf took."""
        one, two = tmp_path / "one", tmp_path / "two"
        raw = _under(one)
        shutil.copytree(one, two)
        delta.run_delta(config(raw), stage="all")
        delta.run_delta(
            config(json.loads(json.dumps(raw).replace(str(one), str(two)))),
            stage="all",
        )
        leaves = {folder.name: _leaves(folder) for folder in (one, two)}
        statistics = {folder.name: _statistics(folder) for folder in (one, two)}
        for documents in (leaves, statistics):
            assert documents["one"].pop("roots") == {"data": str(one)}
            assert documents["two"].pop("roots") == {"data": str(two)}
        assert compare_manifests(leaves["one"], leaves["two"]).differences == ()
        assert compare_manifests(statistics["one"], statistics["two"]).differences == ()

    def test_its_statistics_name_the_leaves_manifest_by_what_it_says(self, tmp_path):
        """Beside the size and the hash of its file, whose bytes hold
        the root's value and the seconds each leaf took. Went red with
        the file's alone, which set two runs' statistics apart."""
        one, two = tmp_path / "one", tmp_path / "two"
        raw = _under(one)
        shutil.copytree(one, two)
        delta.run_delta(config(raw), stage="all")
        delta.run_delta(
            config(json.loads(json.dumps(raw).replace(str(one), str(two)))),
            stage="all",
        )
        first, second = _statistics(one), _statistics(two)
        record = first["leaves_manifest"]
        assert record == {
            **delta.file_record(_leaves_path(one), one / "out"),
            "content_sha256": leaf_format.content_sha256(_leaves(one)),
        }
        assert record["content_sha256"] == second["leaves_manifest"]["content_sha256"]
        assert record["sha256"] != second["leaves_manifest"]["sha256"]
        assert compare_manifests(first, second, across_machines=True).equal

    def test_the_seconds_a_leaf_took_are_not_compared(self):
        """Went red with the name off the list of what a run measures."""
        took = [{"leaves": [{"seconds": {"read": s, "arithmetic": s}}]} for s in (1, 2)]
        assert compare_manifests(*took).equal


class TestTheReduce:
    def test_another_name_for_the_same_place_is_the_same_declaration(self, tmp_path):
        """The leaves were written under one name for the folder and are
        reduced under another. Went red with no table of roots, and it
        fails with the reduce refused where a root's name is compared."""
        folder = tmp_path / "one"
        raw = _under(folder)
        delta.run_delta(config(raw), stage="aggregate")
        delta.run_delta(
            config({**raw, "roots": {"other": str(folder)}}), stage="reduce"
        )
        assert _statistics(folder)["roots"] == {"other": str(folder)}

    def test_leaves_of_format_1_are_still_read(self, tmp_path):
        """Leaves written before, whose manifest names every path from
        the root of the disk. Went red with them refused for their
        format."""
        folder = tmp_path / "one"
        raw = _under(folder)
        delta.run_delta(config(raw), stage="aggregate")
        _as_format_1(_leaves_path(folder))
        delta.run_delta(config(raw), stage="reduce")
        assert absolute(_statistics(folder)) == []

    def test_a_tree_that_moved_is_refused_with_the_two_places(self, tmp_path):
        folder = tmp_path / "one"
        raw = _under(folder)
        delta.run_delta(config(raw), stage="aggregate")
        shutil.copytree(folder / "central", folder / "moved")
        raw["tree"]["central"]["root"] = str(folder / "moved")
        reason = refused(raw)
        assert "differ in 'trees'" in reason
        assert f"'{folder / 'central'}'" in reason and f"'{folder / 'moved'}'" in reason


class TestATotal:
    def test_its_document_names_its_roots_and_each_run(self, tmp_path):
        """Went red with each run named from the root of the disk, and
        with each run's trees copied with where they were."""
        _, _, total = two_runs(tmp_path)
        total["roots"] = {"here": str(tmp_path)}
        delta.run_total(total_config(total))
        document = json.loads((tmp_path / "total" / "fuels.manifest.json").read_text())
        assert absolute(document) == []
        assert document["roots"] == {"here": str(tmp_path)}
        assert [run["leaves_manifest"] for run in document["runs"]] == [
            {"root": "here", "path": f"{name}/out/leaves/delta.leaves.manifest.json"}
            for name in ("one", "other")
        ]
        # where a run's trees were is its leaves manifest's to say
        for run in document["runs"]:
            assert set(run["trees"]) == {"gradient", "central"}
            assert all("root" not in tree for tree in run["trees"].values())
        assert document["model_weights"]["path"] == {
            "root": "here",
            "path": "one/models.tsv",
        }
        assert document["format"] == 2
        for run, name in zip(document["runs"], ("one", "other")):
            path = tmp_path / name / "out" / "leaves" / "delta.leaves.manifest.json"
            assert run["sha256"] == leaf_format.file_sha256(path)
            assert run["content_sha256"] == leaf_format.content_sha256(
                json.loads(path.read_text())
            )

    def test_runs_of_format_1_are_still_summed(self, tmp_path):
        """Went red with them refused for their format."""
        _, _, total = two_runs(tmp_path)
        for run in total["total"]["runs"]:
            _as_format_1(Path(run))
        delta.run_total(total_config(total))
        document = json.loads((tmp_path / "total" / "fuels.manifest.json").read_text())
        assert absolute(document) == []
