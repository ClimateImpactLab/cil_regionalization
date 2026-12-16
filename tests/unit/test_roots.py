"""The roots a config declares: what is refused, and how a path is
written under the root that holds it."""

from __future__ import annotations

import pytest

from cil_regionalization import roots
from cil_regionalization.leaves import canonical_digest
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    _aggregation_identity,
    _config_identity,
    load_pipeline_config,
)


class TestTheTable:
    def test_a_root_that_is_not_absolute_is_refused(self):
        with pytest.raises(
            ValueError, match=r"roots.data is 'x/y', which is not an absolute path"
        ):
            roots.check_roots({"data": "x/y"})

    def test_two_roots_one_inside_the_other_are_refused(self):
        with pytest.raises(
            ValueError,
            match=r"roots.a is /x and roots.b is /x/y, one inside the other",
        ):
            roots.check_roots({"b": "/x/y", "a": "/x"})

    def test_two_roots_whose_paths_begin_alike_are_not_one_inside_the_other(self):
        roots.check_roots({"a": "/x/data", "b": "/x/data2"})

    def test_the_config_root_may_lie_inside_a_declared_one(self):
        roots.check_roots({"a": "/x", "config": "/x/y"})

    def test_a_file_may_not_declare_the_root_config(self, tmp_path):
        with pytest.raises(ValueError, match=r"roots.config cannot be declared"):
            roots.declare_config_root({"roots": {"config": "/x"}}, tmp_path)

    def test_a_file_gets_its_folder_as_the_root_config(self, tmp_path):
        data = {"roots": {"a": "/x"}}
        roots.declare_config_root(data, tmp_path)
        assert data["roots"] == {"a": "/x", "config": str(tmp_path)}
        bare: dict = {}
        roots.declare_config_root(bare, tmp_path)
        assert bare["roots"] == {"config": str(tmp_path)}

    def test_relative_paths_that_climb_put_the_root_config_above_them(self, tmp_path):
        """Went red with the root at the config file's folder, which
        holds no path that starts with two dots."""
        data: dict = {}
        roots.declare_config_root(
            data,
            tmp_path / "runs" / "configs",
            [str(tmp_path / "runs" / "weights" / "adm1"), str(tmp_path / "tree")],
        )
        assert data["roots"] == {"config": str(tmp_path)}


class TestAPath:
    ROOTS = {"cil": "/project/cil", "config": "/project/cil/runs/one"}

    def test_it_is_written_as_its_root_and_the_part_below(self):
        assert roots.rooted("/project/cil/gcp/outputs/x", self.ROOTS) == {
            "root": "cil",
            "path": "gcp/outputs/x",
        }

    def test_the_deeper_of_two_roots_holds_it(self):
        assert roots.rooted("/project/cil/runs/one/w", self.ROOTS) == {
            "root": "config",
            "path": "w",
        }

    def test_a_declared_root_holds_it_where_config_is_the_same_folder(self):
        """A config file kept in the folder of a declared root. The
        declared root's name means the same on every machine, and
        ``config`` is derived. Went red with the alphabet deciding,
        which put ``config`` before ``cil`` and after ``stage``."""
        for name in ("cil", "stage"):
            table = {name: "/project/kept", "config": "/project/kept"}
            assert roots.rooted("/project/kept/w", table) == {"root": name, "path": "w"}

    def test_a_root_itself_is_the_part_dot(self):
        assert roots.rooted("/project/cil/", self.ROOTS) == {"root": "cil", "path": "."}

    def test_a_path_that_only_begins_like_a_root_is_not_under_it(self):
        assert roots.holder("/project/cilium/x", self.ROOTS) is None

    def test_a_path_of_another_scheme_is_written_as_it_is(self):
        assert (
            roots.rooted("gs://bucket/x.parquet", self.ROOTS) == "gs://bucket/x.parquet"
        )

    def test_a_path_under_no_root_raises(self):
        with pytest.raises(ValueError, match="under no declared root"):
            roots.rooted("/scratch/x", self.ROOTS)

    def test_the_table_holds_the_roots_a_document_names_and_no_other(self):
        document = {
            "a": roots.rooted("/project/cil/gcp/x", self.ROOTS),
            "b": [{"c": "gs://bucket/x"}, {"root": "not a record", "path": 1, "z": 2}],
        }
        assert roots.named(document, {**self.ROOTS, "unused": "/scratch"}) == {
            "cil": "/project/cil"
        }


class TestADocument:
    ROOTS = {"cil": "/project/cil", "stage": "/scratch/me"}

    def test_every_rooted_path_becomes_a_record_and_the_table_names_the_roots_used(
        self,
    ):
        """Went red with a document written as it was given."""
        document = {
            "paths": {"tree_root": "/project/cil/gcp/outputs/x"},
            "leaves": [
                {"file": "k0/z0/leaf.parquet", "sources": ["/project/cil/a/b.nc4"]}
            ],
            "name": "relative/name.csv",
            "table": "gs://bucket/t.parquet",
        }
        assert roots.with_roots(document, self.ROOTS) == {
            "roots": {"cil": "/project/cil"},
            "paths": {"tree_root": {"root": "cil", "path": "gcp/outputs/x"}},
            "leaves": [
                {
                    "file": "k0/z0/leaf.parquet",
                    "sources": [{"root": "cil", "path": "a/b.nc4"}],
                }
            ],
            "name": "relative/name.csv",
            "table": "gs://bucket/t.parquet",
        }

    def test_a_path_under_no_root_is_refused_by_where_it_is(self):
        with pytest.raises(
            ValueError,
            match=r"leaves\[0\].made_up is /nowhere/else, a path from the root of the disk",
        ):
            roots.with_roots({"leaves": [{"made_up": "/nowhere/else"}]}, self.ROOTS)

    def test_a_key_that_is_a_path_is_refused(self):
        with pytest.raises(ValueError, match=r"a key of runs is /project/cil/one"):
            roots.with_roots({"runs": {"/project/cil/one": 1}}, self.ROOTS)

    def test_a_document_that_already_has_a_table_is_refused(self):
        with pytest.raises(ValueError, match="already holds a table of roots"):
            roots.with_roots({"roots": {}}, self.ROOTS)

    def test_a_record_under_a_root_the_table_lacks_is_refused(self):
        """A record copied from another document names a root of that
        document's table."""
        with pytest.raises(
            ValueError, match="names the root 'elsewhere', which is not among"
        ):
            roots.with_roots({"copied": {"root": "elsewhere", "path": "x"}}, self.ROOTS)


class TestThePlaces:
    ROOTS = {"cil": "/project/cil", "stage": "/scratch/me"}

    def test_places_gives_back_what_under_roots_started_from(self):
        given = {
            "trees": {"central": {"root": "/project/cil/central", "filename": "x"}},
            "joins": [{"name": "pop", "path": "/scratch/me/pop.parquet"}],
            "table": "gs://bucket/t.parquet",
        }
        written = roots.under_roots(given, self.ROOTS)
        assert written["trees"]["central"]["root"] == {"root": "cil", "path": "central"}
        assert written["joins"][0]["path"] == {"root": "stage", "path": "pop.parquet"}
        assert roots.places(written, self.ROOTS) == given

    def test_a_root_the_table_lacks_stays_as_it_is(self):
        record = {"root": "cil", "path": "x"}
        assert roots.places({"at": record}, {"other": "/x"}) == {"at": record}


class TestAPathInWords:
    ROOTS = {"cil": "/project/cil"}
    RECORD = {"root": "cil", "path": "a/b.nc4"}

    def test_a_sentence_gives_the_whole_path_where_the_table_has_the_root(self):
        assert roots.shown(self.RECORD, self.ROOTS) == "/project/cil/a/b.nc4"

    def test_a_sentence_names_the_root_where_no_table_has_it(self):
        assert roots.shown(self.RECORD) == "a/b.nc4 under the root cil"
        assert roots.shown(self.RECORD, {"other": "/x"}) == "a/b.nc4 under the root cil"

    def test_a_sentence_gives_any_other_value_as_it_is(self):
        assert roots.shown("/as/it/was") == "/as/it/was"

    def test_a_note_names_a_path_by_its_root_and_never_from_the_disk(self):
        assert roots.in_a_note("/project/cil/a", self.ROOTS) == "'a under the root cil'"
        assert roots.in_a_note(self.RECORD, {}) == "'a/b.nc4 under the root cil'"
        assert roots.in_a_note("weights", self.ROOTS) == "'weights'"
        assert (
            roots.in_a_note("/nowhere/a", self.ROOTS)
            == "a place under no root the config declares"
        )


class TestTheSettings:
    def test_a_rooted_path_under_no_root_is_refused_with_a_line_to_add(self):
        with pytest.raises(ValueError) as refusal:
            roots.check_paths(
                {"cil": "/project/cil"},
                {"tree.root": "/project/cil/a", "weights.dir": "/scratch/me/w"},
            )
        said = str(refusal.value)
        assert "weights.dir is /scratch/me/w, which is under no root" in said
        assert '<name> = "/scratch/me"' in said

    def test_what_needs_no_root(self):
        roots.check_paths(
            {},
            {
                "stats.model_weights": None,
                "tree.store": "damages_{batch}.zarr",
                "weights.dir": "gs://bucket/weights",
            },
        )


def _raw(**top) -> dict:
    return {
        "weights": {"dir": "/data/weights/adm1", "weight": "area"},
        "tree": {
            "root": "/data/tree",
            "levels": ["k"],
            "filename": "damages.parquet",
            "expect": {"k": ["k0"]},
        },
        "data": {"kind": "extensive", "version": "v1", "value_col": "value"},
        "stats": {
            "sample_dims": ["k"],
            "model_dims": ["k"],
            "time_col": "year",
            "quantile_method": "lower_step",
            "summation": "fast",
            "time_reduction": "window_mean",
            "windows": [[2050, 2051]],
            "quantiles": [0.05, 0.95],
            "model_weights": "/elsewhere/model_weights.csv",
            "model_weight_level": "k",
        },
        "output": {"dir": "/anywhere/out"},
        **top,
    }


class TestAPipelineConfig:
    def test_a_path_under_no_declared_root_is_refused_by_its_setting(self):
        with pytest.raises(ValueError, match=r"weights.dir is /data/weights/adm1"):
            MonteCarloPipelineConfig.model_validate(_raw())
        with pytest.raises(
            ValueError, match=r"stats.model_weights is /elsewhere/model_weights.csv"
        ):
            MonteCarloPipelineConfig.model_validate(_raw(roots={"data": "/data"}))

    def test_where_it_writes_needs_no_root(self):
        cfg = MonteCarloPipelineConfig.model_validate(
            _raw(roots={"data": "/data", "other": "/elsewhere"})
        )
        assert roots.holder(cfg.output.dir, cfg.roots) is None

    def test_nested_roots_are_refused_when_the_config_is_made(self):
        with pytest.raises(ValueError, match="one inside the other"):
            MonteCarloPipelineConfig.model_validate(
                _raw(roots={"data": "/data", "tree": "/data/tree", "o": "/elsewhere"})
            )

    def test_the_roots_are_in_no_identity(self):
        """Went red with roots written into the config's identity."""
        artifact = type("A", (), {"source_version": "s", "regions_version": "r"})()
        sha = {"table": "0" * 64, "manifest": "0" * 64}

        def hashes(raw):
            cfg = MonteCarloPipelineConfig.model_validate(raw)
            return (
                canonical_digest(_config_identity(cfg)),
                canonical_digest(_aggregation_identity(cfg, artifact, sha)),
                canonical_digest(cfg.stats.identity()),
            )

        one = hashes(_raw(roots={"data": "/data", "other": "/elsewhere"}))
        two = hashes(_raw(roots={"all": "/"}))
        assert one == two
        # the control: a value the identity does hold moves the first two
        moved = _raw(roots={"all": "/"})
        moved["data"]["version"] = "v2"
        assert hashes(moved)[:2] != one[:2] and hashes(moved)[2] == one[2]

    def test_a_config_file_gives_its_relative_paths_the_root_config(self, tmp_path):
        text = """
[roots]
elsewhere = "/elsewhere"

[weights]
dir = "weights/adm1"
weight = "area"

[tree]
root = "tree"
levels = ["k"]
filename = "damages.parquet"
[tree.expect]
k = ["k0"]

[data]
kind = "extensive"
version = "v1"
value_col = "value"

[stats]
sample_dims = ["k"]
model_dims = ["k"]
time_col = "year"
quantile_method = "lower_step"
summation = "fast"
time_reduction = "window_mean"
windows = [[2050, 2051]]
quantiles = [0.05, 0.95]
model_weights = "/elsewhere/model_weights.csv"
model_weight_level = "k"

[output]
dir = "out"
"""
        path = tmp_path / "run.toml"
        path.write_text(text)
        cfg = load_pipeline_config(path)
        folder = str(tmp_path.resolve())
        assert cfg.roots == {"elsewhere": "/elsewhere", "config": folder}
        assert roots.rooted(cfg.tree.root, cfg.roots) == {
            "root": "config",
            "path": "tree",
        }

        below = tmp_path / "runs" / "configs"
        below.mkdir(parents=True)
        climbing = below / "run.toml"
        climbing.write_text(
            text.replace('dir = "weights/adm1"', 'dir = "../weights/adm1"').replace(
                'root = "tree"', 'root = "../../tree"'
            )
        )
        cfg = load_pipeline_config(climbing)
        assert cfg.roots["config"] == folder
        assert roots.rooted(cfg.weights.dir, cfg.roots) == {
            "root": "config",
            "path": "runs/weights/adm1",
        }

        path.write_text(text.replace("[roots]", '[roots]\nconfig = "/x"'))
        with pytest.raises(ValueError, match="roots.config cannot be declared"):
            load_pipeline_config(path)
