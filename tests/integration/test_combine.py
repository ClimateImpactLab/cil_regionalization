"""Several runs' leaves combined per member, target and year, and the
statistics taken after. The trees are the pipeline tests' own: u1 lies
wholly in T1 and u2 half in T1 and half in T2. Every value is a whole
number, so a sum of two runs' leaves is exactly the leaves of the run
of the summed values, and the statistics of that run are the oracle."""

from __future__ import annotations

import hashlib
import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cil_regionalization.cli import main as cli_main
from cil_regionalization.pipelines.combine import (
    CombinePipelineConfig,
    run_combine,
)
from cil_regionalization.reduce.pandas_blocks import BYTES_PER_ROW
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from tests.integration.test_montecarlo_pipeline import (
    _LEVELS,
    _exchange_entries,
    _pipeline_cfg,
    _weights_artifact,
)
from tests.integration.weights_tables import write_table
from tests import ROOTS

YEARS = [2050, 2051, 2080, 2081]


def _artifact(where: Path, target_ids) -> Path:
    where.mkdir(parents=True)
    return _weights_artifact(where, target_ids)


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    return _artifact(tmp_path / "w", ["T1", "T2"])


def _tree(root: Path, levels=_LEVELS, scale=1.0, offset=0.0, edit=None) -> Path:
    """One leaf a combination of level values, whose values follow the
    values and not their place, so trees of other levels agree where
    they share a member."""
    for combo in itertools.product(*levels.values()):
        k, z = (int(value[1:]) for value in combo)
        rows = [
            {
                "unit_id": unit,
                "year": year,
                "value": (100.0 if unit == "u1" else 40.0)
                + 30.0 * k
                + 10.0 * z
                + (year - 2050),
            }
            for unit, year in itertools.product(["u1", "u2"], YEARS)
        ]
        frame = pd.DataFrame(rows)
        frame["value"] = frame["value"] * scale + offset
        if edit is not None:
            frame = edit(combo, frame)
        leaf = root.joinpath(*combo)
        leaf.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(leaf / "damages.parquet", index=False)
    return root


def _raw(weights, tree, out, levels=_LEVELS, stats=None, **data) -> dict:
    raw = _pipeline_cfg(weights, tree, out, levels=levels).model_dump()
    raw["stats"].update(stats or {})
    raw["data"].update(data)
    return raw


def _leaves(tmp: Path, name: str, weights, *, levels=_LEVELS, policies=None, **tree):
    """A run aggregated with its leaves under ``tmp/name``, and the path
    of its leaves manifest."""
    raw = _raw(weights, _tree(tmp / f"{name}_tree", levels, **tree), tmp / name, levels)
    raw["output"].update(write_leaves=True, stem=name)
    if policies:
        raw["policies"] = policies
    run_pipeline(MonteCarloPipelineConfig.model_validate(raw))
    return tmp / name / "leaves" / f"{name}.leaves.manifest.json"


def _plain(tmp: Path, name: str, weights, *, stats=None, levels=_LEVELS, **tree):
    """The statistics of a run of its own, the oracle, taken by the
    reduce stage from its leaves as a combination's are."""
    raw = _raw(
        weights, _tree(tmp / f"{name}_tree", levels, **tree), tmp / name, levels, stats
    )
    raw["output"].update(write_leaves=True, stem=name)
    run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="aggregate")
    raw["reduce"] = {"pandas": {"memory_gb": 1.0}}
    return run_pipeline(
        MonteCarloPipelineConfig.model_validate(raw), stage="reduce"
    ).stats


def _combine_raw(tmp: Path, inputs, op="sum", stats=None, **combine) -> dict:
    stats_of = _raw(Path("w"), Path("t"), tmp / "x", stats=stats)["stats"]
    return {
        "roots": ROOTS,
        "combine": {
            "op": op,
            "input": [{"name": n, "leaves_manifest": str(p)} for n, p in inputs],
            **combine,
        },
        "stats": stats_of,
        "output": {"dir": str(tmp / "combined"), "stem": "combined"},
        "reduce": {"pandas": {"memory_gb": 1.0}},
    }


def _combine(raw: dict, **kwargs):
    return run_combine(CombinePipelineConfig.model_validate(raw), **kwargs)


def _manifest(tmp: Path) -> dict:
    return json.loads((tmp / "combined" / "combined.manifest.json").read_text())


def _same(a: pd.DataFrame, b: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(
        a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True
    )


def _artifact_copy(weights: Path, out: Path, *, zero=None, normalization=None):
    """A copy of the artifact. ``zero`` takes every weight of a target
    away and gives u2 wholly to the other, so the targets stay the same
    and the target has no weight. ``normalization`` relabels it."""
    shutil.copytree(weights, out)
    if zero is not None:
        path = out / "weights.parquet"
        frame = pd.read_parquet(path)
        mine = frame["target_id"] == zero
        u2 = frame["unit_id"] == "u2"
        frame.loc[mine, ["areawt", "area_raw"]] = 0.0
        frame.loc[u2 & ~mine, "areawt"] = 1.0
        write_table(out, frame)
    if normalization is not None:
        path = out / "weights.manifest.json"
        manifest = json.loads(path.read_text())
        manifest["normalization"] = normalization
        path.write_text(json.dumps(manifest))
    return out


WEIGHTED = {
    "quantile_method": "inverted_cdf",
    "summation": "exact",
}


def _model_weights(tmp: Path) -> dict:
    path = tmp / "model_weights.tsv"
    pd.DataFrame({"model": ["z0", "z1", "z2"], "weight": [0.6, 0.3, 0.1]}).to_csv(
        path, sep="\t", index=False
    )
    return {**WEIGHTED, "model_weights": str(path), "model_weight_level": "zeppelin"}


class TestTheArithmetic:
    @pytest.mark.parametrize("weighted", [False, True], ids=["linear", "weighted"])
    @pytest.mark.parametrize("reduction", ["window_mean", "pooled", "per_year"])
    def test_a_sum_is_the_run_of_the_summed_values(
        self, weights_dir, tmp_path, weighted, reduction
    ):
        """It went red with no stage to run."""
        stats = _model_weights(tmp_path) if weighted else {}
        if reduction != "window_mean":
            stats["time_reduction"] = reduction
        if reduction == "per_year":
            stats.update(windows=[], years=[2050, 2051])
        a = _leaves(tmp_path, "a", weights_dir)
        b = _leaves(tmp_path, "b", weights_dir, scale=3.0, offset=5.0)
        got = _combine(_combine_raw(tmp_path, [("a", a), ("b", b)], stats=stats)).stats
        want = _plain(tmp_path, "c", weights_dir, stats=stats, scale=4.0, offset=5.0)
        _same(got, want)

    def test_a_difference_is_the_first_minus_the_second(self, weights_dir, tmp_path):
        a = _leaves(tmp_path, "a", weights_dir)
        b = _leaves(tmp_path, "b", weights_dir, scale=3.0, offset=5.0)
        raw = _combine_raw(tmp_path, [("a", a), ("b", b)], op="difference")
        want = _plain(tmp_path, "c", weights_dir, scale=-2.0, offset=-5.0)
        _same(_combine(raw).stats, want)

    def test_three_inputs_are_summed_exactly_whatever_their_order(
        self, weights_dir, tmp_path
    ):
        """T1 holds 1.5e16, 1.5 and -1.5e16. Added left to right the 1.5
        is lost, since floats near 1e16 are 2 apart."""

        def constant(value):
            return lambda combo, frame: frame.assign(value=value)

        inputs = [
            (name, _leaves(tmp_path, name, weights_dir, edit=constant(value)))
            for name, value in (("a", 1e16), ("b", 1.0), ("c", -1e16))
        ]
        want = _plain(tmp_path, "d", weights_dir, stats=WEIGHTED, edit=constant(1.0))
        for order in ((0, 1, 2), (2, 0, 1)):
            raw = _combine_raw(tmp_path, [inputs[i] for i in order], stats=WEIGHTED)
            _same(_combine(raw).stats, want)

    def test_a_nan_in_one_input_is_nan_and_not_the_other_value(
        self, weights_dir, tmp_path
    ):
        """u2 is NaN in 2050 in one leaf of a, so T2 is NaN there, and
        that member covers T2's first window in part and is left out of
        it, as in the run of the summed values. T1 keeps u1 in a, so only
        T2 is compared."""

        def hole(combo, frame):
            if combo == ("k0", "z1"):
                at = (frame["unit_id"] == "u2") & (frame["year"] == 2050)
                frame.loc[at, "value"] = np.nan
            return frame

        a = _leaves(tmp_path, "a", weights_dir, edit=hole)
        b = _leaves(tmp_path, "b", weights_dir, scale=3.0, offset=5.0)
        got = _combine(_combine_raw(tmp_path, [("a", a), ("b", b)])).stats
        want = _plain(tmp_path, "c", weights_dir, scale=4.0, offset=5.0, edit=hole)
        _same(got[got["target_id"] == "T2"], want[want["target_id"] == "T2"])
        assert _manifest(tmp_path)["partial_windows"] == {
            "left_out": 1,
            "first": [
                {
                    "leaf": "k0/z1",
                    "window": "2050-2051",
                    "at": {"target_id": "T2"},
                    "years": 1,
                    "of": 2,
                }
            ],
        }


class TestTheBlocks:
    def test_a_combination_is_sized_by_the_rows_one_run_keeps(
        self, weights_dir, tmp_path
    ):
        """A block keeps one combination's window means, as many rows as
        one run keeps, whatever the number of runs. The budget holds one
        run's row group and a half, so it runs. It went red refused as too
        small, with the blocks sized over every run's rows and one more."""
        a = _leaves(tmp_path, "a", weights_dir)
        b = _leaves(tmp_path, "b", weights_dir, scale=3.0, offset=5.0)
        rows = max(json.loads(a.read_text())["rows_per_group"])
        # two windows of the four years, each row at the bytes of a leaf
        # with no dimension of its own
        one_group = rows * 0.5 * BYTES_PER_ROW
        raw = _combine_raw(tmp_path, [("a", a), ("b", b)])
        raw["reduce"] = {"pandas": {"memory_gb": 1.5 * one_group / 1e9}}
        got = _combine(raw).stats
        _same(got, _plain(tmp_path, "c", weights_dir, scale=4.0, offset=5.0))


class TestMembers:
    FEWER = {"kumquat": ["k0", "k1"], "zeppelin": ["z0", "z1"]}

    def test_a_row_with_weight_no_model_takes_is_refused(self, weights_dir, tmp_path):
        """As a reduce with that table refuses it, before anything is
        combined."""
        stats = _model_weights(tmp_path)
        pd.DataFrame(
            {"model": ["z0", "z1", "z2", "z3"], "weight": [0.5, 0.3, 0.1, 0.1]}
        ).to_csv(stats["model_weights"], sep="\t", index=False)
        a = _leaves(tmp_path, "a", weights_dir)
        b = _leaves(tmp_path, "b", weights_dir, scale=3.0, offset=5.0)
        with pytest.raises(
            ValueError, match=r"taken by no member: 'z3' with weight 0\.1\."
        ):
            _combine(_combine_raw(tmp_path, [("a", a), ("b", b)], stats=stats))

    def test_member_sets_that_differ_are_refused(self, weights_dir, tmp_path):
        a = _leaves(tmp_path, "a", weights_dir)
        b = _leaves(tmp_path, "b", weights_dir, levels=self.FEWER)
        with pytest.raises(
            ValueError, match=r"input 'b' lacks 2 of the 6 members of 'a'.*k0/z2"
        ):
            _combine(_combine_raw(tmp_path, [("a", a), ("b", b)]))
        assert not (tmp_path / "combined").exists()

    def test_common_members_are_combined_and_the_rest_recorded(
        self, weights_dir, tmp_path
    ):
        a = _leaves(tmp_path, "a", weights_dir)
        b = _leaves(
            tmp_path, "b", weights_dir, levels=self.FEWER, scale=3.0, offset=5.0
        )
        raw = _combine_raw(tmp_path, [("a", a), ("b", b)], members="common")
        got = _combine(raw).stats
        want = _plain(
            tmp_path, "c", weights_dir, levels=self.FEWER, scale=4.0, offset=5.0
        )
        # the counts are written, since members were dropped
        _same(got.drop(columns=["n_members", "n_models"]), want)
        assert set(got["n_members"]) == {4}
        record = _manifest(tmp_path)["combine"]
        assert record["members"] == "common"
        assert record["inputs"][0]["members_dropped"] == [["k0", "z2"], ["k1", "z2"]]
        assert record["inputs"][1]["members_dropped"] == []
        assert record["members_combined"] == 4


class TestTargets:
    def test_a_target_an_extensive_input_has_no_weight_for_counts_as_zero(
        self, weights_dir, tmp_path
    ):
        """b has no weight in T2, so a's T2 is the combined T2 to the bit.
        It went red with no stage to run."""
        zero = _artifact_copy(weights_dir, tmp_path / "w_zero", zero="T2")
        a = _leaves(tmp_path, "a", weights_dir)
        b = _leaves(tmp_path, "b", zero, scale=3.0, offset=5.0)
        got = _combine(_combine_raw(tmp_path, [("a", a), ("b", b)])).stats
        alone = _plain(tmp_path, "a_alone", weights_dir)
        _same(got[got["target_id"] == "T2"], alone[alone["target_id"] == "T2"])
        record = _manifest(tmp_path)["combine"]
        assert record["inputs"][1]["targets_counted_as_zero"] == {
            "count": 1,
            "ids": [["T2"]],
        }
        assert record["inputs"][0]["targets_counted_as_zero"] == {
            "count": 0,
            "ids": [],
        }

    def test_a_target_left_out_of_an_input_for_no_data_is_left_out(
        self, weights_dir, tmp_path
    ):
        """b's data has no u2, so b leaves T2 out for no data and T1 rests
        on half its area. The combination leaves T2 out and says why."""

        def no_u2(combo, frame):
            return frame[frame["unit_id"] != "u2"]

        a = _leaves(tmp_path, "a", weights_dir)
        b = _leaves(
            tmp_path,
            "b",
            weights_dir,
            edit=no_u2,
            policies={"on_absent_from_data": "skip"},
        )
        got = _combine(_combine_raw(tmp_path, [("a", a), ("b", b)])).stats
        assert set(got["target_id"]) == {"T1"}
        assert (got["weight_share"] < 1.0).all()
        coverage = _manifest(tmp_path)["target_coverage"]
        assert coverage["left_out"]["left out of an input"] == {
            "count": 1,
            "ids": [["T2"]],
        }
        assert coverage["left_out"]["no weight"] == {"count": 0, "ids": []}

    def test_a_target_no_input_has_weight_for_is_left_out_for_no_weight(
        self, weights_dir, tmp_path
    ):
        zero = _artifact_copy(weights_dir, tmp_path / "w_zero", zero="T2")
        a = _leaves(tmp_path, "a", zero)
        b = _leaves(tmp_path, "b", zero, scale=3.0, offset=5.0)
        got = _combine(_combine_raw(tmp_path, [("a", a), ("b", b)])).stats
        assert set(got["target_id"]) == {"T1"}
        coverage = _manifest(tmp_path)["target_coverage"]
        assert coverage["left_out"]["no weight"] == {"count": 1, "ids": [["T2"]]}

    def test_a_window_year_one_input_lacks_is_refused(self, weights_dir, tmp_path):
        """b has no 2051 of u2 in k0/z0, so T2, which u2 alone feeds, lacks
        the year there while the leaf holds it through T1. A window mean
        over fewer years is another quantity, so nothing is written."""

        def no_2051(combo, frame):
            if combo != ("k0", "z0"):
                return frame
            return frame[(frame["year"] != 2051) | (frame["unit_id"] != "u2")]

        a = _leaves(tmp_path, "a", weights_dir)
        b = _leaves(tmp_path, "b", weights_dir, edit=no_2051)
        with pytest.raises(
            ValueError,
            match=r"input 'b' has no row for target \{'target_id': 'T2'\} in 2051 "
            r"in member k0/z0",
        ):
            _combine(_combine_raw(tmp_path, [("a", a), ("b", b)]))
        assert not (tmp_path / "combined" / "combined.parquet").exists()


class TestRefusals:
    def _two(self, tmp_path, weights_dir, **b):
        a = _leaves(tmp_path, "a", weights_dir)
        return a, _leaves(tmp_path, "b", b.pop("weights", weights_dir), **b)

    def test_a_sum_of_intensive_runs_is_refused(self, weights_dir, tmp_path):
        dest = _artifact_copy(
            weights_dir, tmp_path / "w_dest", normalization="per_destination"
        )
        runs = []
        for name in ("a", "b"):
            raw = _raw(dest, _tree(tmp_path / f"{name}_tree"), tmp_path / name)
            raw["data"]["kind"] = "intensive"
            raw["output"].update(write_leaves=True, stem=name)
            run_pipeline(MonteCarloPipelineConfig.model_validate(raw))
            runs.append(
                (name, tmp_path / name / "leaves" / f"{name}.leaves.manifest.json")
            )
        with pytest.raises(ValueError, match=r"a sum adds totals.*'a' is intensive"):
            _combine(_combine_raw(tmp_path, runs))
        # a difference of two rates is a change in the rate
        _combine(_combine_raw(tmp_path, runs, op="difference"))

    def test_a_difference_of_two_kinds_is_refused(self, weights_dir, tmp_path):
        dest = _artifact_copy(
            weights_dir, tmp_path / "w_dest", normalization="per_destination"
        )
        a = _leaves(tmp_path, "a", weights_dir)
        raw = _raw(dest, _tree(tmp_path / "b_tree"), tmp_path / "b")
        raw["data"]["kind"] = "intensive"
        raw["output"].update(write_leaves=True, stem="b")
        run_pipeline(MonteCarloPipelineConfig.model_validate(raw))
        b = tmp_path / "b" / "leaves" / "b.leaves.manifest.json"
        with pytest.raises(ValueError, match=r"'a' is extensive and 'b' intensive"):
            _combine(_combine_raw(tmp_path, [("a", a), ("b", b)], op="difference"))

    def test_other_targets_are_refused(self, weights_dir, tmp_path):
        other = _artifact(tmp_path / "w3", ["T1", "T3"])
        a, b = self._two(tmp_path, weights_dir, weights=other)
        with pytest.raises(ValueError, match=r"target table"):
            _combine(_combine_raw(tmp_path, [("a", a), ("b", b)]))

    def test_other_levels_are_refused(self, weights_dir, tmp_path):
        renamed = {"kumquat": ["k0", "k1"], "zebra": ["z0", "z1", "z2"]}
        a = _leaves(tmp_path, "a", weights_dir)
        b = _leaves(tmp_path, "b", weights_dir, levels=renamed)
        with pytest.raises(ValueError, match=r"levels"):
            _combine(_combine_raw(tmp_path, [("a", a), ("b", b)]))

    def test_a_statistics_manifest_is_not_an_input(self, weights_dir, tmp_path):
        a, _ = self._two(tmp_path, weights_dir)
        stats = tmp_path / "b" / "b.manifest.json"
        with pytest.raises(ValueError, match=r"is not a leaves manifest"):
            _combine(_combine_raw(tmp_path, [("a", a), ("b", stats)]))

    def test_a_leaf_file_written_for_another_leaf_is_refused(
        self, weights_dir, tmp_path
    ):
        """Two entries of one run name each other's files. It went red
        with a combination taking a file as the leaf its entry names."""
        a, b = self._two(tmp_path, weights_dir)
        _exchange_entries(b, 0, 1)
        with pytest.raises(ValueError, match=r"its footer says it was written for"):
            _combine(_combine_raw(tmp_path, [("a", a), ("b", b)]))

    def test_an_incomplete_leaves_manifest_is_refused(self, weights_dir, tmp_path):
        a, b = self._two(tmp_path, weights_dir)
        document = json.loads(b.read_text())
        document["complete"] = False
        b.write_text(json.dumps(document))
        with pytest.raises(ValueError, match=r"incomplete"):
            _combine(_combine_raw(tmp_path, [("a", a), ("b", b)]))

    @pytest.mark.parametrize(
        "op,count",
        [("sum", 1), ("difference", 3)],
        ids=["sum_of_one", "difference_of_three"],
    )
    def test_the_inputs_an_op_takes(self, tmp_path, op, count):
        inputs = [(f"r{i}", tmp_path / f"r{i}.json") for i in range(count)]
        with pytest.raises(ValueError, match=r"takes"):
            CombinePipelineConfig.model_validate(_combine_raw(tmp_path, inputs, op=op))

    def test_one_input_twice_is_refused(self, tmp_path):
        inputs = [("a", tmp_path / "a.json"), ("b", tmp_path / "a.json")]
        with pytest.raises(ValueError, match=r"twice"):
            CombinePipelineConfig.model_validate(_combine_raw(tmp_path, inputs))

    def test_warming_levels_are_not_built_for_a_combination(self, tmp_path):
        raw = _combine_raw(tmp_path, [("a", tmp_path / "a"), ("b", tmp_path / "b")])
        raw["stats"]["windows"] = []
        raw["stats"]["warming_levels"] = {"gmst": "x.csv"}
        with pytest.raises(
            ValueError,
            match=r"not built for a combination, a limitation of this version.*"
            r"has no test yet",
        ):
            CombinePipelineConfig.model_validate(raw)


class TestTheRecord:
    def test_the_manifest_names_each_input_by_its_hash_and_the_pairing(
        self, weights_dir, tmp_path
    ):
        a = _leaves(tmp_path, "a", weights_dir)
        b = _leaves(tmp_path, "b", weights_dir, scale=3.0, offset=5.0)
        _combine(_combine_raw(tmp_path, [("a", a), ("b", b)], op="difference"))
        record = _manifest(tmp_path)["combine"]
        assert record["op"] == "difference" and record["members"] == "same"
        for entry, path, sign in zip(record["inputs"], (a, b), (1, -1)):
            document = json.loads(path.read_text())
            assert entry["sign"] == sign
            assert (
                entry["leaves_manifest_sha256"]
                == hashlib.sha256(path.read_bytes()).hexdigest()
            )
            assert entry["aggregation_digest"] == document["aggregation_digest"]
            assert entry["aggregation"] == document["aggregation"]
            assert entry["kind"] == "extensive"
        assert "kumquat and zeppelin" in record["pairing"]
        assert "asserted and not checked" in record["pairing"]
        first = record["digest"]
        _combine(_combine_raw(tmp_path, [("b", b), ("a", a)], op="difference"))
        assert _manifest(tmp_path)["combine"]["digest"] != first
        _combine(_combine_raw(tmp_path, [("a", a), ("b", b)], op="difference"))
        assert _manifest(tmp_path)["combine"]["digest"] == first

    def test_the_manifest_names_its_file_and_what_made_it(self, weights_dir, tmp_path):
        """It went red with the statistics named by their stem alone."""
        from cil_regionalization.leaves import canonical_digest
        from cil_regionalization.manifest import STATISTICS_MANIFEST_VERSION

        a = _leaves(tmp_path, "a", weights_dir)
        b = _leaves(tmp_path, "b", weights_dir, scale=3.0, offset=5.0)
        _combine(_combine_raw(tmp_path, [("a", a), ("b", b)], op="difference"))
        manifest = _manifest(tmp_path)
        stats = tmp_path / "combined" / "combined.parquet"
        assert manifest["manifest_version"] == STATISTICS_MANIFEST_VERSION == 3
        assert manifest["statistics"] == {
            "file": "combined.parquet",
            "size": stats.stat().st_size,
            "sha256": hashlib.sha256(stats.read_bytes()).hexdigest(),
        }
        identity = manifest["statistics_identity"]
        assert identity["combine_digest"] == manifest["combine"]["digest"]
        assert manifest["statistics_digest"] == canonical_digest(identity)

    def test_a_target_one_run_measured_by_its_weights_is_named(
        self, weights_dir, tmp_path
    ):
        """Its share in the result is one of its weights. It went red
        with no such list."""
        path = weights_dir / "weights.parquet"
        frame = pd.read_parquet(path)
        frame.loc[frame["target_id"] == "T2", "area_raw"] = 0.0
        write_table(weights_dir, frame)
        a = _leaves(tmp_path, "a", weights_dir)
        b = _leaves(tmp_path, "b", weights_dir, scale=3.0, offset=5.0)
        _combine(_combine_raw(tmp_path, [("a", a), ("b", b)], op="difference"))
        assert _manifest(tmp_path)["target_coverage"]["measured_by_weights"] == {
            "count": 1,
            "ids": [["T2"]],
        }

    def test_leaves_written_before_that_list_are_refused(self, weights_dir, tmp_path):
        """A combine cannot say which of their targets were measured by
        their weights."""
        a = _leaves(tmp_path, "a", weights_dir)
        b = _leaves(tmp_path, "b", weights_dir, scale=3.0, offset=5.0)
        document = json.loads(b.read_text())
        del document["target_coverage"]["measured_by_weights"]
        b.write_text(json.dumps(document))
        with pytest.raises(
            ValueError,
            match="input 'b'.*before the leaves manifest named the targets "
            "measured by their weights. Aggregate the run again",
        ):
            _combine(_combine_raw(tmp_path, [("a", a), ("b", b)], op="difference"))


def test_the_cli_runs_a_combine_config(weights_dir, tmp_path, capsys):
    a = _leaves(tmp_path, "a", weights_dir)
    b = _leaves(tmp_path, "b", weights_dir, scale=3.0, offset=5.0)
    config = tmp_path / "combine.toml"
    config.write_text(
        "[combine]\n"
        'op = "sum"\n'
        "[[combine.input]]\n"
        'name = "a"\n'
        f'leaves_manifest = "{a.relative_to(tmp_path)}"\n'
        "[[combine.input]]\n"
        'name = "b"\n'
        f'leaves_manifest = "{b.relative_to(tmp_path)}"\n'
        "[stats]\n"
        'sample_dims = ["kumquat", "zeppelin"]\n'
        'model_dims = ["zeppelin"]\n'
        'time_col = "year"\n'
        'quantile_method = "linear"\n'
        'summation = "fast"\n'
        'time_reduction = "window_mean"\n'
        "windows = [[2050, 2051], [2080, 2081]]\n"
        "quantiles = [0.05, 0.95]\n"
        "[output]\n"
        'dir = "combined"\n'
        'stem = "combined"\n'
        "[reduce.pandas]\n"
        "memory_gb = 1.0\n"
    )
    assert cli_main(["pipeline", str(config), "--dry-run"]) == 0
    assert "combine: sum of 2 inputs" in capsys.readouterr().out
    assert not (tmp_path / "combined").exists()
    assert cli_main(["pipeline", str(config)]) == 0
    assert (tmp_path / "combined" / "combined.parquet").exists()


def test_an_input_under_no_declared_root_is_refused(tmp_path):
    raw = _combine_raw(tmp_path, [("a", "/data/a.json"), ("b", "/data/b.json")])
    raw.pop("roots")
    with pytest.raises(
        ValueError,
        match=r"the leaves_manifest of input 'a' is /data/a.json, which is under no root",
    ):
        CombinePipelineConfig.model_validate(raw)
