"""Steps that transform each cell's value in the leaf pass. Each op is
checked against a run over leaves transformed beforehand, bit for bit. The
tree is the pipeline tests' own, its values scaled down to keep exp
moderate: u1 lies wholly in T1 and u2 half in T1 and half in T2."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from tests.integration import test_montecarlo_pipeline as pipeline_tests
from tests.integration.test_joins import YEARS, _by_unit_year, _join, _raw, _table

LEVELS = pipeline_tests._LEVELS


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    """The pipeline tests' artifact, T1 and T2 over u1 and u2."""
    return pipeline_tests._weights_artifact(tmp_path, ["T1", "T2"])


def _scaled(leaf: pd.DataFrame) -> pd.Series:
    return leaf["value"] / 100.0


def _tree(root: Path, edit, histclim=None) -> Path:
    """The pipeline tests' tree with each leaf's value set by ``edit``, and
    with a histclim sibling set by ``histclim`` where it is given."""
    if histclim is None:
        pipeline_tests._build_tree(root, LEVELS)
    else:
        pipeline_tests._build_subtract_tree(root, LEVELS)
    for path in root.rglob("damages.parquet"):
        leaf = pd.read_parquet(path)
        original = leaf.copy()
        leaf["value"] = edit(original)
        leaf.to_parquet(path, index=False)
        if histclim is not None:
            sibling = path.with_name("histclim.parquet")
            other = pd.read_parquet(sibling)
            other["value"] = histclim(original)
            other.to_parquet(sibling, index=False)
    return root


def _stats(raw: dict, **kwargs):
    return run_pipeline(MonteCarloPipelineConfig.model_validate(raw), **kwargs)


def _manifest(out: Path, stem: str = "statistics") -> dict:
    return json.loads((out / f"{stem}.manifest.json").read_text())


def _recentred(leaf: pd.DataFrame, lo: int, hi: int) -> pd.Series:
    scaled = _scaled(leaf)
    inside = (leaf["year"] >= lo) & (leaf["year"] <= hi)
    means = scaled[inside].groupby(leaf.loc[inside, "unit_id"]).mean()
    return scaled - leaf["unit_id"].map(means)


PRICE = {"u1": 2.0, "u2": 3.0}
CAP = {"u1": 0.9, "u2": 1.2}

OPS = {
    "exp": ([{"op": "exp", "at": "source"}], [], lambda leaf: np.exp(_scaled(leaf))),
    "add a constant": (
        [{"op": "add", "constant": 0.5, "at": "source"}],
        [],
        lambda leaf: _scaled(leaf) + 0.5,
    ),
    "multiply by a constant": (
        [{"op": "multiply", "constant": 2.5, "at": "source"}],
        [],
        lambda leaf: _scaled(leaf) * 2.5,
    ),
    "divide by a constant": (
        [{"op": "divide", "constant": 0.0036, "at": "source"}],
        [],
        lambda leaf: _scaled(leaf) / 0.0036,
    ),
    "add a joined column": (
        [{"op": "add", "by": "price", "at": "source"}],
        ["price"],
        lambda leaf: _scaled(leaf) + leaf["unit_id"].map(PRICE),
    ),
    "bound by a constant": (
        [{"op": "min", "constant": 1.2, "at": "source"}],
        [],
        lambda leaf: np.minimum(_scaled(leaf), 1.2),
    ),
    "bound by a joined column": (
        [{"op": "min", "by": "cap", "at": "source"}],
        ["cap"],
        lambda leaf: np.minimum(_scaled(leaf), leaf["unit_id"].map(CAP)),
    ),
    "recentre": (
        [{"op": "recentre", "window": [2050, 2051], "at": "source"}],
        [],
        lambda leaf: _recentred(leaf, 2050, 2051),
    ),
    "in order": (
        [
            {"op": "exp", "at": "source"},
            {"op": "multiply", "by": "price", "at": "source"},
            {"op": "min", "constant": 4.0, "at": "source"},
        ],
        ["price"],
        lambda leaf: np.minimum(
            np.exp(_scaled(leaf)) * leaf["unit_id"].map(PRICE), 4.0
        ),
    ),
}


def _joins_named(tmp_path: Path, names: list[str], at: str = "source") -> list[dict]:
    tables = {
        "price": _by_unit_year(tmp_path / "price.parquet", "usd", PRICE),
        "cap": _by_unit_year(tmp_path / "cap.parquet", "most", CAP),
    }
    values = {"price": "usd", "cap": "most"}
    return [_join(n, tables[n], values[n], at=at) for n in names]


class TestEachOp:
    @pytest.mark.parametrize("op", list(OPS))
    def test_a_step_gives_what_leaves_transformed_beforehand_give(
        self, weights_dir, tmp_path, op
    ):
        """It went red with the step left out of the leaf pass."""
        steps, joins, edit = OPS[op]
        stepped = _tree(tmp_path / "tree", _scaled)
        beforehand = _tree(tmp_path / "beforehand", edit)
        got = _stats(
            _raw(
                weights_dir,
                stepped,
                tmp_path / "a",
                _joins_named(tmp_path, joins),
                steps=steps,
            )
        ).stats
        want = _stats(_raw(weights_dir, beforehand, tmp_path / "b", [])).stats
        pd.testing.assert_frame_equal(got, want)

    def test_a_divide_without_weights_is_a_share_of_each_region(self, tmp_path):
        """An impact-region share: each cell over its region's joined column,
        in a run without weights."""
        stepped = _tree(tmp_path / "tree", _scaled)
        beforehand = _tree(
            tmp_path / "beforehand",
            lambda leaf: _scaled(leaf) / leaf["unit_id"].map(PRICE),
        )

        def raw(tree, out, joins, steps=()):
            r = _raw(None, tree, out, joins, steps=steps)
            r["weights"] = None
            return r

        got = _stats(
            raw(
                stepped,
                tmp_path / "a",
                _joins_named(tmp_path, ["price"]),
                [{"op": "divide", "by": "price", "at": "source"}],
            )
        ).stats
        want = _stats(raw(beforehand, tmp_path / "b", [])).stats
        assert "price" not in got.columns
        pd.testing.assert_frame_equal(got, want)

    def test_the_manifest_counts_the_cells_a_bound_took(self, weights_dir, tmp_path):
        """It went red with the count left out of the leaf reports."""
        tree = _tree(tmp_path / "tree", _scaled)
        out = tmp_path / "out"
        result = _stats(
            _raw(
                weights_dir,
                tree,
                out,
                _joins_named(tmp_path, ["cap"]),
                steps=[{"op": "min", "by": "cap", "at": "source"}],
            )
        )
        over = 0
        for path in tree.rglob("damages.parquet"):
            leaf = pd.read_parquet(path)
            over += int((leaf["value"] > leaf["unit_id"].map(CAP)).sum())
        assert over > 0
        assert sum(r["bounded"]["1"] for r in result.leaf_reports) == over
        record = _manifest(out)["steps"][0]
        assert record["place"] == 1 and record["op"] == "min"
        assert record["bounded"]["cells"] == over

    def test_a_run_without_steps_records_none(self, weights_dir, tmp_path):
        tree = _tree(tmp_path / "tree", _scaled)
        out = tmp_path / "out"
        result = _stats(_raw(weights_dir, tree, out, []))
        assert "steps" not in _manifest(out)
        assert all("bounded" not in r for r in result.leaf_reports)


class TestTheFilePoint:
    """At "file" a step acts on the leaf and its histclim sibling apart,
    before the difference, so a level is transformed before it is
    differenced."""

    @staticmethod
    def _histclim(leaf):
        return (leaf["value"] - 7.0) / 100.0

    def test_exp_at_file_is_the_difference_of_the_exp_of_each_level(
        self, weights_dir, tmp_path
    ):
        """exp(L) - exp(H), where at source it is exp(L - H). It went red
        with the file steps run after the difference."""
        stepped = _tree(tmp_path / "tree", _scaled, histclim=self._histclim)
        beforehand = _tree(
            tmp_path / "beforehand",
            lambda leaf: np.exp(_scaled(leaf)) - np.exp(self._histclim(leaf)),
        )

        def raw(tree, out, at):
            r = _raw(weights_dir, tree, out, [], steps=[{"op": "exp", "at": at}])
            r["tree"]["subtract_filename"] = "histclim.parquet"
            return r

        at_file = _stats(raw(stepped, tmp_path / "a", "file")).stats
        at_source = _stats(raw(stepped, tmp_path / "c", "source")).stats
        want = _stats(_raw(weights_dir, beforehand, tmp_path / "b", [])).stats
        pd.testing.assert_frame_equal(at_file, want)
        assert not at_file["value"].equals(at_source["value"])

    def test_a_level_takes_a_join_made_on_each_file(self, weights_dir, tmp_path):
        """F times exp of each level, then the difference. The join at
        "file" is gone before the difference. It went red with file joins
        left on the frame, when the two files did not match."""
        stepped = _tree(tmp_path / "tree", _scaled, histclim=self._histclim)
        beforehand = _tree(
            tmp_path / "beforehand",
            lambda leaf: (
                np.exp(_scaled(leaf)) * leaf["unit_id"].map(PRICE)
                - np.exp(self._histclim(leaf)) * leaf["unit_id"].map(PRICE)
            ),
        )
        raw = _raw(
            weights_dir,
            stepped,
            tmp_path / "a",
            _joins_named(tmp_path, ["price"], at="file"),
            steps=[
                {"op": "exp", "at": "file"},
                {"op": "multiply", "by": "price", "at": "file"},
            ],
        )
        raw["tree"]["subtract_filename"] = "histclim.parquet"
        got = _stats(raw).stats
        want = _stats(_raw(weights_dir, beforehand, tmp_path / "b", [])).stats
        pd.testing.assert_frame_equal(got, want)


class TestTheReducedJoin:
    """A cap taken as the maximum of a table over its regions, before any
    leaf is read, and applied as a bound."""

    @staticmethod
    def _cap_table(path: Path, value=None) -> str:
        per_region = {"u1": 0.8, "u2": 0.5, "u9": 1.1}
        rows = {
            "region": [r for r in per_region for _ in YEARS],
            "yr": YEARS * len(per_region),
            "attainable": [per_region[r] for r in per_region for _ in YEARS],
        }
        if value is not None:
            rows["attainable"][value] = float("nan")
        return _table(path, rows)

    def _raw(self, weights_dir, tmp_path, table):
        join = {
            **_join("cap", table, "attainable"),
            "keys": {"yr": "year"},
            "reduce": {"over": ["region"], "by": "max"},
        }
        return _raw(
            weights_dir,
            _tree(tmp_path / "tree", _scaled),
            tmp_path / "a",
            [join],
            steps=[{"op": "min", "by": "cap", "at": "source"}],
        )

    def test_the_cap_is_the_largest_value_over_the_regions(self, weights_dir, tmp_path):
        """1.1 is u9's, a region of the table and not of the run. It went
        red with the table joined unreduced."""
        table = self._cap_table(tmp_path / "cap.parquet")
        got = _stats(self._raw(weights_dir, tmp_path, table)).stats
        beforehand = _tree(
            tmp_path / "beforehand", lambda leaf: np.minimum(_scaled(leaf), 1.1)
        )
        want = _stats(_raw(weights_dir, beforehand, tmp_path / "b", [])).stats
        pd.testing.assert_frame_equal(got, want)
        record = _manifest(tmp_path / "a")["joins"][0]
        assert record["reduce"] == {"over": ["region"], "by": "max"}
        assert record["reduced_from"] == 12 and record["rows"] == 4

    def test_a_region_without_a_value_leaves_its_year_without_a_cap(
        self, weights_dir, tmp_path
    ):
        """The maximum is not taken over the regions that have one. It went
        red with the NaN passed over."""
        table = self._cap_table(tmp_path / "cap.parquet", value=0)
        with pytest.raises(ValueError, match=r"no value for 1 rows the run declares"):
            _stats(self._raw(weights_dir, tmp_path, table), dry_run=True)


class TestTheOrder:
    """What the pass refuses before anything is read."""

    @staticmethod
    def _validate(weights_dir, tmp_path, joins, steps, **data):
        return MonteCarloPipelineConfig.model_validate(
            _raw(
                weights_dir,
                tmp_path / "tree",
                tmp_path / "out",
                joins,
                steps=steps,
                **data,
            )
        )

    def test_factor_cols_is_refused_with_the_step_form(self, weights_dir, tmp_path):
        with pytest.raises(
            ValueError,
            match=r"data.factor_cols is replaced by steps. Declare \[\[step\]\] op = "
            r'"multiply", by = "price", at = "source"\.',
        ):
            self._validate(
                weights_dir,
                tmp_path,
                [_join("price", "/t.parquet", "usd")],
                [],
                factor_cols=["price"],
            )

    @pytest.mark.parametrize(
        "joins,steps,match",
        [
            (
                [],
                [{"op": "exp", "at": "source"}, {"op": "exp", "at": "file"}],
                r"step 2 \(exp at file\) is listed after step 1 \(exp at source\), "
                r"and the pass reaches file first\. List the steps in the order "
                r"they run\.",
            ),
            (
                [
                    _join("price", "/p.parquet", "usd"),
                    _join("cap", "/c.parquet", "most", at="file"),
                ],
                [
                    {"op": "multiply", "by": "cap", "at": "file"},
                    {"op": "multiply", "by": "price", "at": "source"},
                ],
                r"join 'cap' at file is listed after join 'price' at source",
            ),
            (
                [],
                [{"op": "divide", "by": "price", "at": "file"}],
                r"step 1 \(divide at file\): divide runs only at \['source'\]\.",
            ),
            (
                [],
                [{"op": "multiply", "by": "price", "at": "source"}],
                r"step 1 \(multiply at source\) reads 'price', which is not a join",
            ),
            (
                [_join("price", "/p.parquet", "usd", at="file")],
                [{"op": "multiply", "by": "price", "at": "source"}],
                r"reads 'price', joined at file\. A step reads a join made at its "
                r"own point\.",
            ),
            (
                [_join("price", "/p.parquet", "usd")],
                [{"op": "divide", "by": "price", "at": "source"}],
                r"divides by 'price' in a run with weights, which would sum or "
                r"average ratios",
            ),
            (
                [
                    _join("country", "/c.parquet", "iso", at="file"),
                    {
                        **_join("price", "/p.parquet", "usd"),
                        "keys": {"iso": "country"},
                    },
                ],
                [
                    {"op": "multiply", "by": "price", "at": "source"},
                ],
                r"join 'price' at source keys on \['country'\], joined at another "
                r"point",
            ),
        ],
        ids=[
            "steps out of order",
            "joins out of order",
            "op not at its point",
            "operand not a join",
            "operand at another point",
            "divide with weights",
            "key at another point",
        ],
    )
    def test_an_order_or_a_use_that_does_not_fit_is_refused(
        self, weights_dir, tmp_path, joins, steps, match
    ):
        """Each went red with its check left out."""
        with pytest.raises(ValueError, match=match):
            self._validate(weights_dir, tmp_path, joins, steps)

    def test_a_denominator_joined_at_file_is_refused(self, weights_dir, tmp_path):
        with pytest.raises(ValueError, match=r"A denominator is joined at source"):
            self._validate(
                weights_dir,
                tmp_path,
                [_join("pop", "/p.parquet", "people", at="file")],
                [],
                kind="ratio",
                denominator_col="pop",
            )

    @pytest.mark.parametrize(
        "step,match",
        [
            ({"op": "exp", "constant": 2.0}, r"op 'exp' takes no operand"),
            (
                {"op": "multiply"},
                r"op 'multiply' takes exactly one of \['by', 'constant'\]",
            ),
            (
                {"op": "multiply", "by": "price", "constant": 2.0},
                r"op 'multiply' takes exactly one",
            ),
            (
                {"op": "divide"},
                r"op 'divide' takes exactly one of \['by', 'constant'\]",
            ),
            ({"op": "divide", "constant": 0.0}, r"leaves no value finite"),
            ({"op": "recentre"}, r"op 'recentre' takes exactly one of \['window'\]"),
            ({"op": "recentre", "window": [2051, 2050]}, r"starts after it ends"),
            ({"op": "multiply", "constant": 0.0}, r"makes every value 0"),
            ({"op": "add", "constant": float("inf")}, r"is not a finite number"),
            ({"op": "exp"}, r"Field required"),
        ],
    )
    def test_a_step_without_what_its_op_takes_is_refused(
        self, weights_dir, tmp_path, step, match
    ):
        if step != {"op": "exp"}:
            step = {**step, "at": "source"}
        with pytest.raises(ValueError, match=match):
            self._validate(weights_dir, tmp_path, [], [step])

    def test_a_reduction_over_a_key_is_refused(self, weights_dir, tmp_path):
        join = {
            **_join("cap", "/c.parquet", "attainable"),
            "reduce": {"over": ["yr"], "by": "max"},
        }
        with pytest.raises(ValueError, match=r"reduce.over \['yr'\] are also keys"):
            self._validate(
                weights_dir,
                tmp_path,
                [join],
                [{"op": "min", "by": "cap", "at": "source"}],
            )


def test_an_incomplete_window_is_refused_by_the_leaf(weights_dir, tmp_path):
    """2049 is in no leaf. It went red with the mean taken over the years
    there are."""
    raw = _raw(
        weights_dir,
        _tree(tmp_path / "tree", _scaled),
        tmp_path / "out",
        [],
        steps=[{"op": "recentre", "window": [2049, 2051], "at": "source"}],
    )
    with pytest.raises(ValueError, match=r"lacks a value in some year of 2049-2051"):
        _stats(raw)


class TestTheTwoStages:
    def _aggregated(self, weights_dir, tmp_path):
        raw = _raw(
            weights_dir,
            _tree(tmp_path / "tree", _scaled),
            tmp_path / "out",
            [],
            steps=[{"op": "exp", "at": "source"}],
        )
        raw["output"]["write_leaves"] = True
        _stats(raw, stage="aggregate")
        raw["output"].update(stem="again", leaves_stem="statistics")
        raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": None}}
        return raw

    def test_the_reduce_takes_the_leaves_of_the_same_steps(self, weights_dir, tmp_path):
        raw = self._aggregated(weights_dir, tmp_path)
        _stats(raw, stage="reduce")
        assert _manifest(tmp_path / "out", "again")["steps"][0]["op"] == "exp"

    def test_the_reduce_takes_the_leaves_of_a_recentred_aggregation(
        self, weights_dir, tmp_path
    ):
        """It went red with the window compared as a list in the leaves'
        record and as a tuple in the config."""
        raw = _raw(
            weights_dir,
            _tree(tmp_path / "tree", _scaled),
            tmp_path / "out",
            [],
            steps=[{"op": "recentre", "window": [2050, 2051], "at": "source"}],
        )
        raw["output"]["write_leaves"] = True
        _stats(raw, stage="aggregate")
        raw["output"].update(stem="again", leaves_stem="statistics")
        raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": None}}
        _stats(raw, stage="reduce")
        assert _manifest(tmp_path / "out", "again")["steps"][0]["window"] == [
            2050,
            2051,
        ]

    def test_the_reduce_refuses_leaves_of_another_window(self, weights_dir, tmp_path):
        """The window is still part of what the leaves were made with."""
        raw = _raw(
            weights_dir,
            _tree(tmp_path / "tree", _scaled),
            tmp_path / "out",
            [],
            steps=[{"op": "recentre", "window": [2050, 2051], "at": "source"}],
        )
        raw["output"]["write_leaves"] = True
        _stats(raw, stage="aggregate")
        raw["output"].update(stem="again", leaves_stem="statistics")
        raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": None}}
        raw["step"] = [{"op": "recentre", "window": [2050, 2050], "at": "source"}]
        with pytest.raises(ValueError, match=r"aggregated with steps = \["):
            _stats(raw, stage="reduce")

    def test_the_reduce_refuses_leaves_of_other_steps(self, weights_dir, tmp_path):
        """It went red with the steps left out of the identity."""
        raw = self._aggregated(weights_dir, tmp_path)
        raw["step"] = []
        with pytest.raises(ValueError, match=r"aggregated with steps = \["):
            _stats(raw, stage="reduce")


def test_the_dry_run_lists_the_steps_in_order(weights_dir, tmp_path):
    plan = _stats(
        _raw(
            weights_dir,
            _tree(tmp_path / "tree", _scaled),
            tmp_path / "out",
            _joins_named(tmp_path, ["cap"]),
            steps=[
                {"op": "exp", "at": "source"},
                {"op": "min", "by": "cap", "at": "source"},
                {"op": "multiply", "constant": 2.0, "at": "source"},
            ],
        ),
        dry_run=True,
    )
    lines = [line.strip() for line in plan.notes]
    assert "step 1 at source: exp" in lines
    assert "step 2 at source: min by cap" in lines
    assert "step 3 at source: multiply 2" in lines


class TestSkipZero:
    """A recentre's ``skip_zero`` names the ratio's denominator. A region
    whose denominator is zero in every row of a leaf weighs nothing in
    its unit's ratio, so it takes the value zero, which adds nothing to
    either sum, and is not refused for lacking a year of the window.
    Here u2 has no area and, in every leaf, no value in 2050. T2 is
    half of u2 and nothing else, so its denominator sums to zero."""

    AREA = {"u1": 2.0, "u2": 0.0}
    RECENTRE = {"op": "recentre", "window": [2050, 2051], "at": "source"}
    SPARED = {**RECENTRE, "skip_zero": "area"}
    MULTIPLY = {"op": "multiply", "by": "area", "at": "source"}

    @staticmethod
    def _gap(leaf: pd.DataFrame) -> pd.Series:
        """u2 without a value in 2050."""
        return _scaled(leaf).where(
            ~((leaf["unit_id"] == "u2") & (leaf["year"] == 2050))
        )

    def _ratio(self, weights_dir, tmp_path, tree, out, steps, area=None):
        table = _by_unit_year(
            tmp_path / f"area-{out.name}.parquet", "ha", area or self.AREA
        )
        return _raw(
            weights_dir,
            tree,
            out,
            [_join("area", table, "ha")],
            steps=steps,
            kind="ratio",
            denominator_col="area",
        )

    def test_a_region_short_of_a_year_is_refused_without_it(
        self, weights_dir, tmp_path
    ):
        tree = _tree(tmp_path / "tree", self._gap)
        raw = self._ratio(
            weights_dir, tmp_path, tree, tmp_path / "a", [self.RECENTRE, self.MULTIPLY]
        )
        with pytest.raises(
            ValueError, match=r"lacks a value in some year of 2050-2051"
        ):
            _stats(raw)

    def test_a_region_of_no_area_short_of_a_year_gives_the_table_it_gives_whole(
        self, weights_dir, tmp_path
    ):
        """Bit for bit the run over leaves where u2 has every year, and T2
        is left out of both and named for its denominator, as a unit no
        region weighs always is. It went red with the zero groups left in
        the check, and with them given no value, which wrote T2 rows of
        no value."""
        out = tmp_path / "a"
        result = _stats(
            self._ratio(
                weights_dir,
                tmp_path,
                _tree(tmp_path / "tree", self._gap),
                out,
                [self.SPARED, self.MULTIPLY],
            )
        )
        whole = _stats(
            self._ratio(
                weights_dir,
                tmp_path,
                _tree(tmp_path / "whole", _scaled),
                tmp_path / "b",
                [self.SPARED, self.MULTIPLY],
            )
        ).stats
        pd.testing.assert_frame_equal(result.stats, whole)
        assert set(result.stats["target_id"]) == {"T1"}
        for folder in (out, tmp_path / "b"):
            left_out = _manifest(folder)["target_coverage"]["left_out"]
            assert left_out["zero denominator"] == {"count": 1, "ids": [["T2"]]}
        n = len(result.leaf_reports)
        assert all(r["skipped"] == {"1": 1} for r in result.leaf_reports)
        record = _manifest(out)["steps"][0]
        assert record["skip_zero"] == "area"
        assert record["skipped"] == {"groups": n, "leaves": n}

    def test_a_region_of_no_area_without_a_later_year_leaves_its_unit_out(
        self, weights_dir, tmp_path
    ):
        """u2 holds the window and has no value in 2080. Bit for bit the
        run over leaves where it has every year, with T2 left out and named
        for its denominator and no group spared. It went red with only the
        groups short of the window given the value zero, which wrote T2
        rows of no value."""

        def late(leaf: pd.DataFrame) -> pd.Series:
            return _scaled(leaf).where(
                ~((leaf["unit_id"] == "u2") & (leaf["year"] == 2080))
            )

        out = tmp_path / "a"
        result = _stats(
            self._ratio(
                weights_dir,
                tmp_path,
                _tree(tmp_path / "tree", late),
                out,
                [self.SPARED, self.MULTIPLY],
            )
        )
        whole = _stats(
            self._ratio(
                weights_dir,
                tmp_path,
                _tree(tmp_path / "whole", _scaled),
                tmp_path / "b",
                [self.SPARED, self.MULTIPLY],
            )
        ).stats
        pd.testing.assert_frame_equal(result.stats, whole)
        assert set(result.stats["target_id"]) == {"T1"}
        manifest = _manifest(out)
        assert manifest["target_coverage"]["left_out"]["zero denominator"] == {
            "count": 1,
            "ids": [["T2"]],
        }
        assert manifest["steps"][0]["skipped"] == {"groups": 0, "leaves": 0}

    def test_a_region_of_no_area_that_holds_the_window_gives_the_table_without_it(
        self, weights_dir, tmp_path
    ):
        """Bit for bit the table of the same recentre without ``skip_zero``,
        with no group spared."""
        tree = _tree(tmp_path / "tree", _scaled)
        got = _stats(
            self._ratio(
                weights_dir,
                tmp_path,
                tree,
                tmp_path / "a",
                [self.SPARED, self.MULTIPLY],
            )
        )
        want = _stats(
            self._ratio(
                weights_dir,
                tmp_path,
                tree,
                tmp_path / "b",
                [self.RECENTRE, self.MULTIPLY],
            )
        ).stats
        pd.testing.assert_frame_equal(got.stats, want)
        assert _manifest(tmp_path / "a")["steps"][0]["skipped"] == {
            "groups": 0,
            "leaves": 0,
        }
        assert "skip_zero" not in _manifest(tmp_path / "b")["steps"][0]

    @pytest.mark.parametrize(
        "area",
        [{"u1": 2.0, "u2": 3.0}, "zero in 2050 alone"],
        ids=["with area", "zero in one year"],
    )
    def test_a_region_that_weighs_something_is_still_refused(
        self, weights_dir, tmp_path, area
    ):
        """It went red with every short group spared."""
        tree = _tree(tmp_path / "tree", self._gap)
        steps = [self.SPARED, self.MULTIPLY]
        if area == "zero in 2050 alone":
            table = _table(
                tmp_path / "area-years.parquet",
                {
                    "region": [u for u in ("u1", "u2") for _ in YEARS],
                    "yr": YEARS * 2,
                    "ha": [2.0] * len(YEARS) + [0.0, 1.0, 1.0, 1.0],
                },
            )
            raw = _raw(
                weights_dir,
                tree,
                tmp_path / "a",
                [_join("area", table, "ha")],
                steps=steps,
                kind="ratio",
                denominator_col="area",
            )
        else:
            raw = self._ratio(weights_dir, tmp_path, tree, tmp_path / "a", steps, area)
        with pytest.raises(
            ValueError, match=r"lacks a value in some year of 2050-2051"
        ):
            _stats(raw)

    @pytest.mark.parametrize(
        "steps,joins,data,match",
        [
            (
                [{"op": "exp", "skip_zero": "area", "at": "source"}],
                ["area"],
                {"kind": "ratio", "denominator_col": "area"},
                r"op 'exp' takes no skip_zero",
            ),
            (
                [
                    {
                        "op": "recentre",
                        "window": [2050, 2051],
                        "skip_zero": "pop",
                        "at": "source",
                    }
                ],
                ["area"],
                {"kind": "ratio", "denominator_col": "area"},
                r"skips where 'pop' is zero, which is not a join",
            ),
            (
                [
                    {
                        "op": "recentre",
                        "window": [2050, 2051],
                        "skip_zero": "price",
                        "at": "source",
                    },
                    {"op": "multiply", "by": "price", "at": "source"},
                ],
                ["area", "price"],
                {"kind": "ratio", "denominator_col": "area"},
                r"skips where 'price' is zero, which is not the denominator of a ratio",
            ),
            (
                [
                    {
                        "op": "recentre",
                        "window": [2050, 2051],
                        "skip_zero": "area",
                        "at": "source",
                    },
                    {"op": "multiply", "by": "area", "at": "source"},
                ],
                ["area"],
                {"denominator_col": "area"},
                r"skips where 'area' is zero, which is not the denominator of a ratio",
            ),
            (
                [
                    {
                        "op": "recentre",
                        "window": [2050, 2051],
                        "skip_zero": "area",
                        "at": "source",
                    },
                ],
                ["area at file"],
                {"kind": "ratio", "denominator_col": "area"},
                r"skips where 'area' is zero, joined at file",
            ),
        ],
        ids=[
            "not a recentre",
            "not a join",
            "not the denominator",
            "not a ratio",
            "at another point",
        ],
    )
    def test_a_skip_zero_that_does_not_fit_is_refused(
        self, weights_dir, tmp_path, steps, joins, data, match
    ):
        """Each went red with its check left out."""
        made = {
            "area": _join("area", "/a.parquet", "ha"),
            "area at file": _join("area", "/a.parquet", "ha", at="file"),
            "price": _join("price", "/p.parquet", "usd"),
        }
        with pytest.raises(ValueError, match=match):
            MonteCarloPipelineConfig.model_validate(
                _raw(
                    weights_dir,
                    tmp_path / "tree",
                    tmp_path / "out",
                    [made[j] for j in joins],
                    steps=steps,
                    **data,
                )
            )

    def test_the_reduce_refuses_leaves_made_without_it(self, weights_dir, tmp_path):
        """A recentre that sets no skip_zero has the identity it had
        before the field was, and one that sets it another."""
        from cil_regionalization.steps import StepConfig

        assert "skip_zero" not in StepConfig(**self.RECENTRE).identity()
        assert StepConfig(**self.SPARED).identity()["skip_zero"] == "area"
        tree = _tree(tmp_path / "tree", _scaled)
        raw = self._ratio(
            weights_dir,
            tmp_path,
            tree,
            tmp_path / "out",
            [self.RECENTRE, self.MULTIPLY],
        )
        raw["output"]["write_leaves"] = True
        _stats(raw, stage="aggregate")
        raw["output"].update(stem="again", leaves_stem="statistics")
        raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": None}}
        _stats(raw, stage="reduce")
        raw["step"] = [self.SPARED, self.MULTIPLY]
        with pytest.raises(ValueError, match=r"aggregated with steps = \["):
            _stats(raw, stage="reduce")

    def test_the_dry_run_says_what_is_spared(self, weights_dir, tmp_path):
        plan = _stats(
            self._ratio(
                weights_dir,
                tmp_path,
                _tree(tmp_path / "tree", _scaled),
                tmp_path / "out",
                [self.SPARED, self.MULTIPLY],
            ),
            dry_run=True,
        )
        lines = [line.strip() for line in plan.notes]
        assert (
            "step 1 at source: recentre over 2050-2051, a group with area zero "
            "in every row spared" in lines
        )
