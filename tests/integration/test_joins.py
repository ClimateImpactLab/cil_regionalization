"""Tables joined onto the leaves as named columns, and the uses that name
them. The tree is the pipeline tests' own: u1 lies wholly in T1 and u2
half in T1 and half in T2."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import pandas as pd
import pytest

from cil_regionalization import joins
from cil_regionalization.apply import WeightsArtifact
from cil_regionalization.pipelines import montecarlo
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from tests.integration.test_montecarlo_pipeline import (
    _LEVELS,
    _build_netcdf_tree,
    _build_subtract_tree,
    _build_tree,
    _pipeline_cfg,
    _weights_artifact,
)
from tests import under_disk

YEARS = [2050, 2051, 2080, 2081]


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    """The pipeline tests' artifact, T1 and T2 over u1 and u2."""
    return _weights_artifact(tmp_path, ["T1", "T2"])


def _table(path: Path, rows: dict) -> str:
    pd.DataFrame(rows).to_parquet(path, index=False)
    return str(path)


def _by_unit_year(path: Path, name: str, per_unit: dict) -> str:
    """A table of one value a unit, the same in every year."""
    units = [u for u in per_unit for _ in YEARS]
    return _table(
        path,
        {
            "region": units,
            "yr": YEARS * len(per_unit),
            name: [per_unit[u] for u in units],
        },
    )


def _join(name: str, path: str, value: str, **extra) -> dict:
    return {
        "name": name,
        "path": path,
        "format": "parquet",
        "value": value,
        "keys": {"region": "unit_id", "yr": "year"},
        "at": "source",
        **extra,
    }


def _multiply(name: str) -> dict:
    """A step that multiplies the value by the join ``name``."""
    return {"op": "multiply", "by": name, "at": "source"}


def _raw(weights_dir, tree, out, joins, steps=(), **data) -> dict:
    raw = _pipeline_cfg(weights_dir, tree, out, levels=_LEVELS).model_dump()
    raw["join"] = joins
    raw["step"] = list(steps)
    raw["data"].update(data)
    return raw


def _run(raw, **kwargs):
    return run_pipeline(MonteCarloPipelineConfig.model_validate(raw), **kwargs)


def _manifest(out: Path) -> dict:
    return json.loads((out / "statistics.manifest.json").read_text())


class TestUses:
    def test_a_joined_denominator_after_the_difference_is_a_ratio_of_totals(
        self, weights_dir, tmp_path
    ):
        """Every difference is 7, and the denominators are 2 for u1 and 4
        for u2. T1 is (7 + 7 * 0.5) / (2 + 4 * 0.5) and T2 is
        (7 * 0.5) / (4 * 0.5), where a mean of the ratios would give T1
        (3.5 + 1.75 * 0.5) / 1.5. It went red with a leaf's denominator
        and a subtraction refused together whatever the denominator."""
        tree = tmp_path / "tree"
        _build_subtract_tree(tree, _LEVELS)
        table = _by_unit_year(
            tmp_path / "pop.parquet", "people", {"u1": 2.0, "u2": 4.0}
        )
        raw = _raw(
            weights_dir,
            tree,
            tmp_path / "out",
            [_join("pop", table, "people")],
            kind="ratio",
            denominator_col="pop",
        )
        raw["tree"]["subtract_filename"] = "histclim.parquet"
        stats = _run(raw).stats
        values = stats.groupby("target_id")["value"].unique()
        assert values["T1"].tolist() == [10.5 / 4.0]
        assert values["T2"].tolist() == [3.5 / 2.0]

    def test_a_joined_denominator_is_not_read_from_a_netcdf_leaf(
        self, weights_dir, tmp_path
    ):
        """It went red with the denominator asked of the leaf file."""
        pytest.importorskip("xarray")
        tree = tmp_path / "tree"
        _build_netcdf_tree(tree, _LEVELS)
        table = _by_unit_year(
            tmp_path / "pop.parquet", "people", {"u1": 2.0, "u2": 4.0}
        )
        raw = _raw(
            weights_dir,
            tree,
            tmp_path / "out",
            [_join("pop", table, "people")],
            kind="ratio",
            denominator_col="pop",
        )
        raw["tree"]["filename"] = "damages.nc4"
        raw["data"].update(format="netcdf", region_dim="spatial_thing")
        assert len(_run(raw).stats) > 0

    def test_a_ratio_takes_a_row_the_table_lacks_out_of_both_sums(
        self, weights_dir, tmp_path
    ):
        """The table lacks u2, which under on_missing = 'nan' takes u2 out of
        both sums, as a u2 with no value does. T1 then rests on u1 alone,
        and its weight_share says so. T2, all of whose basis is u2, has no
        member behind its statistics, so they have no share. It went red
        with the refusal of on_missing = 'nan' for a ratio, and with a
        ratio's denominator summed over every source."""
        lacking, valueless = tmp_path / "lacking", tmp_path / "valueless"
        _build_tree(lacking, _LEVELS)
        _build_tree(valueless, _LEVELS)
        for path in valueless.rglob("damages.parquet"):
            leaf = pd.read_parquet(path)
            leaf.loc[leaf["unit_id"] == "u2", "value"] = math.nan
            leaf.to_parquet(path, index=False)
        only_u1 = _by_unit_year(tmp_path / "u1.parquet", "people", {"u1": 2.0})
        both = _by_unit_year(
            tmp_path / "both.parquet", "people", {"u1": 2.0, "u2": 4.0}
        )
        ratio = {"kind": "ratio", "denominator_col": "pop"}
        a = _run(
            _raw(
                weights_dir,
                lacking,
                tmp_path / "a",
                [_join("pop", only_u1, "people", on_missing="nan")],
                **ratio,
            )
        ).stats
        b = _run(
            _raw(
                weights_dir,
                valueless,
                tmp_path / "b",
                [_join("pop", both, "people")],
                **ratio,
            )
        ).stats
        pd.testing.assert_frame_equal(a, b)
        frame = WeightsArtifact.load(weights_dir).frame
        basis = frame[frame["target_id"] == "T1"].set_index("unit_id")["area_raw"]
        shares = a.groupby("target_id")["weight_share"].unique()
        assert shares["T1"].tolist() == [float(basis["u1"] / basis.sum())]
        assert all(math.isnan(share) for share in shares["T2"])

    def test_a_factor_gives_what_the_multiplied_leaves_give(
        self, weights_dir, tmp_path
    ):
        """It went red with the factor left out."""
        price = {"u1": 2.0, "u2": 3.0}
        tree, multiplied = tmp_path / "tree", tmp_path / "multiplied"
        _build_tree(tree, _LEVELS)
        _build_tree(multiplied, _LEVELS)
        for path in multiplied.rglob("damages.parquet"):
            leaf = pd.read_parquet(path)
            leaf["value"] = leaf["value"] * leaf["unit_id"].map(price)
            leaf.to_parquet(path, index=False)
        table = _by_unit_year(tmp_path / "price.parquet", "usd", price)
        joined = _run(
            _raw(
                weights_dir,
                tree,
                tmp_path / "a",
                [_join("price", table, "usd")],
                steps=[_multiply("price")],
            )
        ).stats
        plain = _run(_raw(weights_dir, multiplied, tmp_path / "b", [])).stats
        pd.testing.assert_frame_equal(joined, plain)

    def test_a_country_table_and_a_national_price_compose_without_weights(
        self, tmp_path
    ):
        """The first join adds a country code, which only the second keys
        on, and the second multiplies the value by its country's price.
        Neither column is left on the statistics. It went red with the
        joined columns kept, when they were taken as dimensions."""
        price = {"AAA": 2.0, "BBB": 3.0}
        country = {"u1": "AAA", "u2": "BBB"}
        tree, multiplied = tmp_path / "tree", tmp_path / "multiplied"
        _build_tree(tree, _LEVELS)
        _build_tree(multiplied, _LEVELS)
        for path in multiplied.rglob("damages.parquet"):
            leaf = pd.read_parquet(path)
            leaf["value"] = leaf["value"] * leaf["unit_id"].map(country).map(price)
            leaf.to_parquet(path, index=False)
        countries = _table(
            tmp_path / "countries.parquet",
            {"ir": list(country), "iso": list(country.values())},
        )
        prices = _table(
            tmp_path / "prices.parquet",
            {
                "iso": [c for c in price for _ in YEARS],
                "yr": YEARS * len(price),
                "usd": [price[c] for c in price for _ in YEARS],
            },
        )

        def raw(tree, out, joins, **data):
            r = _raw(None, tree, out, joins, **data)
            r["weights"] = None
            return r

        joins = [
            {
                **_join("country", countries, "iso"),
                "keys": {"ir": "unit_id"},
            },
            {**_join("price", prices, "usd"), "keys": {"iso": "country", "yr": "year"}},
        ]
        joined = _run(
            raw(tree, tmp_path / "a", joins, steps=[_multiply("price")])
        ).stats
        plain = _run(raw(multiplied, tmp_path / "b", [])).stats
        assert "country" not in joined.columns and "price" not in joined.columns
        pd.testing.assert_frame_equal(joined, plain)

    def test_a_netcdf_table_joins_as_a_parquet_one_does(self, weights_dir, tmp_path):
        xr = pytest.importorskip("xarray")
        tree = tmp_path / "tree"
        _build_tree(tree, _LEVELS)
        price = {"u1": 2.0, "u2": 3.0}
        parquet = _by_unit_year(tmp_path / "price.parquet", "usd", price)
        netcdf = tmp_path / "price.nc"
        frame = pd.read_parquet(parquet).set_index(["region", "yr"])
        xr.Dataset.from_dataframe(frame).to_netcdf(netcdf)
        a = _run(
            _raw(
                weights_dir,
                tree,
                tmp_path / "a",
                [_join("price", parquet, "usd")],
                steps=[_multiply("price")],
            )
        ).stats
        b = _run(
            _raw(
                weights_dir,
                tree,
                tmp_path / "b",
                [_join("price", str(netcdf), "usd", format="netcdf")],
                steps=[_multiply("price")],
            )
        ).stats
        pd.testing.assert_frame_equal(a, b)


class TestAZeroDenominator:
    """u2's GDP is zero in every year, and T2 is half of u2 alone, so T2's
    denominator sums to zero. The run is weighted by model, where a
    group with no value was refused as weights that sum to zero."""

    @staticmethod
    def _raw(weights_dir, tmp_path) -> dict:
        tree = tmp_path / "tree"
        _build_subtract_tree(tree, _LEVELS)
        table = _by_unit_year(tmp_path / "gdp.parquet", "usd", {"u1": 2.0, "u2": 0.0})
        raw = _raw(
            weights_dir,
            tree,
            tmp_path / "out",
            [_join("gdp", table, "usd")],
            kind="ratio",
            denominator_col="gdp",
        )
        raw["tree"]["subtract_filename"] = "histclim.parquet"
        weights = tmp_path / "model_weights.tsv"
        pd.DataFrame({"model": ["z0", "z1", "z2"], "weight": [0.6, 0.3, 0.1]}).to_csv(
            weights, sep="\t", index=False
        )
        raw["stats"].update(
            model_weights=str(weights),
            model_weight_level="zeppelin",
            quantile_method="inverted_cdf",
            summation="exact",
        )
        return raw

    @staticmethod
    def _says_why(target_coverage: dict) -> None:
        assert target_coverage["left_out"]["zero denominator"] == {
            "count": 1,
            "ids": [["T2"]],
        }

    def test_one_stage_leaves_the_target_out_and_says_why(
        self, weights_dir, tmp_path, caplog
    ):
        """T1 is (7 + 7 * 0.5) / (2 + 0 * 0.5), since u2's half keeps its
        numerator. It went red with the run refused, naming T2 and the
        weights."""
        with caplog.at_level(logging.WARNING):
            stats = _run(self._raw(weights_dir, tmp_path)).stats
        assert set(stats["target_id"]) == {"T1"}
        assert set(stats["value"]) == {10.5 / 2.0}
        self._says_why(_manifest(tmp_path / "out")["target_coverage"])
        assert "denominator 'gdp' sums to zero: 1" in caplog.text

    def test_two_stages_leave_it_out_and_say_why(self, weights_dir, tmp_path):
        """It went red with the reduce refused, naming T2 and the
        weights."""
        raw = self._raw(weights_dir, tmp_path)
        one = _run(raw).stats
        raw["output"].update(dir=str(tmp_path / "stages"), write_leaves=True)
        _run(raw, stage="aggregate")
        raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": None}}
        two = _run(raw, stage="reduce").stats
        pd.testing.assert_frame_equal(
            one.reset_index(drop=True), two.reset_index(drop=True), check_exact=True
        )
        self._says_why(_manifest(tmp_path / "stages")["target_coverage"])


class TestTheTable:
    """What is wrong with a table is refused before the tree is walked."""

    def _refused(self, weights_dir, tmp_path, rows, match, **join):
        tree = tmp_path / "tree"
        _build_tree(tree, _LEVELS)
        table = _table(tmp_path / "price.parquet", rows)
        raw = _raw(
            weights_dir,
            tree,
            tmp_path / "out",
            [_join("price", table, "usd", **join)],
            steps=[_multiply("price")],
        )
        with pytest.raises(ValueError, match=match):
            _run(raw, dry_run=True)

    @staticmethod
    def _rows(**change) -> dict:
        rows = {
            "region": [u for u in ("u1", "u2") for _ in YEARS],
            "yr": YEARS * 2,
            "usd": [2.0] * 4 + [3.0] * 4,
        }
        return {**rows, **change}

    def test_a_key_that_repeats_is_refused(self, weights_dir, tmp_path):
        """It went red with the repeats let through."""
        rows = self._rows()
        rows = {k: v + v[:1] for k, v in rows.items()}
        self._refused(weights_dir, tmp_path, rows, r"share their keys .*'u1'")

    def test_a_value_that_is_not_a_number_is_refused(self, weights_dir, tmp_path):
        """It went red with the value's kind not looked at."""
        rows = self._rows(usd=["2"] * 8)
        self._refused(weights_dir, tmp_path, rows, r"holds string values, and a use")

    def test_a_table_of_statistics_is_refused_by_name(self, weights_dir, tmp_path):
        rows = {**self._rows(), "statistic": ["mean"] * 8}
        self._refused(weights_dir, tmp_path, rows, r"price\.parquet holds statistics")

    def test_a_key_of_another_kind_is_refused(self, weights_dir, tmp_path):
        """It went red with the kinds not compared."""
        rows = self._rows(region=[1] * 4 + [2] * 4)
        self._refused(
            weights_dir, tmp_path, rows, r"region .* holds integer values and unit_id"
        )

    def test_a_key_that_matches_nothing_is_refused(self, weights_dir, tmp_path):
        """It went red with no check of the overlap, when the rows the
        run declares were refused as missing instead."""
        rows = self._rows(region=["x1"] * 4 + ["x2"] * 4)
        self._refused(weights_dir, tmp_path, rows, r"The key maps the wrong column")

    def test_a_row_the_run_declares_is_refused_when_missing(
        self, weights_dir, tmp_path
    ):
        """It went red with the check left to the leaves."""
        rows = {k: v[:-1] for k, v in self._rows().items()}
        self._refused(
            weights_dir, tmp_path, rows, r"no value for 1 rows the run declares"
        )

    def test_a_nan_value_is_a_missing_row(self, weights_dir, tmp_path):
        rows = self._rows(usd=[2.0] * 4 + [3.0] * 3 + [math.nan])
        self._refused(
            weights_dir, tmp_path, rows, r"no value for 1 rows the run declares"
        )

    def test_a_fixed_value_of_another_kind_is_refused(self, weights_dir, tmp_path):
        rows = {**self._rows(), "crop": ["maize"] * 8}
        self._refused(
            weights_dir,
            tmp_path,
            rows,
            r"fixed crop = 1 has kind integer",
            fixed={"crop": 1},
        )


class TestTheRecord:
    def test_the_manifest_records_the_table_and_what_it_lacks(
        self, weights_dir, tmp_path
    ):
        """The table has a unit the run does not and lacks u2 in 2081,
        which on_missing = 'nan' lets through and counts in every
        leaf."""
        tree = tmp_path / "tree"
        _build_tree(tree, _LEVELS)
        rows = TestTheTable._rows()
        rows = {k: v[:-1] + [v[0]] for k, v in rows.items()}
        rows["region"][-1] = "u9"
        table = _table(tmp_path / "price.parquet", rows)
        out = tmp_path / "out"
        result = _run(
            _raw(
                weights_dir,
                tree,
                out,
                [_join("price", table, "usd", on_missing="nan")],
                steps=[_multiply("price")],
            )
        )
        record = _manifest(out)["joins"][0]
        assert record["name"] == "price" and record["path"] == under_disk(table)
        assert record["unmatched"]["region"] == {"count": 1, "first": ["u9"]}
        assert record["lacking"]["count"] == 1
        assert record["missing"] == {"rows": 6, "leaves": 6}
        assert {r["join_missing"]["price"] for r in result.leaf_reports} == {1}
        assert len(record["sha256"]) == 64

    def test_a_run_without_joins_records_none(self, weights_dir, tmp_path):
        tree = tmp_path / "tree"
        _build_tree(tree, _LEVELS)
        out = tmp_path / "out"
        result = _run(_raw(weights_dir, tree, out, []))
        assert "joins" not in _manifest(out)
        assert all("join_missing" not in r for r in result.leaf_reports)

    def test_a_leaf_row_the_table_lacks_is_refused_by_the_leaf(self, tmp_path):
        """Without weights the regions are not known before the leaves, so
        the leaf refuses. It went red with on_missing not looked at."""
        tree = tmp_path / "tree"
        _build_tree(tree, _LEVELS)
        table = _table(
            tmp_path / "price.parquet",
            {"region": ["u1"] * 4, "yr": YEARS, "usd": [2.0] * 4},
        )
        raw = _raw(
            None,
            tree,
            tmp_path / "out",
            [_join("price", table, "usd")],
            steps=[_multiply("price")],
        )
        raw["weights"] = None
        with pytest.raises(
            ValueError, match=r"join 'price': 4 of 8 rows of .* have no value"
        ):
            _run(raw)


class TestTheRowsATableLacks:
    """The count made before a leaf is read, on a table with gaps in
    several level combinations."""

    UNITS = ["u1", "u2", "u3", "u4"]
    YEARS = [2020, 2021, 2022, 2030]
    LEAVES = [("k0", "z0"), ("k0", "z1"), ("k1", "z0"), ("k1", "z2")]
    # (unit, year, kumquat, quince) of each row the table has no value
    # for, in the order the check meets them
    GONE = [
        ("u1", 2020, "k0", "z0"),
        ("u1", 2021, "k0", "z0"),
        ("u1", 2022, "k0", "z0"),
        ("u1", 2030, "k0", "z0"),
        ("u2", 2020, "k0", "z0"),
        ("u3", 2020, "k1", "z0"),
        ("u4", 2021, "k1", "z0"),
        ("u4", 2022, "k1", "z2"),
    ]
    EMPTY = [
        ("u2", 2021, "k0", "z1"),
        ("u3", 2030, "k0", "z1"),
        ("u4", 2030, "k1", "z0"),
        ("u1", 2020, "k1", "z2"),
    ]
    # gone as well, and never asked for: a year outside the run's, and
    # two combinations no leaf has
    NOT_NEEDED = [
        ("u1", 2025, "k0", "z0"),
        ("u1", 2020, "k1", "z1"),
        ("u2", 2020, "k0", "z2"),
    ]

    # the first ten the check meets: block by block in the leaves' order,
    # and in a block by unit and then by year
    FIRST = [
        ("u1", 2020, "k0", "z0"),
        ("u1", 2021, "k0", "z0"),
        ("u1", 2022, "k0", "z0"),
        ("u1", 2030, "k0", "z0"),
        ("u2", 2020, "k0", "z0"),
        ("u2", 2021, "k0", "z1"),
        ("u3", 2030, "k0", "z1"),
        ("u3", 2020, "k1", "z0"),
        ("u4", 2021, "k1", "z0"),
        ("u4", 2030, "k1", "z0"),
    ]
    FOUND = {
        "count": 12,
        "first": [dict(zip(("region", "year", "k", "z"), row)) for row in FIRST],
    }

    def _frame(self) -> pd.DataFrame:
        frame = pd.DataFrame(
            [
                (u, y, k, z, 1.0)
                for k in ("k0", "k1")
                for z in ("z0", "z1", "z2")
                for u in self.UNITS
                for y in range(2019, 2032)
            ],
            columns=["region", "year", "k", "z", "usd"],
        )
        at = frame.set_index(["region", "year", "k", "z"]).index
        frame.loc[at.isin(self.EMPTY), "usd"] = float("nan")
        return frame[~at.isin(self.GONE + self.NOT_NEEDED)].reset_index(drop=True)

    def _lacking(self, frame: pd.DataFrame) -> dict:
        config = joins.JoinConfig(
            name="price",
            path="built here",
            format="parquet",
            value="usd",
            keys={"region": "unit_id", "year": "year", "k": "kumquat", "z": "quince"},
            at="source",
            on_missing="nan",
        )
        table = joins.JoinTable(
            config=config, frame=frame, sha256="0" * 64, file_rows=len(frame)
        )
        leaves = pd.DataFrame(
            [(b, k, z) for b in ("b0", "b1") for k, z in self.LEAVES],
            columns=["batch", "kumquat", "quince"],
        )
        known = {"unit_id": pd.Series(self.UNITS)}
        (record,) = joins.check_up_front([table], known, "year", self.YEARS, leaves)
        return record["lacking"]

    def test_gaps_in_several_combinations_are_counted_and_the_first_shown(self):
        """A row gone and a value empty both count, a row nobody asks
        for does not, and the record shows the first ten."""
        assert self._lacking(self._frame()) == self.FOUND

    def test_a_key_the_table_repeats_changes_neither(self):
        """`load_table` refuses a key that repeats, so only a table built
        here reaches the check with one. Each row asked for and not
        found still counts once."""
        frame = self._frame()
        twice = frame[(frame["k"] == "k1") | (frame["region"] == "u2")]
        assert self._lacking(pd.concat([frame, twice], ignore_index=True)) == self.FOUND


class TestTheConfig:
    @staticmethod
    def _raw(weights_dir, tmp_path, joins, **data) -> dict:
        return _raw(weights_dir, tmp_path / "tree", tmp_path / "out", joins, **data)

    @pytest.mark.parametrize(
        "change,match",
        [
            ({"at": "target"}, r"at = 'target' is not built yet"),
            ({"path": "gs://a/b.parquet"}, r"is remote, and a join reads a local"),
            ({"name": "zeppelin"}, r"has the name of a tree level"),
            ({"name": "value"}, r"has the name of data.value_col"),
            ({"name": "price_mean"}, r"has a name that marks statistics"),
            ({"fixed": {"yr": 2050}}, r"are in both keys and fixed"),
        ],
    )
    def test_a_join_that_does_not_fit_is_refused(
        self, weights_dir, tmp_path, change, match
    ):
        join = {**_join("price", "/t.parquet", "usd"), **change}
        with pytest.raises(ValueError, match=match):
            MonteCarloPipelineConfig.model_validate(
                self._raw(
                    weights_dir, tmp_path, [join], steps=[_multiply(join["name"])]
                )
            )

    def test_at_has_no_default(self, weights_dir, tmp_path):
        join = _join("price", "/t.parquet", "usd")
        del join["at"]
        with pytest.raises(ValueError, match=r"join\.0\.at\s+Field required"):
            MonteCarloPipelineConfig.model_validate(
                self._raw(weights_dir, tmp_path, [join], steps=[_multiply("price")])
            )

    def test_a_join_nothing_uses_is_refused(self, weights_dir, tmp_path):
        """It went red with an unused join let through."""
        with pytest.raises(ValueError, match=r"joins \['price'\] are used by nothing"):
            MonteCarloPipelineConfig.model_validate(
                self._raw(weights_dir, tmp_path, [_join("price", "/t.parquet", "usd")])
            )

    def test_a_key_on_a_later_join_is_refused(self, weights_dir, tmp_path):
        first = {**_join("price", "/p.parquet", "usd"), "keys": {"iso": "country"}}
        second = {**_join("country", "/c.parquet", "iso"), "keys": {"ir": "unit_id"}}
        with pytest.raises(ValueError, match=r"keys on \['country'\], which is not"):
            MonteCarloPipelineConfig.model_validate(
                self._raw(
                    weights_dir, tmp_path, [first, second], steps=[_multiply("price")]
                )
            )

    def test_a_denominator_of_the_leaf_still_refuses_a_subtraction(
        self, weights_dir, tmp_path
    ):
        raw = self._raw(
            weights_dir, tmp_path, [], kind="ratio", denominator_col="people"
        )
        raw["tree"]["subtract_filename"] = "histclim.parquet"
        with pytest.raises(ValueError, match=r"denominator_col of the leaf"):
            MonteCarloPipelineConfig.model_validate(raw)


class TestTheTwoStages:
    @staticmethod
    def _aggregated(weights_dir, tmp_path) -> tuple[dict, Path]:
        tree = tmp_path / "tree"
        _build_tree(tree, _LEVELS)
        table = _by_unit_year(tmp_path / "price.parquet", "usd", {"u1": 2.0, "u2": 3.0})
        raw = _raw(
            weights_dir,
            tree,
            tmp_path / "out",
            [_join("price", table, "usd")],
            steps=[_multiply("price")],
        )
        raw["output"]["write_leaves"] = True
        _run(raw, stage="aggregate")
        raw["output"].update(stem="again", leaves_stem="statistics")
        raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": None}}
        return raw, Path(table)

    def test_the_reduce_takes_the_leaves_of_the_same_join(self, weights_dir, tmp_path):
        raw, _ = self._aggregated(weights_dir, tmp_path)
        result = _run(raw, stage="reduce")
        assert len(result.stats) > 0
        assert _manifest_of(raw)["joins"][0]["missing"] == {"rows": 0, "leaves": 0}

    def test_the_reduce_refuses_leaves_of_another_table(self, weights_dir, tmp_path):
        """It went red with the tables' hashes not compared."""
        raw, table = self._aggregated(weights_dir, tmp_path)
        _by_unit_year(table, "usd", {"u1": 2.0, "u2": 5.0})
        with pytest.raises(ValueError, match=r"not the one the leaves were aggregated"):
            _run(raw, stage="reduce")

    def test_the_reduce_refuses_leaves_joined_when_the_config_has_no_join(
        self, weights_dir, tmp_path
    ):
        """It went red with only the config's own keys compared."""
        raw, _ = self._aggregated(weights_dir, tmp_path)
        raw["join"] = []
        raw["step"] = []
        with pytest.raises(ValueError, match=r"aggregated with joins = \["):
            _run(raw, stage="reduce")

    def test_a_table_that_changes_during_the_run_is_refused(
        self, weights_dir, tmp_path, monkeypatch
    ):
        """It went red with the worker's hash not compared."""
        tree = tmp_path / "tree"
        _build_tree(tree, _LEVELS)
        table = _by_unit_year(tmp_path / "price.parquet", "usd", {"u1": 2.0, "u2": 3.0})
        raw = _raw(
            weights_dir,
            tree,
            tmp_path / "out",
            [_join("price", table, "usd")],
            steps=[_multiply("price")],
        )
        real = montecarlo._init_worker

        def changed(*args, **kwargs):
            _by_unit_year(Path(table), "usd", {"u1": 2.0, "u2": 4.0})
            return real(*args, **kwargs)

        monkeypatch.setattr(montecarlo, "_init_worker", changed)
        with pytest.raises(ValueError, match=r"join tables this worker loaded"):
            _run(raw)


def _manifest_of(raw: dict) -> dict:
    out = Path(raw["output"]["dir"])
    return json.loads((out / f"{raw['output']['stem']}.manifest.json").read_text())


def test_the_dry_run_says_what_it_found(weights_dir, tmp_path):
    tree = tmp_path / "tree"
    _build_tree(tree, _LEVELS)
    table = _by_unit_year(tmp_path / "price.parquet", "usd", {"u1": 2.0, "u2": 3.0})
    plan = _run(
        _raw(
            weights_dir,
            tree,
            tmp_path / "out",
            [_join("price", table, "usd")],
            steps=[_multiply("price")],
        ),
        dry_run=True,
    )
    assert any(
        "join price: 8 rows of" in note
        and "rows the run declares and the table lacks: 0" in note
        for note in plan.notes
    )
