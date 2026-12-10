"""Application layer acceptance tests.

Artifacts are built in memory from hand-written frames so every expected
number can be derived on paper; one round-trip test goes through the
polygon backend, `write_result`, and `WeightsArtifact.load` to prove the
on-disk path carries everything application needs.

The nested fixture: two countries, three level-2 targets, six source
units, one of which (s3) straddles two level-2 targets inside country C1.

    level 1 (adm0):        C1                    C2
    level 2 (adm0, code):  (C1, 001) (C1, 002)   (C2, 001)
    sources:  s1 -> (C1, 001) 1.0     s4 -> (C2, 001) 1.0
              s2 -> (C1, 001) 1.0     s5 -> (C2, 001) 1.0
              s3 -> (C1, 001) 0.25,   s6 -> (C2, 001) 1.0
                    (C1, 002) 0.75

Level-2 code "001" repeats across countries on purpose: with a display
name attached to it, this is exactly the shared-name pattern (the same
ADM1 name in two countries) that name-based joins merge silently.
"""

from __future__ import annotations

import itertools
import logging

import numpy as np
import pandas as pd
import pytest

from cil_regionalization.apply import (
    WeightsArtifact,
    _distinct_count,
    _first_rows,
    _group_codes,
    _rows_in,
    apply_weights,
)
from cil_regionalization.config import SourceUnitPolicies
from cil_regionalization.schema import OutputSchema, SourceUnits

SOURCE_VERSION = "units-v1"


def _artifact(
    frame: pd.DataFrame,
    *,
    id_fields: list[str],
    normalization: str,
    weight_names: list[str] = ["pop"],
    source_keys: list[str] = ["unit_id"],
    source_version: str | None = SOURCE_VERSION,
) -> WeightsArtifact:
    schema = OutputSchema(
        id_fields=tuple(id_fields),
        weight_names=tuple(weight_names),
        source_units=SourceUnits.from_string_ids(source_keys),
        normalization=normalization,
    )
    return WeightsArtifact(
        frame=frame,
        schema=schema,
        regions_version="targets-v1",
        source_version=source_version,
    )


def _level1_artifact() -> WeightsArtifact:
    frame = pd.DataFrame(
        {
            "adm0": ["C1", "C1", "C1", "C2", "C2", "C2"],
            "unit_id": ["s1", "s2", "s3", "s4", "s5", "s6"],
            "popwt": [1.0] * 6,
        }
    )
    return _artifact(frame, id_fields=["adm0"], normalization="per_source")


def _level2_artifact() -> WeightsArtifact:
    frame = pd.DataFrame(
        {
            "adm0": ["C1", "C1", "C1", "C1", "C2", "C2", "C2"],
            "code": ["001", "001", "001", "002", "001", "001", "001"],
            "unit_id": ["s1", "s2", "s3", "s3", "s4", "s5", "s6"],
            "popwt": [1.0, 1.0, 0.25, 0.75, 1.0, 1.0, 1.0],
        }
    )
    return _artifact(frame, id_fields=["adm0", "code"], normalization="per_source")


def _mc_data() -> pd.DataFrame:
    """Six units by two scenarios by two years, deterministic values.

    Column names are deliberately unlike the production dims: nothing in
    the application layer may depend on names like gcm or rcp.
    """
    units = ["s1", "s2", "s3", "s4", "s5", "s6"]
    rows = []
    for i, (unit, scn, year) in enumerate(
        itertools.product(units, ["scn_a", "scn_b"], [2050, 2051])
    ):
        rows.append(
            {
                "unit_id": unit,
                "banana_dim": scn,
                "t": year,
                "country": "C1" if unit in ("s1", "s2", "s3") else "C2",
                "value": 10.0 + 3.0 * i,
            }
        )
    return pd.DataFrame(rows)


class TestRatioParts:
    """A ratio's result keeps each target's numerator and denominator
    beside its ratio, every row of them, so a coarser ratio can be summed
    from them later. One target over s1 and s2, each at weight 1."""

    @staticmethod
    def _apply(value, den, kind="ratio"):
        frame = pd.DataFrame(
            {"adm0": ["C", "C"], "unit_id": ["s1", "s2"], "popwt": [1.0, 1.0]}
        )
        data = pd.DataFrame({"unit_id": ["s1", "s2"], "value": value, "den": den})
        return apply_weights(
            _artifact(frame, id_fields=["adm0"], normalization="per_source"),
            data if kind == "ratio" else data.drop(columns="den"),
            kind=kind,
            weight="pop",
            data_version=SOURCE_VERSION,
            value_col="value",
            denominator_col="den" if kind == "ratio" else None,
        )

    def test_the_parts_hold_each_sum_beside_the_ratio(self):
        """It went red with no parts."""
        result = self._apply([1.0, 2.0], [10.0, 30.0])
        parts = result.parts
        assert list(parts.columns) == [
            "adm0",
            "value",
            "weight_share",
            "numerator",
            "denominator",
        ]
        assert parts[["numerator", "denominator"]].values.tolist() == [[3.0, 40.0]]
        pd.testing.assert_frame_equal(
            parts.drop(columns=["numerator", "denominator"]),
            result.frame,
            check_exact=True,
        )

    def test_a_zero_denominator_keeps_its_sums_where_the_ratio_has_no_row(self):
        """A state whose denominator sums to zero has both sides, so a
        country summed from its states still counts it."""
        result = self._apply([0.0, 0.0], [0.0, 0.0])
        assert result.frame.empty
        assert result.parts[["numerator", "denominator"]].values.tolist() == [
            [0.0, 0.0]
        ]
        assert np.isnan(result.parts["value"].item())

    def test_a_row_with_no_side_has_no_sums(self):
        result = self._apply([np.nan, np.nan], [10.0, 30.0])
        assert result.parts[["numerator", "denominator"]].isna().all(axis=None)

    def test_another_kind_has_no_parts(self):
        assert self._apply([1.0, 2.0], [10.0, 30.0], kind="extensive").parts is None

    def test_a_dimension_named_like_a_part_is_refused(self):
        frame = pd.DataFrame(
            {"adm0": ["C", "C"], "unit_id": ["s1", "s2"], "popwt": [1.0, 1.0]}
        )
        data = pd.DataFrame(
            {
                "unit_id": ["s1", "s2"],
                "value": [1.0, 2.0],
                "den": [10.0, 30.0],
                "numerator": ["a", "b"],
            }
        )
        with pytest.raises(ValueError, match="'numerator'"):
            apply_weights(
                _artifact(frame, id_fields=["adm0"], normalization="per_source"),
                data,
                kind="ratio",
                weight="pop",
                data_version=SOURCE_VERSION,
                value_col="value",
                denominator_col="den",
            )


class TestRatioBothSides:
    """A ratio's numerator and denominator run over the same sources, those
    with both sides, whichever side a source lacks. One target over s1 and
    s2, each at weight 1."""

    @staticmethod
    def _apply(value, den):
        frame = pd.DataFrame(
            {"adm0": ["C", "C"], "unit_id": ["s1", "s2"], "popwt": [1.0, 1.0]}
        )
        data = pd.DataFrame({"unit_id": ["s1", "s2"], "value": value, "den": den})
        return apply_weights(
            _artifact(frame, id_fields=["adm0"], normalization="per_source"),
            data,
            kind="ratio",
            weight="pop",
            data_version=SOURCE_VERSION,
            value_col="value",
            denominator_col="den",
        )

    def test_a_source_without_a_denominator_leaves_both_sums(self):
        """s2 has a value and no denominator. It went red with the
        numerator summed over every source, which gave 2 / 10."""
        result = self._apply([1.0, 1.0], [10.0, np.nan])
        assert result.frame["value"].tolist() == [0.1]
        assert result.frame["weight_share"].tolist() == [0.5]

    def test_a_source_without_a_value_leaves_both_sums(self):
        """The mirror. It went red with the denominator summed over every
        source, which gave 1 / 20."""
        result = self._apply([1.0, np.nan], [10.0, 10.0])
        assert result.frame["value"].tolist() == [0.1]
        assert result.frame["weight_share"].tolist() == [0.5]

    def test_the_mass_balance_takes_its_totals_over_the_same_sources(self):
        """Over every applied source the numerator's input is 3 and the sums
        hold 1, which the balance would refuse as mass lost. It went red
        with the balance's input taken over every applied source."""
        result = self._apply([1.0, 2.0], [10.0, np.nan])
        numerator, denominator = result.mass_balance, result.mass_balance_denominator
        assert numerator.source_total == numerator.target_total == 1.0
        assert denominator.source_total == denominator.target_total == 10.0

    def test_a_target_whose_sources_each_lack_a_side_is_nan(self):
        """s1 has no denominator and s2 no value, so no source has both. It
        went red with each sum over its own sources, which gave 1 / 10."""
        result = self._apply([1.0, np.nan], [np.nan, 10.0])
        assert np.isnan(result.frame["value"].item())
        assert result.frame["weight_share"].tolist() == [0.0]


class TestZeroDenominator:
    """A ratio's row whose denominator sums to zero has no ratio. Target A
    is s1 alone and target B s2 alone, each at weight 1, in two years."""

    @staticmethod
    def _apply(den_s2):
        frame = pd.DataFrame(
            {"adm0": ["A", "B"], "unit_id": ["s1", "s2"], "popwt": [1.0, 1.0]}
        )
        data = pd.DataFrame(
            {
                "unit_id": ["s1", "s1", "s2", "s2"],
                "t": [2050, 2051, 2050, 2051],
                "value": [3.0, 3.0, 5.0, 5.0],
                "den": [2.0, 2.0] + list(den_s2),
            }
        )
        return apply_weights(
            _artifact(frame, id_fields=["adm0"], normalization="per_source"),
            data,
            kind="ratio",
            weight="pop",
            data_version=SOURCE_VERSION,
            value_col="value",
            denominator_col="den",
        )

    def test_a_target_whose_denominator_is_zero_is_left_out_for_it(self, caplog):
        """B is not in the output, its report says why, and the line names
        the denominator. It went red with B a NaN row the report left out
        of every reason."""
        with caplog.at_level(logging.WARNING, logger="cil_regionalization.apply"):
            result = self._apply([0.0, 0.0])
        assert list(result.frame["adm0"]) == ["A", "A"]
        assert result.frame["value"].tolist() == [1.5, 1.5]
        assert result.targets.left_out == {
            "no weight": (),
            "no data": (),
            "zero denominator": (("B",),),
        }
        assert "denominator 'den' sums to zero: 1" in caplog.text
        assert "weights sum to zero" not in caplog.text

    def test_the_mass_balance_keeps_the_rows_left_out(self):
        """B's numerator is still the data's. It went red with the
        balance taken over the output, where B's 10 is missing."""
        result = self._apply([0.0, 0.0])
        assert result.mass_balance.source_total == result.mass_balance.target_total
        assert result.mass_balance.source_total == 16.0

    def test_a_year_whose_denominator_is_zero_is_left_out_and_not_the_target(self):
        """B keeps 2051 at a share of one, so nothing records the year it
        lost. It went red with B's 2050 a NaN row."""
        result = self._apply([0.0, 4.0])
        b = result.frame[result.frame["adm0"] == "B"]
        assert b["t"].tolist() == [2051] and b["value"].tolist() == [1.25]
        assert b["weight_share"].tolist() == [1.0]
        assert result.targets.left_out["zero denominator"] == ()
        assert result.targets.partial == ()

    def test_only_a_ratio_has_the_reason(self):
        """An extensive report keeps the two reasons it had."""
        frame = pd.DataFrame({"adm0": ["A"], "unit_id": ["s1"], "popwt": [1.0]})
        result = apply_weights(
            _artifact(frame, id_fields=["adm0"], normalization="per_source"),
            pd.DataFrame({"unit_id": ["s1"], "value": [0.0]}),
            kind="extensive",
            weight="pop",
            data_version=SOURCE_VERSION,
        )
        assert set(result.targets.left_out) == {"no weight", "no data"}


class TestFloat32Values:
    def test_values_read_as_float32_pass_the_mass_balance(self):
        """As a NetCDF leaf without a histclim difference comes in. The
        aggregation is float64, and the check went red summing the
        source in float32, which loses the ones beside 2^25."""
        frame = pd.DataFrame(
            {
                "adm0": ["A", "B", "C", "D", "E"],
                "unit_id": ["s1", "s2", "s3", "s4", "s5"],
                "popwt": 1.0,
            }
        )
        data = pd.DataFrame(
            {
                "unit_id": ["s1", "s2", "s3", "s4", "s5"],
                "value": np.array([2.0**25, 1.0, 1.0, 1.0, -(2.0**25)], np.float32),
            }
        )
        result = apply_weights(
            _artifact(frame, id_fields=["adm0"], normalization="per_source"),
            data,
            kind="extensive",
            weight="pop",
            data_version=SOURCE_VERSION,
        )
        assert result.mass_balance.source_total == result.mass_balance.target_total
        assert result.mass_balance.source_total == 3.0


class TestStatisticsRefused:
    def test_statistics_are_not_aggregated(self):
        """Per-unit quantiles summed across units give a number that is
        no quantile. It went red with the check not called."""
        data = _mc_data().assign(statistic="q50")
        with pytest.raises(
            ValueError,
            match=r"^The data holds statistics\. It has a 'statistic' column",
        ):
            apply_weights(
                _level1_artifact(),
                data,
                kind="extensive",
                weight="pop",
                data_version=SOURCE_VERSION,
            )


class TestExtensiveNestedLevels:
    def test_mass_balance_global_and_per_group_both_levels(self):
        data = _mc_data()
        for artifact in (_level1_artifact(), _level2_artifact()):
            result = apply_weights(
                artifact,
                data,
                kind="extensive",
                weight="pop",
                data_version=SOURCE_VERSION,
                group_col="country",
            )
            assert result.mass_balance is not None
            assert result.mass_balance.ok
            assert result.coverage.clean

    def test_levels_are_mutually_consistent(self):
        data = _mc_data()
        r1 = apply_weights(
            _level1_artifact(),
            data,
            kind="extensive",
            weight="pop",
            data_version=SOURCE_VERSION,
        )
        r2 = apply_weights(
            _level2_artifact(),
            data,
            kind="extensive",
            weight="pop",
            data_version=SOURCE_VERSION,
        )
        per_dim_1 = r1.frame.groupby(["adm0", "banana_dim", "t"])["value"].sum()
        per_dim_2 = r2.frame.groupby(["adm0", "banana_dim", "t"])["value"].sum()
        pd.testing.assert_series_equal(per_dim_1, per_dim_2)

    def test_dimensions_are_passthrough(self):
        result = apply_weights(
            _level2_artifact(),
            _mc_data(),
            kind="extensive",
            weight="pop",
            data_version=SOURCE_VERSION,
        )
        assert set(result.frame.columns) == {
            "adm0",
            "code",
            "banana_dim",
            "t",
            "country",
            "value",
            "weight_share",
        }
        assert set(result.frame["banana_dim"]) == {"scn_a", "scn_b"}
        assert set(result.frame["t"]) == {2050, 2051}

    def test_straddler_allocates_by_weight(self):
        data = _mc_data().query("banana_dim == 'scn_a' and t == 2050")
        result = apply_weights(
            _level2_artifact(),
            data,
            kind="extensive",
            weight="pop",
            data_version=SOURCE_VERSION,
        )
        s3_value = float(data.loc[data["unit_id"] == "s3", "value"].iloc[0])
        frame = result.frame.set_index(["adm0", "code"])
        # (C1, 002) contains only s3's 0.75 share.
        assert frame.loc[("C1", "002"), "value"] == pytest.approx(0.75 * s3_value)


class TestQualifiedKeys:
    """The shared-name case: level-2 code '001' exists in both countries
    and carries the same display name. Qualified keys keep the two units
    apart; a name join would have merged them."""

    _NAMES = pd.DataFrame(
        {
            "adm0": ["C1", "C1", "C2"],
            "code": ["001", "002", "001"],
            "display_name": ["La Rioja", "Other", "La Rioja"],
        }
    )

    def test_qualified_keys_keep_shared_names_apart(self):
        data = _mc_data().query("banana_dim == 'scn_a' and t == 2050")
        result = apply_weights(
            _level2_artifact(),
            data.drop(columns=["country"]),
            kind="extensive",
            weight="pop",
            data_version=SOURCE_VERSION,
        )
        named = result.frame.merge(self._NAMES, on=["adm0", "code"])
        la_rioja = named.loc[named["display_name"] == "La Rioja"]
        # Two distinct target units survive under the qualified key.
        assert len(la_rioja) == 2
        assert set(la_rioja["adm0"]) == {"C1", "C2"}

        # The name-based pipeline this replaces grouped by display name;
        # doing that here merges two countries' units into one row whose
        # value equals neither, which is the documented silent collision.
        name_joined = named.groupby("display_name")["value"].sum()
        merged_value = name_joined.loc["La Rioja"]
        for correct in la_rioja["value"]:
            assert merged_value != pytest.approx(correct)
        assert merged_value == pytest.approx(la_rioja["value"].sum())

    def test_api_has_no_name_join_parameter(self):
        import inspect

        from cil_regionalization import apply as apply_module

        params = inspect.signature(apply_module.apply_weights).parameters
        assert "name" not in params
        assert "display_name" not in params
        # Join keys come from the artifact schema alone.


class TestKindDirectionGuard:
    def test_extensive_on_per_destination_raises(self):
        frame = _level1_artifact().frame
        artifact = _artifact(frame, id_fields=["adm0"], normalization="per_destination")
        with pytest.raises(ValueError, match="normalization mismatch"):
            apply_weights(
                artifact,
                _mc_data(),
                kind="extensive",
                weight="pop",
                data_version=SOURCE_VERSION,
            )

    def test_ratio_on_per_destination_raises(self):
        frame = _level1_artifact().frame
        artifact = _artifact(frame, id_fields=["adm0"], normalization="per_destination")
        with pytest.raises(ValueError, match="normalization mismatch"):
            apply_weights(
                artifact,
                _mc_data().assign(den=1.0),
                kind="ratio",
                weight="pop",
                denominator_col="den",
                data_version=SOURCE_VERSION,
            )

    def test_intensive_on_per_source_raises(self):
        with pytest.raises(ValueError, match="normalization mismatch"):
            apply_weights(
                _level1_artifact(),
                _mc_data(),
                kind="intensive",
                weight="pop",
                data_version=SOURCE_VERSION,
            )


class TestVersionAgreement:
    def test_version_mismatch_raises(self):
        with pytest.raises(ValueError, match="version mismatch"):
            apply_weights(
                _level1_artifact(),
                _mc_data(),
                kind="extensive",
                weight="pop",
                data_version="units-v2",
            )

    def test_missing_data_version_raises(self):
        with pytest.raises(ValueError, match="no geometry version"):
            apply_weights(
                _level1_artifact(),
                _mc_data(),
                kind="extensive",
                weight="pop",
                data_version=None,
            )

    def test_artifact_without_source_version_raises(self):
        frame = _level1_artifact().frame
        artifact = _artifact(
            frame,
            id_fields=["adm0"],
            normalization="per_source",
            source_version=None,
        )
        with pytest.raises(ValueError, match="records no source geometry version"):
            apply_weights(
                artifact,
                _mc_data(),
                kind="extensive",
                weight="pop",
                data_version=SOURCE_VERSION,
            )


class TestIntensive:
    def test_weighted_mean_differs_from_naive_mean(self):
        frame = pd.DataFrame(
            {
                "adm0": ["T", "T"],
                "unit_id": ["x", "y"],
                "popwt": [0.9, 0.1],
            }
        )
        artifact = _artifact(frame, id_fields=["adm0"], normalization="per_destination")
        data = pd.DataFrame({"unit_id": ["x", "y"], "value": [10.0, 20.0]})
        result = apply_weights(
            artifact,
            data,
            kind="intensive",
            weight="pop",
            data_version=SOURCE_VERSION,
        )
        weighted = float(result.frame["value"].iloc[0])
        naive = data["value"].mean()
        assert weighted == pytest.approx(0.9 * 10.0 + 0.1 * 20.0)  # 11.0
        assert weighted != pytest.approx(naive)  # naive is 15.0
        assert result.mass_balance is None  # not a conserved quantity

    def test_partial_coverage_renormalizes(self):
        frame = pd.DataFrame(
            {
                "adm0": ["T", "T"],
                "unit_id": ["x", "y"],
                "popwt": [0.9, 0.1],
            }
        )
        artifact = _artifact(frame, id_fields=["adm0"], normalization="per_destination")
        data = pd.DataFrame({"unit_id": ["x", "y"], "value": [10.0, float("nan")]})
        result = apply_weights(
            artifact,
            data,
            kind="intensive",
            weight="pop",
            data_version=SOURCE_VERSION,
        )
        # y has no value: the mean is over x alone, not deflated by 0.9.
        assert float(result.frame["value"].iloc[0]) == pytest.approx(10.0)


class TestRatio:
    def test_aggregate_then_divide_not_average_of_ratios(self):
        frame = pd.DataFrame(
            {
                "adm0": ["T", "T"],
                "unit_id": ["r1", "r2"],
                "popwt": [1.0, 1.0],
            }
        )
        artifact = _artifact(frame, id_fields=["adm0"], normalization="per_source")
        data = pd.DataFrame(
            {
                "unit_id": ["r1", "r2"],
                "damages": [10.0, 30.0],
                "gdp": [100.0, 50.0],
            }
        )
        result = apply_weights(
            artifact,
            data,
            kind="ratio",
            weight="pop",
            value_col="damages",
            denominator_col="gdp",
            data_version=SOURCE_VERSION,
        )
        share = float(result.frame["damages"].iloc[0])
        # Correct: (10 + 30) / (100 + 50) = 0.2667.
        assert share == pytest.approx(40.0 / 150.0)
        # Wrong number the per-unit average would give: (0.1 + 0.6) / 2.
        assert share != pytest.approx((10.0 / 100.0 + 30.0 / 50.0) / 2.0)
        # Conservation was checked on numerator and denominator.
        assert result.mass_balance is not None and result.mass_balance.ok
        assert (
            result.mass_balance_denominator is not None
            and result.mass_balance_denominator.ok
        )
        # The denominator column does not leak into the output.
        assert "gdp" not in result.frame.columns


class TestCoveragePolicies:
    def test_unmatched_unit_raises_by_default(self):
        data = pd.concat(
            [
                _mc_data(),
                pd.DataFrame(
                    [
                        {
                            "unit_id": "s_ghost",
                            "banana_dim": "scn_a",
                            "t": 2050,
                            "country": "C1",
                            "value": 999.0,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
        with pytest.raises(ValueError, match="unmatched"):
            apply_weights(
                _level1_artifact(),
                data,
                kind="extensive",
                weight="pop",
                data_version=SOURCE_VERSION,
            )

    def test_skip_policy_reports_and_conserves_applied_mass(self):
        ghost = {
            "unit_id": "s_ghost",
            "banana_dim": "scn_a",
            "t": 2050,
            "country": "C1",
            "value": 999.0,
        }
        data = pd.concat([_mc_data(), pd.DataFrame([ghost])], ignore_index=True)
        result = apply_weights(
            _level1_artifact(),
            data,
            kind="extensive",
            weight="pop",
            data_version=SOURCE_VERSION,
            policies=SourceUnitPolicies(on_unmatched="skip"),
            group_col="country",
        )
        assert result.coverage.unmatched == (("s_ghost",),)
        # Mass balance holds over the applied data; the excluded unit is
        # accounted for in the coverage report, not silently vanished.
        assert result.mass_balance is not None and result.mass_balance.ok

    def test_subset_run_uses_restriction_not_relaxed_policies(self):
        # Data for country C1's units only; the weight file is global.
        data = _mc_data().query("country == 'C1'")
        c1_units = [("s1",), ("s2",), ("s3",)]
        # Without restriction, the C2 units are absent_from_data: error.
        with pytest.raises(ValueError, match="absent_from_data"):
            apply_weights(
                _level1_artifact(),
                data,
                kind="extensive",
                weight="pop",
                data_version=SOURCE_VERSION,
            )
        # The subset mechanism is an explicit universe, not a relaxation.
        result = apply_weights(
            _level1_artifact(),
            data,
            kind="extensive",
            weight="pop",
            data_version=SOURCE_VERSION,
            restrict_to_sources=c1_units,
        )
        assert result.coverage.clean
        assert set(result.frame["adm0"]) == {"C1"}

    def test_duplicated_data_rows_raise(self):
        data = _mc_data()
        data = pd.concat([data, data.iloc[[0]]], ignore_index=True)
        with pytest.raises(ValueError, match="double count"):
            apply_weights(
                _level1_artifact(),
                data,
                kind="extensive",
                weight="pop",
                data_version=SOURCE_VERSION,
            )


def _old_rows_in(frame: pd.DataFrame, keys: list[str], ids: set) -> np.ndarray:
    """The row-wise expression `_rows_in` replaced, kept as the oracle."""
    return np.asarray(frame[keys].apply(tuple, axis=1).isin(ids), dtype=bool)


class TestRowsInMatchesRowWiseTuples:
    """`_rows_in` must give exactly the mask the row-wise tuple isin gave."""

    def _check(self, frame, keys, ids):
        new = _rows_in(frame, keys, ids)
        old = _old_rows_in(frame, keys, ids)
        assert new.dtype == bool
        np.testing.assert_array_equal(new, old)
        return new

    def test_duplicate_keys(self):
        # Keys repeat across a dimension, and one row is duplicated outright.
        frame = pd.DataFrame(
            {
                "cell_ix": [1, 1, 2, 3, 1, 1],
                "cell_iy": [5, 5, 6, 7, 9, 5],
                "t": [0, 1, 0, 0, 0, 0],
            }
        )
        mask = self._check(frame, ["cell_ix", "cell_iy"], {(1, 5), (3, 7)})
        assert mask.tolist() == [True, True, False, True, False, True]

    def test_keys_missing_from_data_and_from_ids(self):
        frame = pd.DataFrame({"unit_id": ["s1", "s2", "s3", "s9"], "t": [0] * 4})
        mask = self._check(frame, ["unit_id"], {("s1",), ("s3",), ("s7",)})
        assert mask.tolist() == [True, False, True, False]

    def test_empty_applied_set(self):
        frame = pd.DataFrame({"cell_ix": [1, 2], "cell_iy": [3, 4]})
        mask = self._check(frame, ["cell_ix", "cell_iy"], set())
        assert not mask.any()
        mask = self._check(frame[["cell_ix"]], ["cell_ix"], set())
        assert not mask.any()

    def test_nan_key_from_itertuples(self):
        # The applied ids are built from itertuples, so a NaN key arrives
        # as a different float object than the one in the frame.
        frame = pd.DataFrame({"x": [1.0, np.nan, 2.0], "y": [1, 1, 1]})
        ids = {tuple(r) for r in frame.iloc[1:].itertuples(index=False, name=None)}
        self._check(frame, ["x", "y"], ids)

    def test_empty_frame(self):
        frame = pd.DataFrame({"unit_id": pd.Series([], dtype=object)})
        assert len(self._check(frame, ["unit_id"], set())) == 0

    def test_skip_policy_mass_balance_unchanged(self):
        # End to end: unmatched rows must stay out of the conserved total.
        data = _mc_data()
        extra = data.iloc[:4].assign(unit_id="s_unknown", value=1e6)
        result = apply_weights(
            _level1_artifact(),
            pd.concat([data, extra], ignore_index=True),
            kind="extensive",
            weight="pop",
            data_version=SOURCE_VERSION,
            policies=SourceUnitPolicies(on_unmatched="skip"),
        )
        assert result.mass_balance.source_total == float(data["value"].sum())


def _mixed_frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Repeating int, string and float keys with NaN and None among them."""
    rng = np.random.default_rng(seed)
    s = pd.Series(rng.choice(["a", "b", "c", None], n), dtype=object)
    s[rng.random(n) < 0.05] = np.nan
    f = rng.choice([0.5, 1.5, np.nan], n)
    return pd.DataFrame(
        {"i": rng.integers(0, 4, n), "s": s, "f": f, "t": rng.integers(0, 3, n)}
    )


class TestGroupCodesMatchPandas:
    """The factorized keys must reproduce `duplicated` and `drop_duplicates`."""

    @pytest.mark.parametrize(
        "keys, dims",
        [
            (["i"], ["t"]),
            (["i", "s"], ["t"]),
            (["s", "f"], ["i", "t"]),
            (["i", "s"], []),
        ],
    )
    def test_duplicate_check_and_first_rows(self, keys, dims):
        frame = _mixed_frame()
        src, src_card = _group_codes(frame, keys)
        rows, rows_card = _group_codes(frame, dims, src, src_card)
        expect_distinct = int((~frame.duplicated(subset=keys + dims)).sum())
        assert _distinct_count(rows, rows_card) == expect_distinct
        expect_first = frame[keys].drop_duplicates().index.to_numpy()
        np.testing.assert_array_equal(_first_rows(src, src_card), expect_first)

    def test_compression_path(self):
        # Three nearly unique columns: the combined range passes the dense
        # limit, so the codes are compressed between columns.
        rng = np.random.default_rng(1)
        n = 500
        frame = pd.DataFrame({c: rng.integers(0, n, n) for c in ("a", "b", "c")})
        frame = pd.concat([frame, frame.iloc[:7]], ignore_index=True)
        codes, card = _group_codes(frame, ["a", "b", "c"])
        assert card <= 8 * (len(frame) + 1) * (len(frame) + 1)
        expect = int((~frame.duplicated()).sum())
        assert _distinct_count(codes, card) == expect
        np.testing.assert_array_equal(
            _first_rows(codes, card), frame.drop_duplicates().index.to_numpy()
        )

    def test_hashed_count_branch(self):
        codes = np.array([5, 10**12, 5, 7], dtype=np.int64)
        assert _distinct_count(codes, 10**12 + 1) == 3
        np.testing.assert_array_equal(_first_rows(codes, 10**12 + 1), [0, 1, 3])

    def test_empty_frame(self):
        frame = _mixed_frame().iloc[:0]
        codes, card = _group_codes(frame, ["i", "s"])
        assert _distinct_count(codes, card) == 0
        assert len(_first_rows(codes, card)) == 0

    def test_duplicate_error_reports_the_same_count(self):
        data = _mc_data()
        data = pd.concat([data, data.iloc[[0, 3, 3]]], ignore_index=True)
        with pytest.raises(ValueError, match="data has 3 rows duplicated"):
            apply_weights(
                _level1_artifact(),
                data,
                kind="extensive",
                weight="pop",
                data_version=SOURCE_VERSION,
            )


class TestArtifactRoundTrip:
    """Polygon backend to disk to load to apply: the manifest carries the
    column roles, direction, and versions the application needs."""

    def test_written_artifact_applies(self, tmp_path):
        import geopandas as gpd
        from shapely.geometry import box

        from cil_regionalization.backends.local import LocalBackend
        from cil_regionalization.config import Config
        from cil_regionalization.io import write_result
        from cil_regionalization.regions import RegionSet
        from cil_regionalization.weights import from_config_list

        targets = gpd.GeoDataFrame(
            {
                "target_id": ["T1", "T2"],
                "geometry": [box(0, 0, 4, 4), box(4, 0, 8, 4)],
            },
            crs="EPSG:4326",
        )
        units = gpd.GeoDataFrame(
            {
                "unit_id": ["u1", "u2"],
                # u1 nests in T1; u2 straddles T1/T2 half and half.
                "geometry": [box(1, 1, 2, 2), box(3.5, 2.5, 4.5, 3.5)],
            },
            crs="EPSG:4326",
        )
        tp, sp = tmp_path / "targets.parquet", tmp_path / "units.parquet"
        targets.to_parquet(tp)
        units.to_parquet(sp)

        cfg = Config.model_validate(
            {
                "project": {"name": "roundtrip"},
                "regions": {
                    "path": str(tp),
                    "id_fields": ["target_id"],
                    "version": "targets-v1",
                    "on_invalid_geometry": "repair",
                },
                "source": {
                    "path": str(sp),
                    "id_fields": ["unit_id"],
                    "version": SOURCE_VERSION,
                    "on_invalid_geometry": "repair",
                },
                "weights": [{"name": "area"}],
                "backend": {"kind": "local", "coverage": "exact_fraction"},
                "output": {"dir": str(tmp_path / "out")},
                "normalization": "per_source",
            }
        )
        result = LocalBackend().compute(
            RegionSet.from_config(cfg.regions),
            None,
            from_config_list(cfg.weights),
            cfg,
        )
        write_result(result, cfg.output.dir, "parquet")

        artifact = WeightsArtifact.load(cfg.output.dir)
        assert artifact.normalization == "per_source"
        assert artifact.source_version == SOURCE_VERSION

        data = pd.DataFrame({"unit_id": ["u1", "u2"], "value": [100.0, 40.0]})
        applied = apply_weights(
            artifact,
            data,
            kind="extensive",
            weight="area",
            data_version=SOURCE_VERSION,
        )
        assert applied.mass_balance is not None and applied.mass_balance.ok
        by_target = applied.frame.set_index("target_id")["value"]
        # u2 splits half and half at lon 4; u1's 100 lands wholly in T1.
        assert by_target.loc["T1"] == pytest.approx(100.0 + 20.0, rel=1e-6)
        assert by_target.loc["T2"] == pytest.approx(20.0, rel=1e-6)


class TestPartialCoverageGuard:
    """An artifact recording partially covered source units cannot be
    applied as if coverage were complete; the acknowledgment is explicit."""

    def _partial_artifact(self) -> WeightsArtifact:
        artifact = _level1_artifact()
        return WeightsArtifact(
            frame=artifact.frame,
            schema=artifact.schema,
            regions_version=artifact.regions_version,
            source_version=artifact.source_version,
            partial_coverage={
                "threshold": 0.999,
                "count": 1,
                "target_subset": True,
                "units": [{"unit_id": "s1", "coverage_ratio": 0.02}],
                "units_truncated": False,
            },
        )

    def test_partial_artifact_refused_by_default(self):
        with pytest.raises(ValueError, match="partially covered"):
            apply_weights(
                self._partial_artifact(),
                _mc_data(),
                kind="extensive",
                weight="pop",
                data_version=SOURCE_VERSION,
            )

    def test_explicit_acknowledgment_allows(self):
        result = apply_weights(
            self._partial_artifact(),
            _mc_data(),
            kind="extensive",
            weight="pop",
            data_version=SOURCE_VERSION,
            allow_partial_coverage=True,
        )
        assert result.mass_balance is not None and result.mass_balance.ok

    def test_zero_count_accounting_passes(self):
        artifact = _level1_artifact()
        clean = WeightsArtifact(
            frame=artifact.frame,
            schema=artifact.schema,
            regions_version=artifact.regions_version,
            source_version=artifact.source_version,
            partial_coverage={
                "threshold": 0.999,
                "count": 0,
                "target_subset": False,
                "units": [],
                "units_truncated": False,
            },
        )
        result = apply_weights(
            clean,
            _mc_data(),
            kind="extensive",
            weight="pop",
            data_version=SOURCE_VERSION,
        )
        assert result.coverage.clean


class TestTargetsAccounted:
    """Every target the weights know is either in the output with the
    share of its weight basis behind its value, or listed with the
    reason it is not."""

    @staticmethod
    def _crop() -> WeightsArtifact:
        """Per destination, as crop area weights are. T1 has two units
        with crop area, T2 one with and one without, T3 none."""
        frame = pd.DataFrame(
            {
                "adm": ["T1", "T1", "T2", "T2", "T3"],
                "unit_id": ["s1", "s2", "s3", "s4", "s5"],
                "cropwt": [0.25, 0.75, 1.0, np.nan, np.nan],
                "crop_raw": [10.0, 30.0, 5.0, np.nan, np.nan],
            }
        )
        return _artifact(
            frame,
            id_fields=["adm"],
            normalization="per_destination",
            weight_names=["crop"],
        )

    @staticmethod
    def _data(units, value=1.0):
        return pd.DataFrame({"unit_id": list(units), "value": value})

    def _apply(self, artifact, data, **kwargs):
        return apply_weights(
            artifact,
            data,
            kind="intensive",
            weight="crop",
            data_version=SOURCE_VERSION,
            policies=SourceUnitPolicies(
                on_zero_weight="skip", on_absent_from_data="skip"
            ),
            **kwargs,
        )

    def test_a_target_with_no_weight_is_left_out_by_name(self):
        """Failed with T3 absent from the output and nothing saying so."""
        result = self._apply(self._crop(), self._data(["s1", "s2", "s3", "s4", "s5"]))
        assert list(result.frame["adm"]) == ["T1", "T2"]
        assert result.targets.left_out == {"no weight": (("T3",),), "no data": ()}

    def test_a_target_whose_units_are_not_in_the_data_is_left_out_by_name(self):
        result = self._apply(self._crop(), self._data(["s1", "s2"]))
        assert list(result.frame["adm"]) == ["T1"]
        assert result.targets.left_out == {
            "no weight": (("T3",),),
            "no data": (("T2",),),
        }

    def test_every_row_carries_the_share_of_its_basis_behind_it(self):
        """T1 lacks s2, three quarters of its crop area. T2's unit
        without crop area carries no basis, so T2 is whole."""
        result = self._apply(self._crop(), self._data(["s1", "s3", "s4"]))
        shares = dict(zip(result.frame["adm"], result.frame["weight_share"]))
        assert shares == {"T1": 0.25, "T2": 1.0}
        assert result.targets.partial == ((("T1",), 0.25),)
        assert result.targets.basis == "crop_raw"

    @staticmethod
    def _by_weight() -> WeightsArtifact:
        """T1 has crop area. T2's units have weights and no crop area, as
        a target fed by the area fallback alone has none."""
        frame = pd.DataFrame(
            {
                "adm": ["T1", "T1", "T2", "T2"],
                "unit_id": ["s1", "s2", "s3", "s4"],
                "cropwt": [0.25, 0.75, 0.5, 0.5],
                "crop_raw": [10.0, 30.0, np.nan, 0.0],
            }
        )
        return _artifact(
            frame,
            id_fields=["adm"],
            normalization="per_destination",
            weight_names=["crop"],
        )

    def test_a_target_measured_by_its_weights_is_named(self):
        """Its share is taken over its weights, and reads as whole. It
        went red with no such list."""
        result = self._apply(self._by_weight(), self._data(["s1", "s2", "s3"]))
        shares = dict(zip(result.frame["adm"], result.frame["weight_share"]))
        assert shares == {"T1": 1.0, "T2": 0.5}
        assert result.targets.by_weight == (("T2",),)

    def test_a_target_measured_by_its_weights_and_left_out_is_not_named(self):
        """The list holds the targets of the output."""
        result = self._apply(self._by_weight(), self._data(["s1", "s2"]))
        assert result.targets.left_out["no data"] == (("T2",),)
        assert result.targets.by_weight == ()

    def test_with_a_basis_behind_every_target_none_is_named(self):
        result = self._apply(self._crop(), self._data(["s1", "s2", "s3", "s4"]))
        assert result.targets.by_weight == ()

    def test_a_whole_target_has_a_share_of_exactly_one(self):
        """Not a sum of shares that rounds to a bit below one."""
        frame = pd.DataFrame(
            {
                "adm": ["T1"] * 10,
                "unit_id": [f"s{i}" for i in range(10)],
                "cropwt": [0.1] * 10,
                "crop_raw": [0.1] * 10,
            }
        )
        artifact = _artifact(
            frame,
            id_fields=["adm"],
            normalization="per_destination",
            weight_names=["crop"],
        )
        result = self._apply(artifact, self._data([f"s{i}" for i in range(10)]))
        assert result.frame["weight_share"].tolist() == [1.0]
        assert result.targets.partial == ()

    def test_a_row_with_no_value_behind_it_has_no_value_and_a_share_of_zero(self):
        """Extensive. Failed with 0.0 for a sum over no value."""
        frame = pd.DataFrame(
            {
                "adm": ["T1", "T1"],
                "unit_id": ["s1", "s2"],
                "popwt": [1.0, 1.0],
                "pop_raw": [3.0, 1.0],
            }
        )
        artifact = _artifact(frame, id_fields=["adm"], normalization="per_source")
        data = pd.DataFrame(
            {
                "unit_id": ["s1", "s2", "s1", "s2"],
                "year": [2050, 2050, 2051, 2051],
                "value": [1.0, 2.0, np.nan, np.nan],
            }
        )
        out = apply_weights(
            artifact, data, kind="extensive", weight="pop", data_version=SOURCE_VERSION
        ).frame.set_index("year")
        assert out.loc[2050, "value"] == 3.0 and out.loc[2050, "weight_share"] == 1.0
        assert np.isnan(out.loc[2051, "value"]) and out.loc[2051, "weight_share"] == 0.0

    def test_a_target_measured_by_its_weights_when_it_has_no_basis(self):
        """Its rows took the area fallback, which carries none of the
        raster's basis."""
        frame = pd.DataFrame(
            {
                "adm": ["T1", "T1"],
                "unit_id": ["s1", "s2"],
                "popwt": [1.0, 1.0],
                "pop_raw": [0.0, 0.0],
            }
        )
        artifact = _artifact(frame, id_fields=["adm"], normalization="per_source")
        result = apply_weights(
            artifact,
            self._data(["s1"]),
            kind="extensive",
            weight="pop",
            data_version=SOURCE_VERSION,
            policies=SourceUnitPolicies(on_absent_from_data="skip"),
        )
        assert result.frame["weight_share"].tolist() == [0.5]

    def test_a_skipped_unit_is_said_to_be_in_the_result_not_in_a_manifest(self, caplog):
        """apply_weights is given no manifest. Failed with "recorded in
        the manifest"."""
        with caplog.at_level("WARNING"):
            self._apply(self._crop(), self._data(["s1", "s2", "s3", "s4", "s5"]))
        said = " ".join(record.getMessage() for record in caplog.records)
        assert "manifest" not in said
        assert "listed in the coverage of the result" in said
        assert "1 of 3 targets are left out (no weight: 1)" in said

    def test_data_with_a_column_of_the_share_is_refused(self):
        data = self._data(["s1"]).assign(weight_share=1.0)
        with pytest.raises(ValueError, match="column named 'weight_share'"):
            self._apply(self._crop(), data)
