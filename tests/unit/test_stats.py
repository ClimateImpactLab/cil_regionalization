"""Sample statistics: ordering, pooling, and the closed wrong paths.

Dimension names are deliberately unrealistic (kumquat, zeppelin, epoch)
so nothing can depend on batch, gcm, or year.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from cil_regionalization.stats import (
    mixture_quantile,
    pooled_statistics,
    summarize_samples,
)


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


class TestOrderingMatters:
    def test_window_mean_first_differs_from_quantile_first(self):
        """Two anti-phased samples: each has window mean 5, so the pooled
        q95 of window means is 5. Computing the q95 across samples per
        year first and then averaging the window would give about 9.5.
        The function must produce the former."""
        rows = [
            {"kumquat": "a", "epoch": 2050, "value": 0.0},
            {"kumquat": "a", "epoch": 2051, "value": 10.0},
            {"kumquat": "b", "epoch": 2050, "value": 10.0},
            {"kumquat": "b", "epoch": 2051, "value": 0.0},
        ]
        out = summarize_samples(
            _frame(rows),
            sample_dims=["kumquat"],
            time_col="epoch",
            window=(2050, 2051),
            quantiles=[0.95],
            include_mean=False,
            quantile_method="linear",
            summation="fast",
        )
        q95 = float(out.loc[out["statistic"] == "q95", "value"].iloc[0])
        assert q95 == pytest.approx(5.0)

        # The reversed order, computed by hand, is a different number.
        df = _frame(rows)
        per_year_q95 = df.groupby("epoch")["value"].quantile(0.95)
        reversed_order = per_year_q95.mean()
        assert reversed_order == pytest.approx(9.5)
        assert q95 != pytest.approx(reversed_order)

    def test_mean_is_order_invariant_control(self):
        # The mean commutes with the window mean; only quantiles do not.
        rows = [
            {"kumquat": "a", "epoch": 2050, "value": 0.0},
            {"kumquat": "a", "epoch": 2051, "value": 10.0},
            {"kumquat": "b", "epoch": 2050, "value": 10.0},
            {"kumquat": "b", "epoch": 2051, "value": 0.0},
        ]
        out = summarize_samples(
            _frame(rows),
            sample_dims=["kumquat"],
            time_col="epoch",
            window=(2050, 2051),
            quantile_method="linear",
            summation="fast",
        )
        mean = float(out.loc[out["statistic"] == "mean", "value"].iloc[0])
        assert mean == pytest.approx(5.0)


class TestQuantileOfSumVsSumOfQuantiles:
    def test_aggregate_first_avoids_comonotone_inflation(self):
        """Two anti-correlated units: unit1 draws (0, 10), unit2 draws
        (10, 0). Their sum is 10 in every draw, so the q95 of the
        aggregate is exactly 10. Summing the per-unit q95 values instead
        gives about 19, the comonotone upper bound: that construction
        assumes both units hit their tails together, which these units
        never do. The legacy pipeline summed per-unit quantiles across
        regions and carried exactly this inflation into its tails."""
        aggregated = _frame(
            [
                {"zeppelin": "d1", "epoch": 2050, "value": 10.0},
                {"zeppelin": "d2", "epoch": 2050, "value": 10.0},
            ]
        )
        out = summarize_samples(
            aggregated,
            sample_dims=["zeppelin"],
            time_col="epoch",
            window=(2050, 2050),
            quantiles=[0.95],
            include_mean=False,
            quantile_method="linear",
            summation="fast",
        )
        q95_of_sum = float(out["value"].iloc[0])
        assert q95_of_sum == pytest.approx(10.0)

        unit1 = pd.Series([0.0, 10.0])
        unit2 = pd.Series([10.0, 0.0])
        sum_of_q95 = unit1.quantile(0.95) + unit2.quantile(0.95)
        assert sum_of_q95 == pytest.approx(19.0)
        assert q95_of_sum < sum_of_q95


class TestPresummarizedInputRejected:
    def test_statistic_column_raises(self):
        df = _frame(
            [{"statistic": "q50", "zeppelin": "d1", "epoch": 2050, "value": 1.0}]
        )
        with pytest.raises(ValueError, match="The data holds statistics"):
            summarize_samples(
                df,
                sample_dims=["zeppelin"],
                time_col="epoch",
                window=(2050, 2050),
                quantile_method="linear",
                summation="fast",
            )

    def test_quantile_named_value_column_raises(self):
        df = _frame([{"zeppelin": "d1", "epoch": 2050, "damages_q50": 1.0}])
        with pytest.raises(ValueError, match="columns named like quantiles or means"):
            summarize_samples(
                df,
                sample_dims=["zeppelin"],
                time_col="epoch",
                window=(2050, 2050),
                value_col="damages_q50",
                quantile_method="linear",
                summation="fast",
            )

    def test_legacy_long_quantile_column_raises(self):
        df = _frame(
            [
                {
                    "zeppelin": "d1",
                    "epoch": 2050,
                    "value": 1.0,
                    "monetized_deaths_vsl_epa_scaled_q05": 2.0,
                }
            ]
        )
        with pytest.raises(ValueError, match="The data holds statistics"):
            summarize_samples(
                df,
                sample_dims=["zeppelin"],
                time_col="epoch",
                window=(2050, 2050),
                quantile_method="linear",
                summation="fast",
            )


class TestShapeAndPooling:
    def _mc_like(self) -> pd.DataFrame:
        rows = []
        rng = np.random.default_rng(7)
        for tgt, flavor, kum, zep, epoch in itertools.product(
            ["T1", "T2"],
            ["f1", "f2"],
            ["k1", "k2", "k3"],
            ["z1", "z2"],
            [2050, 2051, 2052, 2080],
        ):
            rows.append(
                {
                    "target": tgt,
                    "flavor": flavor,
                    "kumquat": kum,
                    "zeppelin": zep,
                    "epoch": epoch,
                    "value": float(rng.normal()),
                }
            )
        return _frame(rows)

    def test_identity_dims_pass_through(self):
        out = summarize_samples(
            self._mc_like(),
            sample_dims=["kumquat", "zeppelin"],
            time_col="epoch",
            window=(2050, 2052),
            quantiles=[0.05, 0.95],
            quantile_method="linear",
            summation="fast",
        )
        assert set(out.columns) == {
            "target",
            "flavor",
            "statistic",
            "value",
            "plain_median",
        }
        assert set(out["statistic"]) == {"mean", "q05", "q95"}
        # 2 targets x 2 flavors x 3 statistics
        assert len(out) == 12

    def test_pooling_is_flat_over_sample_dims(self):
        # The pooled sample per (target, flavor) is 3 kumquats x 2
        # zeppelins = 6 window means; the function's mean must equal a
        # hand-pooled flat mean, every member weighted equally.
        df = self._mc_like()
        out = summarize_samples(
            df,
            sample_dims=["kumquat", "zeppelin"],
            time_col="epoch",
            window=(2050, 2052),
            quantile_method="linear",
            summation="fast",
        )
        hand = (
            df.loc[df["epoch"].between(2050, 2052)]
            .groupby(["target", "flavor", "kumquat", "zeppelin"])["value"]
            .mean()
            .groupby(["target", "flavor"])
            .mean()
        )
        got = out.set_index(["target", "flavor"])["value"]
        for key, expected in hand.items():
            assert got.loc[key] == pytest.approx(expected)

    def test_window_bounds_are_arguments(self):
        df = self._mc_like()
        near = summarize_samples(
            df,
            sample_dims=["kumquat", "zeppelin"],
            time_col="epoch",
            window=(2050, 2052),
            quantile_method="linear",
            summation="fast",
        )
        far = summarize_samples(
            df,
            sample_dims=["kumquat", "zeppelin"],
            time_col="epoch",
            window=(2080, 2080),
            quantile_method="linear",
            summation="fast",
        )
        merged = near.merge(
            far, on=["target", "flavor", "statistic"], suffixes=("_near", "_far")
        )
        assert not np.allclose(merged["value_near"], merged["value_far"])

    def test_no_identity_dims_yields_single_group(self):
        df = _frame(
            [
                {"zeppelin": "d1", "epoch": 2050, "value": 1.0},
                {"zeppelin": "d2", "epoch": 2050, "value": 3.0},
            ]
        )
        out = summarize_samples(
            df,
            sample_dims=["zeppelin"],
            time_col="epoch",
            window=(2050, 2050),
            quantile_method="linear",
            summation="fast",
        )
        assert list(out.columns) == ["statistic", "value", "plain_median"]
        assert float(out["value"].iloc[0]) == pytest.approx(2.0)

    def test_nan_sample_member_excluded(self):
        df = _frame(
            [
                {"zeppelin": "d1", "epoch": 2050, "value": 4.0},
                {"zeppelin": "d2", "epoch": 2050, "value": float("nan")},
            ]
        )
        out = summarize_samples(
            df,
            sample_dims=["zeppelin"],
            time_col="epoch",
            window=(2050, 2050),
            quantile_method="linear",
            summation="fast",
        )
        assert float(out["value"].iloc[0]) == pytest.approx(4.0)


class TestGuards:
    def _tiny(self) -> pd.DataFrame:
        return _frame([{"zeppelin": "d1", "epoch": 2050, "value": 1.0}])

    def test_empty_window_raises(self):
        with pytest.raises(ValueError, match="selects no rows"):
            summarize_samples(
                self._tiny(),
                sample_dims=["zeppelin"],
                time_col="epoch",
                window=(1900, 1901),
                quantile_method="linear",
                summation="fast",
            )

    def test_inverted_window_raises(self):
        with pytest.raises(ValueError, match="after window end"):
            summarize_samples(
                self._tiny(),
                sample_dims=["zeppelin"],
                time_col="epoch",
                window=(2051, 2050),
                quantile_method="linear",
                summation="fast",
            )

    def test_duplicate_rows_raise(self):
        df = pd.concat([self._tiny()] * 2, ignore_index=True)
        with pytest.raises(ValueError, match="duplicated"):
            summarize_samples(
                df,
                sample_dims=["zeppelin"],
                time_col="epoch",
                window=(2050, 2050),
                quantile_method="linear",
                summation="fast",
            )

    def test_no_statistics_requested_raises(self):
        with pytest.raises(ValueError, match="no statistics requested"):
            summarize_samples(
                self._tiny(),
                sample_dims=["zeppelin"],
                time_col="epoch",
                window=(2050, 2050),
                include_mean=False,
                quantile_method="linear",
                summation="fast",
            )

    def test_quantile_out_of_range_raises(self):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            summarize_samples(
                self._tiny(),
                sample_dims=["zeppelin"],
                time_col="epoch",
                window=(2050, 2050),
                quantiles=[1.5],
                quantile_method="linear",
                summation="fast",
            )

    def test_quantile_labels(self):
        df = _frame(
            [
                {"zeppelin": "d1", "epoch": 2050, "value": 1.0},
                {"zeppelin": "d2", "epoch": 2050, "value": 2.0},
            ]
        )
        out = summarize_samples(
            df,
            sample_dims=["zeppelin"],
            time_col="epoch",
            window=(2050, 2050),
            quantiles=[0.05, 0.5, 0.95, 0.025],
            include_mean=False,
            quantile_method="linear",
            summation="fast",
        )
        assert set(out["statistic"]) == {"q05", "q50", "q95", "q2.5"}


class TestStagedEquivalence:
    """Window mean per leaf then pooled statistics must equal
    concatenate then window mean then statistics. This is the identity
    the pipeline's memory fix rests on; if the two paths ever diverge,
    the staging is no longer a pure re-ordering and must not ship."""

    def _draws(self) -> pd.DataFrame:
        rng = np.random.default_rng(11)
        rows = []
        for tgt, flavor, kum, zep, epoch in itertools.product(
            ["T1", "T2"],
            ["f1", "f2"],
            ["k1", "k2", "k3"],
            ["z1", "z2"],
            [2050, 2051, 2052, 2080, 2081],
        ):
            rows.append(
                {
                    "target": tgt,
                    "flavor": flavor,
                    "kumquat": kum,
                    "zeppelin": zep,
                    "epoch": epoch,
                    "value": float(rng.normal()),
                }
            )
        return _frame(rows)

    def test_reduce_then_pool_equals_pool_then_reduce(self):
        from cil_regionalization.stats import pooled_statistics, window_means

        df = self._draws()
        windows = [(2050, 2052), (2080, 2081)]
        quantiles = [0.05, 0.5, 0.95]

        # Path A: the pipeline's staging. "Leaves" are the kumquat
        # members: reduce each independently, concatenate, pool once.
        leaves = [
            window_means(
                part,
                time_col="epoch",
                windows=windows,
                value_col="value",
                summation="fast",
            )
            for _, part in df.groupby("kumquat", sort=False)
        ]
        staged = pooled_statistics(
            pd.concat(leaves, ignore_index=True),
            sample_dims=["kumquat", "zeppelin"],
            value_col="value",
            quantiles=quantiles,
            quantile_method="linear",
            summation="fast",
        )

        # Path B: the original single-shot ordering.
        pieces = []
        for lo, hi in windows:
            piece = summarize_samples(
                df,
                sample_dims=["kumquat", "zeppelin"],
                time_col="epoch",
                window=(lo, hi),
                quantiles=quantiles,
                quantile_method="linear",
                summation="fast",
            )
            piece["window"] = f"{lo}-{hi}"
            pieces.append(piece)
        single = pd.concat(pieces, ignore_index=True)

        key = ["target", "flavor", "window", "statistic"]
        pd.testing.assert_frame_equal(
            staged.sort_values(key).reset_index(drop=True)[key + ["value"]],
            single.sort_values(key).reset_index(drop=True)[key + ["value"]],
            check_exact=False,
            rtol=1e-12,
        )


class TestWindowMeansGuards:
    def _tiny(self) -> pd.DataFrame:
        return _frame(
            [
                {"zeppelin": "d1", "epoch": 2050, "value": 1.0},
                {"zeppelin": "d1", "epoch": 2051, "value": 3.0},
            ]
        )

    def test_already_reduced_input_refused(self):
        from cil_regionalization.stats import window_means

        reduced = window_means(
            self._tiny(), time_col="epoch", windows=[(2050, 2051)], summation="fast"
        )
        assert list(reduced.columns) == ["zeppelin", "window", "value"]
        # A changed window cannot be applied to reduced data: the time
        # dimension is gone, and relabeling would silently misdescribe
        # the contents.
        with pytest.raises(ValueError, match="Windows are final"):
            window_means(
                reduced,
                time_col="window",
                windows=[(2050, 2050)],
                summation="fast",
            )

    def test_presummarized_input_refused(self):
        from cil_regionalization.stats import window_means

        df = self._tiny().assign(statistic="q50")
        with pytest.raises(ValueError, match="The data holds statistics"):
            window_means(df, time_col="epoch", windows=[(2050, 2051)], summation="fast")

    def test_duplicate_window_labels_refused(self):
        from cil_regionalization.stats import window_means

        with pytest.raises(ValueError, match="duplicate window labels"):
            window_means(
                self._tiny(),
                time_col="epoch",
                windows=[(2050, 2051), (2050, 2051)],
                summation="fast",
            )

    def test_empty_window_raises_per_window(self):
        from cil_regionalization.stats import window_means

        with pytest.raises(ValueError, match="selects no rows"):
            window_means(
                self._tiny(),
                time_col="epoch",
                windows=[(2050, 2051), (1900, 1901)],
                summation="fast",
            )


class TestWindowMeansCodes:
    """window_means groups each window by one id from codes worked out
    once, instead of a groupby over the columns per window; it must
    return what that groupby returns, row order and key dtypes included."""

    WINDOWS = [(2020, 2029), (2030, 2039), (2039, 2039)]

    @staticmethod
    def _yearly(seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        keys = pd.DataFrame(
            {
                "kumquat": rng.choice(
                    ["a", "b", "c", None], 80, p=[0.4, 0.3, 0.28, 0.02]
                ),
                "quince": rng.integers(0, 7, 80).astype("float64"),
                "fig": pd.Categorical(
                    rng.choice(["x", "y", "z"], 80),
                    categories=["z", "y", "x", "unused"],
                ),
            }
        )
        keys.loc[rng.random(80) < 0.03, "quince"] = np.nan
        keys.loc[rng.random(80) < 0.03, "fig"] = np.nan
        df = keys.merge(pd.DataFrame({"epoch": range(2015, 2045)}), how="cross")
        df["value"] = rng.normal(size=len(df))
        df.loc[rng.random(len(df)) < 0.05, "value"] = np.nan
        df = df.sample(
            frac=1.0, random_state=seed
        )  # first appearance differs per window
        return df.drop_duplicates(subset=["kumquat", "quince", "fig", "epoch"])

    @staticmethod
    def _by_columns(df: pd.DataFrame, windows) -> pd.DataFrame:
        from cil_regionalization.stats import _window_label

        group = [c for c in df.columns if c not in ("epoch", "value")]
        pieces = []
        for lo, hi in windows:
            piece = (
                df.loc[df["epoch"].between(lo, hi)]
                .groupby(group, sort=False, observed=True)["value"]
                .mean()
                .reset_index()
            )
            piece["window"] = _window_label(lo, hi)
            pieces.append(piece)
        return pd.concat(pieces, ignore_index=True)[group + ["window", "value"]]

    @pytest.mark.parametrize("seed", range(5))
    def test_matches_a_groupby_over_the_columns(self, seed):
        from cil_regionalization.stats import window_means

        df = self._yearly(seed)
        out = window_means(df, time_col="epoch", windows=self.WINDOWS, summation="fast")
        pd.testing.assert_frame_equal(
            out, self._by_columns(df, self.WINDOWS), check_exact=True
        )

    def test_window_whose_rows_all_miss_a_key(self):
        from cil_regionalization.stats import window_means

        df = self._yearly(0)
        df.loc[df["epoch"].between(2030, 2039), "kumquat"] = None
        df = df.drop_duplicates(subset=["kumquat", "quince", "fig", "epoch"])
        out = window_means(df, time_col="epoch", windows=self.WINDOWS, summation="fast")
        pd.testing.assert_frame_equal(
            out, self._by_columns(df, self.WINDOWS), check_exact=True
        )

    def test_duplicates_outside_every_window_are_refused(self):
        from cil_regionalization.stats import window_means

        df = self._yearly(1)
        outside = df.loc[df["epoch"] == 2016].iloc[[0]]
        with pytest.raises(ValueError, match="1 rows duplicated"):
            window_means(
                pd.concat([df, outside]),
                time_col="epoch",
                windows=self.WINDOWS,
                summation="fast",
            )

    def test_rows_differing_only_in_missing_keys_are_duplicates(self):
        from cil_regionalization.stats import window_means

        df = _frame(
            [
                {"kumquat": None, "quince": np.nan, "epoch": 2050, "value": 1.0},
                {"kumquat": None, "quince": np.nan, "epoch": 2050, "value": 2.0},
            ]
        )
        with pytest.raises(ValueError, match="1 rows duplicated"):
            window_means(df, time_col="epoch", windows=[(2050, 2050)], summation="fast")

    def test_nullable_values_come_back_as_float64(self):
        """A window mean is float64 whatever the column was. The values
        are those of a groupby over the nullable column, with NaN where
        it gives NA."""
        from cil_regionalization.stats import window_means

        df = self._yearly(2)
        df["value"] = df["value"].astype("Float64")
        out = window_means(df, time_col="epoch", windows=self.WINDOWS, summation="fast")
        assert out["value"].dtype == np.dtype("float64")
        expected = self._by_columns(df, self.WINDOWS)
        assert expected["value"].dtype == "Float64"
        expected["value"] = expected["value"].to_numpy(dtype="float64", na_value=np.nan)
        pd.testing.assert_frame_equal(out, expected, check_exact=True)


class TestPooledStatisticsGuards:
    def test_presummarized_input_refused(self):
        from cil_regionalization.stats import pooled_statistics

        df = _frame([{"zeppelin": "d1", "statistic": "q50", "value": 1.0}])
        with pytest.raises(ValueError, match="The data holds statistics"):
            pooled_statistics(
                df,
                sample_dims=["zeppelin"],
                quantile_method="linear",
                summation="fast",
            )

    def test_matches_summarize_samples_shape(self):
        from cil_regionalization.stats import pooled_statistics

        df = _frame(
            [
                {"target": "T1", "zeppelin": "d1", "value": 1.0},
                {"target": "T1", "zeppelin": "d2", "value": 3.0},
            ]
        )
        out = pooled_statistics(
            df,
            sample_dims=["zeppelin"],
            quantiles=[0.5],
            quantile_method="linear",
            summation="fast",
        )
        assert list(out.columns) == ["target", "statistic", "value", "plain_median"]
        assert set(out["statistic"]) == {"mean", "q50"}


class TestMemberCount:
    """`include_n_members` reports how many members each statistic was
    computed from. It is off by default, so outputs keep their columns."""

    def _members(self) -> pd.DataFrame:
        return _frame(
            [
                {"target": "T1", "zeppelin": "d1", "value": 1.0},
                {"target": "T1", "zeppelin": "d2", "value": 3.0},
                {"target": "T1", "zeppelin": "d3", "value": float("nan")},
                {"target": "T2", "zeppelin": "d1", "value": 2.0},
                {"target": "T2", "zeppelin": "d2", "value": 4.0},
                {"target": "T2", "zeppelin": "d3", "value": 6.0},
            ]
        )

    def test_off_by_default(self):
        from cil_regionalization.stats import pooled_statistics

        out = pooled_statistics(
            self._members(),
            sample_dims=["zeppelin"],
            quantile_method="linear",
            summation="fast",
        )
        assert list(out.columns) == ["target", "statistic", "value", "plain_median"]

    def test_nan_member_is_not_counted(self):
        from cil_regionalization.stats import pooled_statistics

        out = pooled_statistics(
            self._members(),
            sample_dims=["zeppelin"],
            quantiles=[0.5],
            include_n_members=True,
            model_dims=["zeppelin"],
            quantile_method="linear",
            summation="fast",
        )
        assert list(out.columns) == [
            "target",
            "statistic",
            "value",
            "plain_median",
            "n_members",
            "n_models",
        ]
        assert out["n_members"].dtype == np.int64
        counts = out.set_index(["target", "statistic"])["n_members"].to_dict()
        assert counts == {
            ("T1", "mean"): 2,
            ("T1", "q50"): 2,
            ("T2", "mean"): 3,
            ("T2", "q50"): 3,
        }

    def test_zero_weight_member_is_not_counted(self):
        from cil_regionalization.stats import pooled_statistics

        # T1 keeps d1 only: d2 has no weight and d3 has no value.
        # T2 keeps d1 and d2: d3 has no weight.
        df = self._members().assign(tonnage=[1.0, 0.0, 1.0, 1.0, 2.0, 0.0])
        out = pooled_statistics(
            df,
            sample_dims=["zeppelin"],
            weight_col="tonnage",
            include_n_members=True,
            model_dims=["zeppelin"],
            quantile_method="lower_step",
            summation="fast",
        )
        assert list(out.columns) == [
            "target",
            "statistic",
            "value",
            "plain_median",
            "n_members",
            "n_models",
        ]
        assert out.set_index("target")["n_members"].to_dict() == {"T1": 1, "T2": 2}

    def test_summarize_samples_agrees_with_staged_path(self):
        from cil_regionalization.stats import pooled_statistics, window_means

        # T1's d3 is NaN in every year, so it has no window mean. T2's d3
        # is NaN in one year only and still counts.
        nan = float("nan")
        values = {
            ("T1", "d1"): (1.0, 2.0),
            ("T1", "d2"): (3.0, 4.0),
            ("T1", "d3"): (nan, nan),
            ("T2", "d1"): (2.0, 3.0),
            ("T2", "d2"): (4.0, 5.0),
            ("T2", "d3"): (6.0, nan),
        }
        df = _frame(
            [
                {"target": tgt, "zeppelin": zep, "epoch": epoch, "value": v}
                for (tgt, zep), pair in values.items()
                for epoch, v in zip((2050, 2051), pair)
            ]
        )
        single = summarize_samples(
            df,
            sample_dims=["zeppelin"],
            time_col="epoch",
            window=(2050, 2051),
            quantiles=[0.5],
            include_n_members=True,
            model_dims=["zeppelin"],
            quantile_method="linear",
            summation="fast",
        )
        staged = pooled_statistics(
            window_means(
                df,
                time_col="epoch",
                windows=[(2050, 2051)],
                summation="fast",
            ),
            sample_dims=["zeppelin"],
            quantiles=[0.5],
            include_n_members=True,
            model_dims=["zeppelin"],
            quantile_method="linear",
            summation="fast",
        )
        assert list(single.columns) == [
            "target",
            "statistic",
            "value",
            "plain_median",
            "n_members",
            "n_models",
        ]
        key = ["target", "statistic"]
        assert single.set_index(key)["n_members"].to_dict() == {
            ("T1", "mean"): 2,
            ("T1", "q50"): 2,
            ("T2", "mean"): 3,
            ("T2", "q50"): 3,
        }
        cols = key + ["value", "n_members"]
        pd.testing.assert_frame_equal(
            staged.sort_values(key).reset_index(drop=True)[cols],
            single.sort_values(key).reset_index(drop=True)[cols],
            check_exact=False,
            rtol=1e-12,
        )

    def test_existing_n_members_column_refused(self):
        from cil_regionalization.stats import pooled_statistics

        df = self._members().assign(n_members=4)
        with pytest.raises(ValueError, match="n_members"):
            pooled_statistics(
                df,
                sample_dims=["zeppelin"],
                include_n_members=True,
                model_dims=["zeppelin"],
                quantile_method="linear",
                summation="fast",
            )
        with pytest.raises(ValueError, match="n_members"):
            summarize_samples(
                df.assign(epoch=2050),
                sample_dims=["zeppelin"],
                time_col="epoch",
                window=(2050, 2050),
                include_n_members=True,
                model_dims=["zeppelin"],
                quantile_method="linear",
                summation="fast",
            )
        # Without the keyword it is an identity column, as before.
        out = pooled_statistics(
            df,
            sample_dims=["zeppelin"],
            quantile_method="linear",
            summation="fast",
        )
        assert list(out.columns) == [
            "target",
            "n_members",
            "statistic",
            "value",
            "plain_median",
        ]


class TestIdentityGroups:
    """The duplicate check and the grouping run on one set of codes
    instead of `DataFrame.duplicated` and a groupby over the columns;
    they must agree with those exactly, key dtypes and missing values
    included."""

    @staticmethod
    def _members(seed: int, n: int = 3000) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        df = pd.DataFrame(
            {
                "kumquat": rng.choice(
                    ["a", "b", "c", None], n, p=[0.4, 0.3, 0.28, 0.02]
                ),
                "quince": rng.integers(0, 7, n).astype("float64"),
                "fig": pd.Categorical(
                    rng.choice(["x", "y", "z"], n), categories=["z", "y", "x", "unused"]
                ),
                "zeppelin": rng.integers(0, 5, n),
                "blimp": pd.Categorical(rng.choice(["p", "q"], n)),
                "value": rng.normal(size=n),
                "w": rng.random(n),
            }
        )
        df.loc[rng.random(n) < 0.02, "quince"] = np.nan
        df.loc[rng.random(n) < 0.02, "fig"] = np.nan
        df.loc[rng.random(n) < 0.02, "blimp"] = np.nan
        return df

    IDENTITY = ["kumquat", "quince", "fig"]
    SAMPLE = ["zeppelin", "blimp"]

    @pytest.mark.parametrize("seed", range(5))
    def test_grouping_matches_groupby(self, seed):
        from cil_regionalization.stats import _grouping_ids, _identity_groups

        df = self._members(seed)
        gid, n = _grouping_ids(_identity_groups(df, self.IDENTITY))
        grouped = df.groupby(self.IDENTITY, sort=False, observed=True)
        dropped = df[self.IDENTITY].isna().any(axis=1).to_numpy()
        expected = np.where(dropped, -1, grouped.ngroup().fillna(-1).to_numpy())
        np.testing.assert_array_equal(gid, expected)
        assert n == grouped.ngroups

    @pytest.mark.parametrize("seed", range(5))
    def test_duplicate_check_matches_duplicated(self, seed):
        from cil_regionalization.stats import _has_duplicates, _identity_groups

        df = self._members(seed)
        key = self.IDENTITY + self.SAMPLE
        unique = df.drop_duplicates(subset=key).reset_index(drop=True)
        for frame in (df, unique):
            got = _has_duplicates(
                frame, _identity_groups(frame, self.IDENTITY), self.SAMPLE
            )
            assert got == frame.duplicated(subset=key).any()

    def test_rows_differing_only_in_missing_keys_are_duplicates(self):
        from cil_regionalization.stats import pooled_statistics

        df = _frame(
            [
                {"kumquat": None, "quince": np.nan, "zeppelin": "d1", "value": 1.0},
                {"kumquat": None, "quince": np.nan, "zeppelin": "d1", "value": 2.0},
            ]
        )
        with pytest.raises(ValueError, match="1 rows duplicated"):
            pooled_statistics(
                df,
                sample_dims=["zeppelin"],
                quantile_method="linear",
                summation="fast",
            )

    def test_extending_codes_leaves_them_unchanged(self):
        from cil_regionalization.stats import _has_duplicates, _identity_groups

        df = self._members(0)
        groups = _identity_groups(df, self.IDENTITY)
        before = groups.ids.copy()
        _has_duplicates(df, groups, self.SAMPLE)
        np.testing.assert_array_equal(groups.ids, before)

    def test_key_ranges_past_the_dense_limit(self):
        from cil_regionalization.stats import _grouping_ids, _identity_groups

        rng = np.random.default_rng(7)
        df = pd.DataFrame({c: rng.integers(0, 10**6, 500) for c in "abcd"})
        df = pd.concat([df, df.iloc[:100]], ignore_index=True)
        gid, n = _grouping_ids(_identity_groups(df, list("abcd")))
        grouped = df.groupby(list("abcd"), sort=False)
        np.testing.assert_array_equal(gid, grouped.ngroup().to_numpy())
        assert n == grouped.ngroups == 500

    @pytest.mark.parametrize("weighted", [False, True])
    def test_statistics_match_a_groupby_over_the_columns(self, weighted):
        """Every group's statistics from the rows a groupby over the
        identity columns hands over, in the same group order and with
        the same key dtypes."""
        from cil_regionalization.stats import pooled_statistics

        df = self._members(3).drop_duplicates(subset=self.IDENTITY + self.SAMPLE)
        if not weighted:
            df = df.drop(columns="w")
        out = pooled_statistics(
            df,
            sample_dims=self.SAMPLE,
            quantiles=[0.17, 0.5],
            weight_col="w" if weighted else None,
            quantile_method="lower_step" if weighted else "linear",
            summation="fast",
        )
        mean = out.loc[out["statistic"] == "mean"].reset_index(drop=True)
        grouped = df.groupby(self.IDENTITY, sort=False, observed=True)
        if weighted:
            expected = [np.average(g["value"], weights=g["w"]) for _, g in grouped]
            keys = pd.DataFrame([k for k, _ in grouped], columns=self.IDENTITY)
        else:
            expected = grouped["value"].mean().to_numpy()
            keys = grouped["value"].mean().reset_index()[self.IDENTITY]
        pd.testing.assert_frame_equal(mean[self.IDENTITY], keys)
        np.testing.assert_array_equal(mean["value"].to_numpy(), expected)

    def test_nullable_values_keep_their_dtype_unweighted(self):
        """The unweighted statistics come back in the value column's own
        dtype, as a groupby over the columns returns them: a nullable
        Float64 column with missing entries stays Float64."""
        from cil_regionalization.stats import pooled_statistics

        df = self._members(4).drop_duplicates(subset=self.IDENTITY + self.SAMPLE)
        df = df.drop(columns="w")
        df["value"] = df["value"].astype("Float64")
        df.loc[df.index[::23], "value"] = pd.NA
        out = pooled_statistics(
            df,
            sample_dims=self.SAMPLE,
            quantiles=[0.5],
            quantile_method="linear",
            summation="fast",
        )
        assert out["value"].dtype == "Float64"
        grouped = df.groupby(self.IDENTITY, sort=False, observed=True)["value"]
        for label, expected in (
            ("mean", grouped.mean()),
            ("q50", grouped.quantile(0.5)),
        ):
            got = out.loc[out["statistic"] == label, "value"].reset_index(drop=True)
            pd.testing.assert_series_equal(
                got,
                expected.reset_index(drop=True),
                check_exact=True,
                check_names=False,
            )


class TestWeightedStatistics:
    """The weighted path reproduces the historical extraction tool's
    WeightedECDF: weighted average for the mean, left step inverse of
    the weighted empirical distribution for quantiles."""

    @staticmethod
    def _historical_quantile(values, weights, q):
        # A direct transcription of the historical tool's inverse().
        order = sorted(range(len(values)), key=lambda ii: values[ii])
        values = np.array([values[ii] for ii in order], dtype=float)
        weights = np.array([weights[ii] for ii in order], dtype=float)
        pp = np.cumsum(weights) / weights.sum()
        index = int(np.searchsorted(pp, q)) - 1
        if index < 0:
            return float("-inf")
        return float(values[index])

    def _members(self, values, weights):
        rows = [
            {"zeppelin": f"d{i}", "value": v, "w": w}
            for i, (v, w) in enumerate(zip(values, weights))
        ]
        return _frame(rows)

    def test_weighted_mean_is_weighted_average(self):
        from cil_regionalization.stats import pooled_statistics

        values = [1.0, 2.0, 10.0]
        weights = [0.2, 0.2, 0.6]
        out = pooled_statistics(
            self._members(values, weights),
            sample_dims=["zeppelin"],
            weight_col="w",
            quantile_method="lower_step",
            summation="fast",
        )
        mean = float(out.loc[out["statistic"] == "mean", "value"].iloc[0])
        assert mean == pytest.approx(np.average(values, weights=weights))

    def test_quantiles_match_historical_step_inverse(self):
        from cil_regionalization.stats import pooled_statistics

        rng = np.random.default_rng(7)
        values = list(rng.normal(size=15))
        weights = list(rng.uniform(0.01, 0.1, size=15))
        qs = [0.05, 0.17, 0.5, 0.83, 0.95]
        out = pooled_statistics(
            self._members(values, weights),
            sample_dims=["zeppelin"],
            quantiles=qs,
            include_mean=False,
            weight_col="w",
            quantile_method="lower_step",
            summation="fast",
        )
        for q in qs:
            from cil_regionalization.stats import _quantile_label

            got = float(
                out.loc[out["statistic"] == _quantile_label(q), "value"].iloc[0]
            )
            assert got == pytest.approx(
                self._historical_quantile(values, weights, q)
            ), q

    def test_quantile_below_first_step_is_minus_inf(self):
        from cil_regionalization.stats import pooled_statistics

        out = pooled_statistics(
            self._members([1.0, 2.0], [0.5, 0.5]),
            sample_dims=["zeppelin"],
            quantiles=[0.1],
            include_mean=False,
            weight_col="w",
            quantile_method="lower_step",
            summation="fast",
        )
        assert float(out["value"].iloc[0]) == float("-inf")

    def test_equal_weights_median_is_ordinary_median(self):
        from cil_regionalization.stats import pooled_statistics

        values = [1.0, 2.0, 7.0, 11.0]
        out = pooled_statistics(
            self._members(values, [0.25] * 4),
            sample_dims=["zeppelin"],
            quantiles=[0.5],
            include_mean=False,
            weight_col="w",
            quantile_method="lower_step",
            summation="fast",
        )
        assert float(out["value"].iloc[0]) == pytest.approx(np.median(values))

    def test_equal_weights_differ_from_unweighted_off_median(self):
        # The documented definitional difference: the weighted path uses
        # the step distribution, the unweighted path interpolates.
        from cil_regionalization.stats import pooled_statistics

        values = [1.0, 2.0, 7.0, 11.0]
        weighted = pooled_statistics(
            self._members(values, [0.25] * 4),
            sample_dims=["zeppelin"],
            quantiles=[0.95],
            include_mean=False,
            weight_col="w",
            quantile_method="lower_step",
            summation="fast",
        )
        unweighted = pooled_statistics(
            self._members(values, [0.25] * 4).drop(columns="w"),
            sample_dims=["zeppelin"],
            quantiles=[0.95],
            include_mean=False,
            quantile_method="linear",
            summation="fast",
        )
        assert float(weighted["value"].iloc[0]) == pytest.approx(
            self._historical_quantile(values, [0.25] * 4, 0.95)
        )
        assert float(unweighted["value"].iloc[0]) == pytest.approx(
            np.quantile(values, 0.95)
        )
        assert float(weighted["value"].iloc[0]) != float(unweighted["value"].iloc[0])

    def test_zero_weight_excludes_member(self):
        from cil_regionalization.stats import pooled_statistics

        out = pooled_statistics(
            self._members([1.0, 2.0, 1000.0], [0.5, 0.5, 0.0]),
            sample_dims=["zeppelin"],
            weight_col="w",
            quantile_method="lower_step",
            summation="fast",
        )
        mean = float(out.loc[out["statistic"] == "mean", "value"].iloc[0])
        assert mean == pytest.approx(1.5)

    def test_weight_column_stays_out_of_the_output(self):
        # The weight column is neither an identity dimension nor an
        # output column; the weighted output has the unweighted shape.
        from cil_regionalization.stats import pooled_statistics

        df = self._members([1.0, 2.0, 7.0], [0.9, 0.05, 0.05])
        weighted = pooled_statistics(
            df,
            sample_dims=["zeppelin"],
            quantiles=[0.5],
            weight_col="w",
            quantile_method="lower_step",
            summation="fast",
        )
        unweighted = pooled_statistics(
            df.drop(columns="w"),
            sample_dims=["zeppelin"],
            quantiles=[0.5],
            quantile_method="linear",
            summation="fast",
        )
        assert list(weighted.columns) == list(unweighted.columns)
        assert "w" not in weighted.columns
        assert len(weighted) == len(unweighted)

    def test_summarize_samples_weighted_end_to_end(self):
        # Window means first, then weighted statistics; the weight rides
        # along the member's time rows.
        rows = []
        for member, (level, w) in {
            "d1": (0.0, 0.6),
            "d2": (10.0, 0.4),
        }.items():
            for year in (2050, 2051):
                rows.append({"zeppelin": member, "epoch": year, "value": level, "w": w})
        out = summarize_samples(
            _frame(rows),
            sample_dims=["zeppelin"],
            time_col="epoch",
            window=(2050, 2051),
            weight_col="w",
            quantile_method="lower_step",
            summation="fast",
        )
        mean = float(out.loc[out["statistic"] == "mean", "value"].iloc[0])
        assert mean == pytest.approx(4.0)

    def test_weight_varying_within_member_raises(self):
        rows = [
            {"zeppelin": "d1", "epoch": 2050, "value": 1.0, "w": 0.5},
            {"zeppelin": "d1", "epoch": 2051, "value": 1.0, "w": 0.6},
        ]
        with pytest.raises(ValueError, match="varies within"):
            summarize_samples(
                _frame(rows),
                sample_dims=["zeppelin"],
                time_col="epoch",
                window=(2050, 2051),
                weight_col="w",
                quantile_method="lower_step",
                summation="fast",
            )

    def test_bad_weights_raise(self):
        from cil_regionalization.stats import pooled_statistics

        for bad, match in (
            ([0.5, float("nan")], "missing values"),
            ([0.5, -0.1], "negative"),
            ([0.5, float("inf")], "non-finite"),
        ):
            with pytest.raises(ValueError, match=match):
                pooled_statistics(
                    self._members([1.0, 2.0], bad),
                    sample_dims=["zeppelin"],
                    weight_col="w",
                    quantile_method="lower_step",
                    summation="fast",
                )

    def test_all_zero_weights_raise(self):
        from cil_regionalization.stats import pooled_statistics

        with pytest.raises(ValueError, match="that have a value all have weight zero"):
            pooled_statistics(
                self._members([1.0, 2.0], [0.0, 0.0]),
                sample_dims=["zeppelin"],
                weight_col="w",
                quantile_method="lower_step",
                summation="fast",
            )

    def test_missing_weight_column_raises(self):
        from cil_regionalization.stats import pooled_statistics

        with pytest.raises(ValueError, match="missing weight column"):
            pooled_statistics(
                self._members([1.0], [1.0]).drop(columns="w"),
                sample_dims=["zeppelin"],
                weight_col="w",
                quantile_method="lower_step",
                summation="fast",
            )


class TestUnweightedModelWarning:
    """Pooling with ``model_dims`` named and no weights warns, keyed on
    the declaration and on no name of a column."""

    def _gcm_frame(self):
        return _frame(
            [
                {"gcm": "m1", "value": 1.0},
                {"gcm": "m2", "value": 2.0},
            ]
        )

    @pytest.mark.parametrize("name", ["gcm", "zeppelin"])
    def test_unweighted_models_warn_under_any_name(self, name):
        """It went red on the check of a column named gcm, under
        zeppelin, and on the message that named a lab."""
        import warnings

        from cil_regionalization.stats import (
            UnweightedModelWeightsWarning,
            pooled_statistics,
        )

        frame = self._gcm_frame().rename(columns={"gcm": name})
        with pytest.warns(UnweightedModelWeightsWarning) as caught:
            with warnings.catch_warnings():
                warnings.simplefilter("always")
                pooled_statistics(
                    frame,
                    sample_dims=[name],
                    model_dims=[name],
                    quantile_method="linear",
                    summation="fast",
                )
        assert str(caught[0].message) == (
            f"model_dims ['{name}'] names the climate model and weight_col is "
            f"not set, so every climate model counts the same. Set weight_col "
            f"to weight them, or filter UnweightedModelWeightsWarning where "
            f"equal weights are meant."
        )

    def test_the_first_half_warns_too(self):
        from cil_regionalization.stats import (
            UnweightedModelWeightsWarning,
            summarize_samples,
        )

        with pytest.warns(UnweightedModelWeightsWarning, match="model_dims"):
            summarize_samples(
                self._gcm_frame().assign(year=2050),
                sample_dims=["gcm"],
                model_dims=["gcm"],
                time_col="year",
                window=(2050, 2050),
                quantile_method="linear",
                summation="fast",
            )

    def test_weighted_models_do_not_warn(self):
        import warnings

        from cil_regionalization.stats import pooled_statistics

        df = self._gcm_frame().assign(w=0.5)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pooled_statistics(
                df,
                sample_dims=["gcm"],
                model_dims=["gcm"],
                weight_col="w",
                quantile_method="lower_step",
                summation="fast",
            )

    def test_no_model_dims_do_not_warn_whatever_the_columns_are_called(self):
        """A column named gcm is a column like any other."""
        import warnings

        from cil_regionalization.stats import pooled_statistics

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pooled_statistics(
                self._gcm_frame(),
                sample_dims=["gcm"],
                quantile_method="linear",
                summation="fast",
            )

    def test_warning_is_suppressible(self):
        import warnings

        from cil_regionalization.stats import (
            UnweightedModelWeightsWarning,
            pooled_statistics,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.filterwarnings("ignore", category=UnweightedModelWeightsWarning)
            pooled_statistics(
                self._gcm_frame(),
                sample_dims=["gcm"],
                model_dims=["gcm"],
                quantile_method="linear",
                summation="fast",
            )

    def test_the_module_names_no_lab(self):
        """It went red on the message that named one."""
        import cil_regionalization.stats as module

        assert "Climate Impact Lab" not in Path(module.__file__).read_text()


class TestSingleYearWindow:
    """A window whose start equals its end is labeled by the year alone."""

    def _series(self) -> pd.DataFrame:
        return _frame(
            [
                {"zeppelin": d, "epoch": y, "value": v + 10.0 * i}
                for i, d in enumerate(["d1", "d2"])
                for y, v in [(2050, 1.0), (2051, 3.0), (2081, 7.0)]
            ]
        )

    def test_label_is_the_year_alone(self):
        from cil_regionalization.stats import window_means

        out = window_means(
            self._series(),
            time_col="epoch",
            windows=[(2050, 2051), (2081, 2081)],
            summation="fast",
        )
        assert set(out["window"]) == {"2050-2051", "2081"}

    def test_single_year_window_carries_that_year_untouched(self):
        from cil_regionalization.stats import window_means

        out = window_means(
            self._series(),
            time_col="epoch",
            windows=[(2081, 2081)],
            summation="fast",
        )
        d1 = out.loc[out["zeppelin"] == "d1", "value"].iloc[0]
        assert d1 == pytest.approx(7.0)

    def test_overlapping_range_and_year_windows_coexist(self):
        # The production request: 2080-2099 and 2099 side by side. The
        # single year is inside the range window, which is fine; the
        # labels differ and each window means independently.
        from cil_regionalization.stats import window_means

        rows = [
            {"zeppelin": "d1", "epoch": 2080, "value": 2.0},
            {"zeppelin": "d1", "epoch": 2099, "value": 4.0},
        ]
        out = window_means(
            _frame(rows),
            time_col="epoch",
            windows=[(2080, 2099), (2099, 2099)],
            summation="fast",
        )
        by_window = out.set_index("window")["value"]
        assert by_window["2080-2099"] == pytest.approx(3.0)
        assert by_window["2099"] == pytest.approx(4.0)


class TestCategoricalIdentityColumns:
    """Identity columns arriving as pandas categoricals (the passthrough
    pipeline dictionary-encodes its region column for memory) must give
    the same statistics as plain strings, on every pandas version:
    every groupby in the module pins observed=True."""

    def _members(self) -> pd.DataFrame:
        return _frame(
            [
                {"target": t, "zeppelin": d, "value": v, "w": w}
                for t, base in [("T1", 0.0), ("T2", 100.0)]
                for d, v, w in [
                    ("d1", base + 1.0, 0.6),
                    ("d2", base + 3.0, 0.3),
                    ("d3", base + 5.0, 0.1),
                ]
            ]
        )

    def test_weighted_statistics_match_string_identity(self):
        from cil_regionalization.stats import pooled_statistics

        plain = self._members()
        cat = plain.assign(target=plain["target"].astype("category"))
        out_plain = pooled_statistics(
            plain,
            sample_dims=["zeppelin"],
            quantiles=[0.5],
            weight_col="w",
            quantile_method="lower_step",
            summation="fast",
        )
        out_cat = pooled_statistics(
            cat,
            sample_dims=["zeppelin"],
            quantiles=[0.5],
            weight_col="w",
            quantile_method="lower_step",
            summation="fast",
        )
        out_cat["target"] = out_cat["target"].astype(str)
        key = ["target", "statistic"]
        pd.testing.assert_frame_equal(
            out_plain.sort_values(key).reset_index(drop=True),
            out_cat.sort_values(key).reset_index(drop=True),
            check_dtype=False,
            check_categorical=False,
        )

    def test_unweighted_statistics_match_string_identity(self):
        from cil_regionalization.stats import pooled_statistics

        plain = self._members().drop(columns="w")
        cat = plain.assign(target=plain["target"].astype("category"))
        out_plain = pooled_statistics(
            plain,
            sample_dims=["zeppelin"],
            quantiles=[0.5],
            quantile_method="linear",
            summation="fast",
        )
        out_cat = pooled_statistics(
            cat,
            sample_dims=["zeppelin"],
            quantiles=[0.5],
            quantile_method="linear",
            summation="fast",
        )
        out_cat["target"] = out_cat["target"].astype(str)
        key = ["target", "statistic"]
        pd.testing.assert_frame_equal(
            out_plain.sort_values(key).reset_index(drop=True),
            out_cat.sort_values(key).reset_index(drop=True),
            check_dtype=False,
            check_categorical=False,
        )

    def test_window_means_accept_categorical_group_columns(self):
        from cil_regionalization.stats import window_means

        rows = _frame(
            [
                {"target": t, "epoch": y, "value": v}
                for t in ["T1", "T2"]
                for y, v in [(2050, 1.0), (2051, 3.0)]
            ]
        )
        rows["target"] = rows["target"].astype("category")
        out = window_means(
            rows,
            time_col="epoch",
            windows=[(2050, 2051)],
            summation="fast",
        )
        assert len(out) == 2
        assert set(out["value"]) == {2.0}


class TestMixtureQuantile:
    QS = [0.001, 0.05, 0.25, 0.5, 0.75, 0.95, 0.999]

    def test_one_normal(self):
        got = mixture_quantile([1.0], [3.0], [4.0], self.QS)
        want = [NormalDist(3.0, 2.0).inv_cdf(q) for q in self.QS]
        assert np.allclose(got, want, rtol=0, atol=1e-12)

    def test_identical_normals_are_one_normal(self):
        got = mixture_quantile([0.2, 0.5, 0.3], [-1.0] * 3, [0.25] * 3, self.QS)
        want = [NormalDist(-1.0, 0.5).inv_cdf(q) for q in self.QS]
        assert np.allclose(got, want, rtol=0, atol=1e-12)

    def test_symmetric_pair_has_median_at_center(self):
        assert mixture_quantile([1, 1], [5.0, 9.0], [1.0, 1.0], 0.5) == pytest.approx(
            7.0, abs=1e-12
        )
        lo, hi = mixture_quantile([1, 1], [-2.0, 2.0], [0.5, 0.5], [0.1, 0.9])
        assert lo == pytest.approx(-hi, abs=1e-12)

    def test_cdf_at_the_quantile_is_q(self):
        w, m, v = [0.2, 0.5, 0.3], [-3.0, 0.0, 4.0], [1.0, 0.25, 4.0]
        dists = [NormalDist(mi, np.sqrt(vi)) for mi, vi in zip(m, v)]
        for q in self.QS:
            x = mixture_quantile(w, m, v, q)
            assert sum(wi * d.cdf(x) for wi, d in zip(w, dists)) == pytest.approx(
                q, abs=1e-12
            )

    def test_far_tails(self):
        for q in (1e-10, 1 - 1e-10):
            got = mixture_quantile([1.0], [0.0], [1.0], q)
            assert got == pytest.approx(NormalDist().inv_cdf(q), rel=1e-9)

    def test_weights_need_not_sum_to_one(self):
        a = mixture_quantile([2.0, 6.0], [0.0, 3.0], [1.0, 2.0], self.QS)
        b = mixture_quantile([0.25, 0.75], [0.0, 3.0], [1.0, 2.0], self.QS)
        assert np.array_equal(a, b)

    def test_zero_weight_component_is_ignored(self):
        a = mixture_quantile([1.0, 0.0], [0.0, 100.0], [1.0, 1.0], self.QS)
        b = mixture_quantile([1.0], [0.0], [1.0], self.QS)
        assert np.array_equal(a, b)

    def test_zero_variance_component_is_a_point_mass(self):
        # half the mass sits at 0, half is N(10, 1): everything between
        # about 0 and 0.5 maps to 0, and 0.75 is the normal's median
        assert mixture_quantile([1, 1], [0.0, 10.0], [0.0, 1.0], 0.25) == pytest.approx(
            0.0, abs=1e-12
        )
        assert mixture_quantile([1, 1], [0.0, 10.0], [0.0, 1.0], 0.75) == pytest.approx(
            10.0, abs=1e-12
        )
        assert mixture_quantile([1.0], [2.5], [0.0], 0.3) == 2.5

    def test_quantiles_at_zero_and_one(self):
        assert mixture_quantile([1, 1], [0.0, 1.0], [1.0, 0.0], 0.0) == -np.inf
        assert mixture_quantile([1, 1], [0.0, 1.0], [1.0, 0.0], 1.0) == np.inf
        assert mixture_quantile([1, 1], [-1.0, 4.0], [0.0, 0.0], 0.0) == -1.0
        assert mixture_quantile([1, 1], [-1.0, 4.0], [0.0, 0.0], 1.0) == 4.0

    def test_shape_follows_q(self):
        assert isinstance(mixture_quantile([1.0], [0.0], [1.0], 0.5), float)
        out = mixture_quantile([1.0], [0.0], [1.0], [[0.1, 0.2], [0.3, 0.4]])
        assert out.shape == (2, 2)

    def test_regions_match_a_loop_over_regions(self):
        rng = np.random.default_rng(3)
        n_r, n_c = 200, 7
        means = rng.normal(scale=5.0, size=(n_r, n_c))
        variances = rng.gamma(2.0, size=(n_r, n_c))
        variances[::17, 2] = 0.0  # some point masses
        weights = rng.random(n_c)
        weights[4] = 0.0
        qs = [0.0, 0.05, 0.17, 0.5, 0.83, 0.95, 1.0]
        got = mixture_quantile(weights, means, variances, qs)
        assert got.shape == (n_r, len(qs))
        for r in range(n_r):
            want = mixture_quantile(weights, means[r], variances[r], qs)
            assert np.allclose(got[r], want, rtol=1e-13, atol=1e-13)

    def test_per_region_weights_and_leading_shape(self):
        rng = np.random.default_rng(4)
        weights = rng.random((2, 3, 5))
        means = rng.normal(size=(2, 3, 5))
        variances = rng.random((2, 3, 5))
        got = mixture_quantile(weights, means, variances, [0.1, 0.9])
        assert got.shape == (2, 3, 2)
        assert got[1, 2, 0] == pytest.approx(
            mixture_quantile(weights[1, 2], means[1, 2], variances[1, 2], 0.1),
            abs=1e-13,
        )

    def test_bad_inputs_raise(self):
        with pytest.raises(ValueError, match="same length"):
            mixture_quantile([1.0, 1.0], [0.0], [1.0], 0.5)
        with pytest.raises(ValueError, match="non-negative"):
            mixture_quantile([-1.0, 2.0], [0.0, 1.0], [1.0, 1.0], 0.5)
        with pytest.raises(ValueError, match="sum to zero"):
            mixture_quantile([0.0], [0.0], [1.0], 0.5)
        with pytest.raises(ValueError, match="sum to zero"):
            mixture_quantile([[1.0, 1.0], [0.0, 0.0]], [0.0, 1.0], [1.0, 1.0], 0.5)
        with pytest.raises(ValueError, match="variances"):
            mixture_quantile([1.0], [0.0], [-1.0], 0.5)
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            mixture_quantile([1.0], [0.0], [1.0], 1.5)


class TestModelCount:
    """With the counts asked for, a row carries the samples behind it and
    the climate models among them, which are not the same number once
    there are batches."""

    @staticmethod
    def _draws(weights=None):
        rows = [
            {"target": "T1", "batch": f"b{b}", "gcm": gcm, "value": 1.0 + b + 10 * i}
            for i, gcm in enumerate(["CCSM4", "MIROC5"])
            for b in range(3)
        ]
        frame = pd.DataFrame(rows)
        if weights is not None:
            frame["w"] = frame["gcm"].map(weights)
        return frame

    def _counts(self, frame, **options):
        out = pooled_statistics(
            frame,
            sample_dims=["batch", "gcm"],
            quantiles=[0.5],
            include_n_members=True,
            model_dims=["gcm"],
            quantile_method=options.pop("quantile_method", "lower_step"),
            summation="fast",
            **options,
        )
        return out[["n_members", "n_models"]].drop_duplicates().to_dict("records")

    def test_three_batches_of_two_models_are_six_samples_of_two_models(self):
        """Failed with one count only, the samples."""
        assert self._counts(self._draws()) == [{"n_members": 6, "n_models": 2}]

    def test_a_model_of_weight_zero_is_counted_in_neither(self):
        frame = self._draws({"CCSM4": 0.0, "MIROC5": 1.0})
        assert self._counts(frame, weight_col="w") == [{"n_members": 3, "n_models": 1}]

    def test_a_model_with_no_value_is_not_counted(self):
        frame = self._draws()
        frame.loc[frame["gcm"] == "MIROC5", "value"] = np.nan
        assert self._counts(frame) == [{"n_members": 3, "n_models": 1}]

    def test_summarize_samples_counts_the_same(self):
        frame = pd.concat([self._draws().assign(year=y) for y in (2050, 2051)])
        out = summarize_samples(
            frame,
            sample_dims=["batch", "gcm"],
            time_col="year",
            window=(2050, 2051),
            quantiles=[0.5],
            include_n_members=True,
            model_dims=["gcm"],
            quantile_method="lower_step",
            summation="fast",
        )
        assert set(out["n_models"]) == {2} and set(out["n_members"]) == {6}

    def test_counts_without_the_model_columns_are_refused(self):
        with pytest.raises(ValueError, match="model_dims has to name"):
            pooled_statistics(
                self._draws(),
                sample_dims=["batch", "gcm"],
                include_n_members=True,
                quantile_method="lower_step",
                summation="fast",
            )

    def test_model_columns_without_the_counts_add_no_count(self):
        """They name the climate model for the warning as well. They were
        refused without the counts, and this went red on that."""
        out = pooled_statistics(
            self._draws(),
            sample_dims=["batch", "gcm"],
            model_dims=["gcm"],
            weight_col=None,
            quantile_method="lower_step",
            summation="fast",
        )
        assert "n_models" not in out.columns and "n_members" not in out.columns

    def test_model_columns_that_are_not_pooled_are_refused(self):
        with pytest.raises(ValueError, match=r"model_dims \['target'\] are not among"):
            pooled_statistics(
                self._draws(),
                sample_dims=["batch", "gcm"],
                include_n_members=True,
                model_dims=["target"],
                quantile_method="lower_step",
                summation="fast",
            )
