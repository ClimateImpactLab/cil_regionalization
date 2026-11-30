"""The refusal of statistics given back as the input of a computation."""

from __future__ import annotations

import pandas as pd
import pytest

from cil_regionalization.statistics_input import refuse_statistics


def _leaf() -> pd.DataFrame:
    """Draws as a leaf holds them, a region, a year and a value."""
    return pd.DataFrame(
        {"unit_id": ["u1", "u2"], "year": [2050, 2050], "value": [1.0, 2.0]}
    )


def _reduced() -> pd.DataFrame:
    """Draws as a reduced frame holds them, a target, a window, the
    sample dimensions and a value."""
    return pd.DataFrame(
        {
            "target_id": ["T1", "T1"],
            "window": ["2050-2059", "2050-2059"],
            "gcm": ["CCSM4", "MIROC5"],
            "batch": ["b0", "b0"],
            "value": [1.0, 2.0],
        }
    )


def _aggregated_leaf() -> pd.DataFrame:
    """Draws as an aggregated leaf file holds them."""
    return pd.DataFrame(
        {
            "target_ordinal": [0, 1],
            "target_id": ["T1", "T2"],
            "year": [2050, 2050],
            "value": [1.0, 2.0],
        }
    )


class TestRefuseStatistics:
    def test_a_file_of_statistics_is_refused_by_name_with_what_to_do(self):
        """It went red with the check returning before it looked."""
        with pytest.raises(ValueError) as error:
            refuse_statistics(
                _leaf().assign(statistic="q50"), source="out/deaths.parquet"
            )
        assert str(error.value) == (
            "out/deaths.parquet holds statistics. It has a 'statistic' column. "
            "Read the draws the statistics were taken from in place of this "
            "file, since a difference, an aggregation or a window mean has to "
            "be formed before the statistics are taken. A ratio of quantiles or "
            "a mean of medians is not a statistic of anything."
        )

    @pytest.mark.parametrize(
        "column",
        [
            "statistic",
            "plain_median",
            "quantile",
            "q05",
            "deaths_q95",
            "mean",
            "value_mean",
        ],
    )
    def test_each_mark_of_statistics_is_refused_on_its_own(self, column):
        """It went red with each of the marks left out in turn."""
        with pytest.raises(ValueError, match="holds statistics. It has"):
            refuse_statistics(_leaf().assign(**{column: 1.0}))

    def test_rows_given_without_a_file_are_told_to_pass_the_draws(self):
        with pytest.raises(
            ValueError,
            match=r"^The data holds statistics\. .* Pass the draws the statistics were "
            r"taken from in place of these rows, since",
        ):
            refuse_statistics(_leaf().assign(statistic="mean"))

    @pytest.mark.parametrize("frame", [_leaf(), _reduced(), _aggregated_leaf()])
    def test_draws_pass(self, frame):
        """A leaf, a reduced frame and an aggregated leaf hold draws, and
        regroup and the reduce read the last two."""
        refuse_statistics(frame, source="some file")
