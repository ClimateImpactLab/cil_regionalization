"""The per-draw arithmetic over several runs' frames, keyed on every
column but the value."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cil_regionalization.combine import combine


def _frame(values, years=(2050, 2051)) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["a"] * len(years) + ["b"] * len(years),
            "year": list(years) * 2,
            "value": np.asarray(values, dtype=float),
        }
    )


def _of(frames, signs, summation="exact"):
    return combine(frames, signs=signs, value_col="value", summation=summation)


class TestTheArithmetic:
    def test_a_sum_adds_each_row_of_every_frame(self):
        """It went red with no module to import."""
        got = _of([_frame([1, 2, 3, 4]), _frame([10, 20, 30, 40])], [1, 1])
        assert got["value"].tolist() == [11.0, 22.0, 33.0, 44.0]
        assert list(got.columns) == ["target", "year", "value"]

    def test_a_difference_takes_the_second_from_the_first(self):
        got = _of([_frame([10, 20, 30, 40]), _frame([1, 2, 3, 4])], [1, -1])
        assert got["value"].tolist() == [9.0, 18.0, 27.0, 36.0]

    def test_rows_are_matched_by_their_keys_and_not_their_order(self):
        second = _frame([10, 20, 30, 40]).iloc[::-1]
        got = _of([_frame([1, 2, 3, 4]), second], [1, 1])
        assert got["value"].tolist() == [11.0, 22.0, 33.0, 44.0]

    def test_a_nan_makes_the_row_nan_and_never_the_other_value(self):
        got = _of([_frame([1, np.nan, 3, 4]), _frame([10, 20, 30, 40])], [1, 1])
        assert np.isnan(got["value"].iloc[1])
        assert got["value"].drop(index=1).tolist() == [11.0, 33.0, 44.0]

    @pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
    def test_an_exact_sum_does_not_depend_on_the_order(self, order):
        """1e16 + 1 - 1e16 is 1. Added left to right in the first order
        the 1 is lost, since floats near 1e16 are 2 apart."""
        frames = [_frame([1e16] * 4), _frame([1.0] * 4), _frame([-1e16] * 4)]
        got = _of([frames[i] for i in order], [1, 1, 1])
        assert got["value"].tolist() == [1.0] * 4

    def test_a_fast_sum_adds_in_the_order_given(self):
        frames = [_frame([1e16] * 4), _frame([1.0] * 4), _frame([-1e16] * 4)]
        assert _of(frames, [1, 1, 1], "fast")["value"].tolist() == [0.0] * 4
        later = [frames[0], frames[2], frames[1]]
        assert _of(later, [1, 1, 1], "fast")["value"].tolist() == [1.0] * 4


class TestRefusals:
    def test_a_row_one_frame_lacks_is_refused_by_name(self):
        short = _frame([10, 20, 30, 40]).iloc[:3]
        with pytest.raises(ValueError, match=r"rice has no row for .*'b'.*2051"):
            combine(
                [_frame([1, 2, 3, 4]), short],
                signs=[1, 1],
                value_col="value",
                summation="exact",
                names=["corn", "rice"],
            )

    def test_other_columns_are_refused(self):
        other = _frame([1, 2, 3, 4]).rename(columns={"target": "region"})
        with pytest.raises(ValueError, match=r"columns"):
            _of([_frame([1, 2, 3, 4]), other], [1, 1])

    def test_a_repeated_row_is_refused(self):
        twice = pd.concat([_frame([1, 2, 3, 4]), _frame([1, 2, 3, 4]).iloc[:1]])
        with pytest.raises(ValueError, match=r"repeat"):
            _of([twice, _frame([1, 2, 3, 4])], [1, 1])

    def test_an_infinite_value_is_refused(self):
        with pytest.raises(ValueError, match=r"infinite"):
            _of([_frame([1, np.inf, 3, 4]), _frame([1, 2, 3, 4])], [1, 1])

    def test_statistics_are_refused(self):
        held = _frame([1, 2, 3, 4]).assign(statistic="q50")
        with pytest.raises(ValueError, match=r"holds statistics"):
            _of([held, _frame([1, 2, 3, 4]).assign(statistic="q50")], [1, 1])

    @pytest.mark.parametrize("signs", [[1, 2], [1], [0, 1]])
    def test_a_sign_is_one_or_minus_one_and_one_a_frame(self, signs):
        with pytest.raises(ValueError, match=r"sign"):
            _of([_frame([1, 2, 3, 4]), _frame([1, 2, 3, 4])], signs)
