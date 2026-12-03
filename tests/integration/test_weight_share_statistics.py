"""A weight_share column, which apply_weights writes on every row, is the
share of a target's basis behind a value and not a dimension of it. The
statistics carry the smallest share of what they are taken over and do
not group by it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cil_regionalization.apply import SHARE_COLUMN, apply_weights
from cil_regionalization.pipelines import montecarlo
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from cil_regionalization.reduce import pandas_blocks
from cil_regionalization.stats import (
    pooled_statistics,
    summarize_samples,
    window_means,
)
from tests.integration.test_apply import SOURCE_VERSION, _artifact
from tests.integration.test_montecarlo_pipeline import (
    _LEVELS,
    _build_tree,
    _pipeline_cfg,
    _weights_artifact,
)

POOLED = dict(
    sample_dims=["batch", "gcm"],
    value_col="value",
    quantiles=[0.05, 0.5, 0.95],
    quantile_method="inverted_cdf",
    summation="exact",
)


def _members() -> pd.DataFrame:
    """One target in one window, four members, one of them resting on
    part of the target."""
    return pd.DataFrame(
        {
            "target": "A",
            "window": "2080-2099",
            "batch": ["b0", "b1", "b0", "b1"],
            "gcm": ["g0", "g0", "g1", "g1"],
            "value": [1.0, 2.0, 3.0, 4.0],
            SHARE_COLUMN: [1.0, 1.0, 0.6, 1.0],
            "w": [0.5, 0.5, 0.5, 0.5],
        }
    )


class TestPooledStatistics:
    @pytest.mark.parametrize("weighted", [False, True])
    def test_a_group_is_not_split_by_its_shares(self, weighted):
        """One row a statistic, as without the column, with the smallest
        share. It went red with two groups, one a share."""
        frame = _members() if weighted else _members().drop(columns="w")
        options = dict(POOLED, weight_col="w" if weighted else None)
        got = pooled_statistics(frame, **options)
        plain = pooled_statistics(frame.drop(columns=SHARE_COLUMN), **options)
        pd.testing.assert_frame_equal(
            got.drop(columns=SHARE_COLUMN), plain, check_exact=True
        )
        assert got[SHARE_COLUMN].tolist() == [0.6] * 4
        assert list(got.columns) == list(plain.columns) + [SHARE_COLUMN]

    def test_a_member_behind_nothing_does_not_lower_it(self):
        """A member with no value, or with weight zero, is not behind the
        statistic, so its share is not the statistic's."""
        frame = _members()
        frame.loc[0, "value"] = np.nan
        frame.loc[0, SHARE_COLUMN] = 0.1
        frame.loc[1, "w"] = 0.0
        frame.loc[1, SHARE_COLUMN] = 0.2
        got = pooled_statistics(frame, **POOLED, weight_col="w")
        assert got[SHARE_COLUMN].tolist() == [0.6] * 4

    def test_a_frame_without_the_column_gets_none(self):
        got = pooled_statistics(_members().drop(columns=[SHARE_COLUMN, "w"]), **POOLED)
        assert SHARE_COLUMN not in got.columns


class TestOneSetBehindAStatistic:
    """n_members, n_models and weight_share describe the members behind a
    statistic, and they take that set from one place. The frame has a
    member with no value and one at weight zero, each with a share below
    the rest, and two models."""

    @staticmethod
    def _frame() -> pd.DataFrame:
        frame = _members()
        frame.loc[0, "value"] = np.nan
        frame.loc[0, SHARE_COLUMN] = 0.1
        frame.loc[1, "w"] = 0.0
        frame.loc[1, SHARE_COLUMN] = 0.2
        return frame

    @staticmethod
    def _of(frame, weighted=True):
        return pooled_statistics(
            frame if weighted else frame.drop(columns="w"),
            sample_dims=["batch", "gcm"],
            value_col="value",
            quantiles=[],
            include_n_members=True,
            model_dims=["gcm"],
            weight_col="w" if weighted else None,
            quantile_method="inverted_cdf" if not weighted else "lower_step",
            summation="exact",
        )

    @pytest.mark.parametrize("weighted", [True, False])
    def test_the_counts_and_the_share_agree(self, weighted):
        """Weighted, the member with no value and the one at weight zero
        are behind nothing. Without weights only the first is left out."""
        got = self._of(self._frame(), weighted)
        if weighted:
            assert got[["n_members", "n_models", SHARE_COLUMN]].values.tolist() == [
                [2, 1, 0.6]
            ]
        else:
            assert got[["n_members", "n_models", SHARE_COLUMN]].values.tolist() == [
                [3, 2, 0.2]
            ]

    @pytest.mark.parametrize(
        ("weighted", "every", "expected"),
        [
            (True, lambda values, weights=None: ~np.isnan(values), [3, 2, 0.2]),
            (
                False,
                lambda values, weights=None: np.ones(len(values), bool),
                [4, 2, 0.1],
            ),
        ],
        ids=[
            "weighted, the member at weight zero",
            "unweighted, the one with no value",
        ],
    )
    def test_they_take_the_set_from_one_place(
        self, monkeypatch, weighted, every, expected
    ):
        """With one more member counted in that one place, all three move
        together, on the path with weights and the one without. It went
        red with each written out apart, and no one place to change."""
        from cil_regionalization import stats

        monkeypatch.setattr(stats, "_behind", every)
        got = self._of(self._frame(), weighted)
        assert got[["n_members", "n_models", SHARE_COLUMN]].values.tolist() == [
            expected
        ]


class TestWindowMeans:
    def test_a_member_is_not_split_by_the_shares_of_its_years(self):
        """The mean is over the years with a value, and so is the share.
        It went red with one window mean a share."""
        frame = pd.DataFrame(
            {
                "target": "A",
                "draw": "d0",
                "year": [2080, 2081, 2082, 2083],
                "value": [1.0, 2.0, np.nan, 4.0],
                SHARE_COLUMN: [1.0, 0.7, 0.0, 1.0],
            }
        )
        options = dict(time_col="year", windows=[(2080, 2083)], summation="exact")
        got = window_means(frame, **options)
        plain = window_means(frame.drop(columns=SHARE_COLUMN), **options)
        pd.testing.assert_frame_equal(
            got.drop(columns=SHARE_COLUMN), plain, check_exact=True
        )
        assert got[SHARE_COLUMN].tolist() == [0.7]


class TestSummarizeSamples:
    def test_the_frame_apply_weights_gives_is_summarized_as_without_its_shares(
        self,
    ):
        """s2 is missing from d1, so A rests on half its basis there. It
        went red with A split into a group of each share."""
        frame = pd.DataFrame(
            {"adm0": ["A", "A"], "unit_id": ["s1", "s2"], "popwt": [1.0, 1.0]}
        )
        rows = [
            {"unit_id": u, "draw": d, "t": t, "value": 1.0 + i + 0.25 * t}
            for i, (u, d, t) in enumerate(
                (u, d, t)
                for u in ("s1", "s2")
                for d in ("d0", "d1", "d2")
                for t in (2050, 2051)
            )
            if not (u == "s2" and d == "d1")
        ]
        artifact = _artifact(frame, id_fields=["adm0"], normalization="per_source")
        applied = apply_weights(
            artifact,
            pd.DataFrame(rows),
            kind="extensive",
            weight="pop",
            data_version=SOURCE_VERSION,
            policies=None,
            allow_partial_coverage=False,
        ).frame
        assert SHARE_COLUMN in applied.columns
        options = dict(
            sample_dims=["draw"],
            time_col="t",
            window=(2050, 2051),
            quantiles=[0.5],
            quantile_method="inverted_cdf",
            summation="exact",
        )
        got = summarize_samples(applied, **options)
        plain = summarize_samples(applied.drop(columns=SHARE_COLUMN), **options)
        pd.testing.assert_frame_equal(
            got.drop(columns=SHARE_COLUMN), plain, check_exact=True
        )
        assert set(got[SHARE_COLUMN]) == {0.5}


class TestThePipeline:
    """The pipeline takes the column off before the statistics and writes
    its own, so none of its routes changes. Checked, not assumed."""

    @staticmethod
    def _spied(monkeypatch) -> list[tuple[str, list[str]]]:
        seen: list[tuple[str, list[str]]] = []

        def spy(module, name):
            real = getattr(module, name)

            def wrapped(data, *args, **kwargs):
                seen.append((f"{module.__name__}.{name}", list(data.columns)))
                return real(data, *args, **kwargs)

            monkeypatch.setattr(module, name, wrapped)

        for module in (montecarlo, pandas_blocks):
            for name in ("window_means", "pooled_statistics"):
                spy(module, name)
        return seen

    def test_no_route_hands_the_statistics_the_column(self, tmp_path, monkeypatch):
        """Both routes, one stage and two, with one worker so every call
        is in this process. It went red with the leaf pass keeping the
        column."""
        weights = _weights_artifact(tmp_path, ["T1", "T2"])
        tree = tmp_path / "tree"
        _build_tree(tree, _LEVELS)
        seen = self._spied(monkeypatch)
        raw = _pipeline_cfg(
            weights, tree, tmp_path / "one", levels=_LEVELS
        ).model_dump()
        one = run_pipeline(MonteCarloPipelineConfig.model_validate(raw)).stats
        raw["output"].update(dir=str(tmp_path / "two"), write_leaves=True)
        run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="aggregate")
        raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": 1}}
        two = run_pipeline(
            MonteCarloPipelineConfig.model_validate(raw), stage="reduce"
        ).stats
        called = {name for name, _ in seen}
        assert called == {
            "cil_regionalization.pipelines.montecarlo.window_means",
            "cil_regionalization.pipelines.montecarlo.pooled_statistics",
            "cil_regionalization.reduce.pandas_blocks.window_means",
            "cil_regionalization.reduce.pandas_blocks.pooled_statistics",
        }
        assert all(SHARE_COLUMN not in columns for _, columns in seen)
        # the statistics' own share, written by the pipeline after them
        assert SHARE_COLUMN in one.columns and SHARE_COLUMN in two.columns
