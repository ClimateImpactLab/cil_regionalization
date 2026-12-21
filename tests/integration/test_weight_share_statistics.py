"""A weight_share column, which apply_weights writes on every row, is the
share of a target's basis behind a value and not a dimension of it. The
statistics carry the smallest share of what they are taken over and do
not group by it."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cil_regionalization import leaves as leaf_format
from cil_regionalization.apply import SHARE_COLUMN, WeightsArtifact, apply_weights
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
    _GWL_LEVELS,
    _LEVELS,
    _build_gwl_tree,
    _build_tree,
    _leaves_manifest,
    _pipeline_cfg,
    _weights_artifact,
    _write_gmst,
    one_target_a_group,  # noqa: F401 - a fixture, used by name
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
    """Every route of the pipeline hands the statistics the column, so a
    statistic's share is taken by the same rule as a frame's."""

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

    def test_every_route_hands_the_statistics_the_column(self, tmp_path, monkeypatch):
        """Both routes, one stage and two, with one worker so every call
        is in this process. It went red with the leaf pass taking the
        column off."""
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
        assert all(SHARE_COLUMN in columns for _, columns in seen)
        assert SHARE_COLUMN in one.columns and SHARE_COLUMN in two.columns


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    return _weights_artifact(tmp_path, ["T1", "T2"])


def _t1_share(weights_dir: Path) -> float:
    """What T1 rests on without u2, which holds the rest of its basis."""
    frame = WeightsArtifact.load(weights_dir).frame
    basis = frame[frame["target_id"] == "T1"].set_index("unit_id")["area_raw"]
    return float(basis["u1"] / basis.sum())


def _edit(tree: Path, pattern: str, change) -> None:
    for path in sorted(tree.glob(pattern)):
        frame = pd.read_parquet(path)
        change(frame).to_parquet(path, index=False)


def _without(unit, year=None):
    """A leaf's rows with no value for ``unit``, in ``year`` or all."""

    def change(frame):
        at = frame["unit_id"] == unit
        if year is not None:
            at &= frame["year"] == year
        return frame.assign(value=frame["value"].where(~at))

    return change


def _lacking(unit):
    return lambda frame: frame[frame["unit_id"] != unit]


class TestSharePerStatistic:
    """A statistic's weight_share is the smallest share of the members
    behind it, in its window and kept levels, at one stage and at two.
    Each case went red with the smallest any pooled leaf gave the
    target, over all its years."""

    @staticmethod
    def _run(tmp_path, weights, edits=(), route="one", **stats):
        tree, out = tmp_path / "tree", tmp_path / route
        if not tree.exists():
            _build_tree(tree, _LEVELS)
            for pattern, change in edits:
                _edit(tree, pattern, change)
        raw = _pipeline_cfg(weights, tree, out, levels=_LEVELS).model_dump()
        raw["policies"] = {"on_absent_from_data": "skip"}
        if stats.get("time_reduction") == "per_year":
            # a per-year product has years and no windows
            del raw["stats"]["windows"]
        raw["stats"].update(include_n_members=True, **stats)
        raw["output"]["write_leaves"] = True
        raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": 1}}
        if route == "one":
            return run_pipeline(MonteCarloPipelineConfig.model_validate(raw)), out
        run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="aggregate")
        raw["output"].update(stem="again", leaves_stem="statistics")
        cfg = MonteCarloPipelineConfig.model_validate(raw)
        return run_pipeline(cfg, stage="reduce"), out

    @classmethod
    def _shares(cls, tmp_path, weights, keys, edits=(), **stats) -> dict:
        """The mean's share and members, by ``keys``, from both routes,
        which have to agree to the bit."""
        one, _ = cls._run(tmp_path, weights, edits, "one", **stats)
        two, _ = cls._run(tmp_path, weights, edits, "two", **stats)
        pd.testing.assert_frame_equal(one.stats, two.stats, check_exact=True)
        rows = one.stats[one.stats["statistic"] == "mean"]
        return {
            tuple(row[k] for k in keys): (row[SHARE_COLUMN], row["n_members"])
            for _, row in rows.iterrows()
        }

    def test_a_model_at_weight_zero_is_behind_nothing(self, tmp_path, weights_dir):
        """z2 lacks u2, and z2 weighs nothing."""
        table = tmp_path / "model_weights.tsv"
        table.write_text("model\tweight\nz0\t0.6\nz1\t0.4\nz2\t0.0\n")
        got = self._shares(
            tmp_path,
            weights_dir,
            ["target_id", "window"],
            [("*/z2/damages.parquet", _lacking("u2"))],
            model_weights=str(table),
            model_weight_level="zeppelin",
            quantile_method="inverted_cdf",
            summation="exact",
        )
        assert got == {
            (t, w): (1.0, 4) for t in ("T1", "T2") for w in ("2050-2051", "2080-2081")
        }

    def test_a_member_that_covers_a_window_in_part_is_left_out_of_it(
        self, tmp_path, weights_dir
    ):
        """Neither unit has a value in 2050 in k0/z0, so k0/z0 covers the
        first window in part at each target and is left out of it, where
        0.8.1 took its mean over 2051 alone. It covers the second window
        whole."""
        got = self._shares(
            tmp_path,
            weights_dir,
            ["target_id", "window"],
            [
                ("k0/z0/damages.parquet", _without("u1", 2050)),
                ("k0/z0/damages.parquet", _without("u2", 2050)),
            ],
        )
        assert got == {
            **{(t, "2050-2051"): (1.0, 5) for t in ("T1", "T2")},
            **{(t, "2080-2081"): (1.0, 6) for t in ("T1", "T2")},
        }

    def test_a_year_outside_every_window_counts_for_nothing(
        self, tmp_path, weights_dir
    ):
        got = self._shares(
            tmp_path,
            weights_dir,
            ["target_id", "window"],
            [("k0/z0/damages.parquet", _without("u2", 2080))],
            windows=[[2050, 2051]],
        )
        assert got == {("T1", "2050-2051"): (1.0, 6), ("T2", "2050-2051"): (1.0, 6)}

    def test_a_partial_year_counts_in_its_own_window_only(self, tmp_path, weights_dir):
        """T1 rests on part of itself in 2080 in k0/z0, and has a value
        in both years. T2, all of whose basis is u2, has no value then,
        so k0/z0 covers its second window in part and is left out of it,
        where 0.8.1 took 2081's value as the mean."""
        share = _t1_share(weights_dir)
        got = self._shares(
            tmp_path,
            weights_dir,
            ["target_id", "window"],
            [("k0/z0/damages.parquet", _without("u2", 2080))],
        )
        assert got == {
            ("T1", "2050-2051"): (1.0, 6),
            ("T1", "2080-2081"): (share, 6),
            ("T2", "2050-2051"): (1.0, 6),
            ("T2", "2080-2081"): (1.0, 5),
        }

    def test_a_leaf_in_another_kept_level_counts_for_nothing(
        self, tmp_path, weights_dir
    ):
        """k1 lacks u2, and kumquat is kept, so T1 under k0 is whole."""
        share = _t1_share(weights_dir)
        got = self._shares(
            tmp_path,
            weights_dir,
            ["target_id", "kumquat", "window"],
            [("k1/*/damages.parquet", _lacking("u2"))],
            sample_dims=["zeppelin"],
            model_dims=["zeppelin"],
        )
        windows = ("2050-2051", "2080-2081")
        assert got == {
            **{("T1", "k0", w): (1.0, 3) for w in windows},
            **{("T1", "k1", w): (share, 3) for w in windows},
            **{("T2", "k0", w): (1.0, 3) for w in windows},
        }

    def test_a_statistic_no_member_is_behind_has_no_share(self, tmp_path, weights_dir):
        """u2 has no value anywhere, so T2 has none and T1 rests on its
        u1 share everywhere."""
        share = _t1_share(weights_dir)
        got = self._shares(
            tmp_path,
            weights_dir,
            ["target_id", "window"],
            [("*/*/damages.parquet", _without("u2"))],
        )
        windows = ("2050-2051", "2080-2081")
        assert {k: v for k, v in got.items() if k[0] == "T1"} == {
            ("T1", w): (share, 6) for w in windows
        }
        for w in windows:
            no_share, members = got["T2", w]
            assert np.isnan(no_share) and members == 0

    @pytest.mark.parametrize(
        "reduction",
        [
            {"time_reduction": "pooled"},
            {"time_reduction": "per_year", "years": [2080, 2081]},
        ],
        ids=["pooled", "per_year"],
    )
    def test_without_window_means_the_rows_behind_a_statistic_count(
        self, tmp_path, weights_dir, reduction
    ):
        """The case of a partial year, with the years pooled or kept."""
        share = _t1_share(weights_dir)
        per_year = reduction["time_reduction"] == "per_year"
        got = self._shares(
            tmp_path,
            weights_dir,
            ["target_id", "year" if per_year else "window"],
            [("k0/z0/damages.parquet", _without("u2", 2080))],
            **reduction,
        )
        shares = {k: v[0] for k, v in got.items()}
        if per_year:
            assert shares == {
                ("T1", 2080): share,
                ("T1", 2081): 1.0,
                ("T2", 2080): 1.0,
                ("T2", 2081): 1.0,
            }
        else:
            assert shares == {
                ("T1", "2050-2051"): 1.0,
                ("T1", "2080-2081"): share,
                ("T2", "2050-2051"): 1.0,
                ("T2", "2080-2081"): 1.0,
            }

    @pytest.mark.usefixtures("one_target_a_group")
    def test_a_member_at_no_warming_level_counts_for_nothing(
        self, tmp_path, weights_dir
    ):
        """m1 under r85 is at no level in either period, and lacks u2."""
        tree, gmst, out = tmp_path / "tree", tmp_path / "gmst.csv", tmp_path / "out"
        _build_gwl_tree(tree)
        _write_gmst(gmst)
        for batch in _GWL_LEVELS["batch"]:
            _edit(tree, f"{batch}/r85/m1/damages.parquet", _lacking("u2"))
        raw = _pipeline_cfg(weights_dir, tree, out, levels=_GWL_LEVELS).model_dump()
        del raw["stats"]["windows"]
        raw["policies"] = {"on_absent_from_data": "skip"}
        raw["stats"].update(
            sample_dims=["batch", "rcp", "gcm"],
            model_dims=["gcm"],
            quantiles=[0.5],
            warming_levels={
                "gmst": str(gmst),
                "member": ["gcm", "rcp"],
                "reference_period": [1986, 2005],
                "offset": 0.5,
                "half_width": 0.25,
                "smoothing": "unknown",
                "join": "declared",
                "periods": [
                    {
                        "gmst_span": [2040, 2043],
                        "impact_span": [2040, 2042],
                        "levels": [1.5, 2.0, 3.0, 4.0],
                    },
                    {
                        "gmst_span": [2080, 2083],
                        "impact_span": [2080, 2083],
                        "levels": [1.5, 2.0, 3.0, 4.0],
                    },
                ],
            },
        )
        raw["output"]["write_leaves"] = True
        raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": 1}}
        stats = run_pipeline(MonteCarloPipelineConfig.model_validate(raw)).stats
        assert set(stats[SHARE_COLUMN]) == {1.0}


class TestTheRecordOfShares:
    """The run's manifest takes its partial targets from the statistics'
    shares, and a leaf keeps no share."""

    def test_the_run_lists_what_its_statistics_rest_on(self, tmp_path, weights_dir):
        """A partial year outside every window is in no statistic, and in
        no leaf's record. It went red with the run listing T1 and T2."""
        _, out = TestSharePerStatistic._run(
            tmp_path,
            weights_dir,
            [("k0/z0/damages.parquet", _without("u2", 2080))],
            windows=[[2050, 2051]],
        )
        manifest = json.loads((out / "statistics.manifest.json").read_text())
        assert manifest["target_coverage"]["partial"] == {
            "count": 0,
            "smallest": None,
            "targets": [],
        }
        leaves = {
            tuple(e["leaf"]): e["target_coverage"]
            for e in _leaves_manifest(out)["leaves"]
        }
        # T2 has its basis in every year but 2080
        assert leaves["k0", "z0"] == {
            "left_out": {"no weight": [], "no data": []},
            "n_without_basis": 0,
        }

    def test_a_target_no_statistic_rests_on_is_listed_with_none(
        self, tmp_path, weights_dir
    ):
        share = _t1_share(weights_dir)
        _, out = TestSharePerStatistic._run(
            tmp_path, weights_dir, [("*/*/damages.parquet", _without("u2"))]
        )
        manifest = json.loads((out / "statistics.manifest.json").read_text())
        assert manifest["target_coverage"]["partial"] == {
            "count": 2,
            "smallest": share,
            "targets": [["T1", share], ["T2", None]],
        }


class TestLeavesOfAnotherFormat:
    @pytest.mark.parametrize("version", [2, 3])
    def test_leaves_of_an_older_format_are_refused_by_the_reduce(
        self, tmp_path, weights_dir, monkeypatch, version
    ):
        """Format 2 holds no share and a ratio's format 3 neither sum. It
        went red with the reduce reading them, at format 3 when that was
        the format."""
        tree, out = tmp_path / "tree", tmp_path / "out"
        _build_tree(tree, _LEVELS)
        raw = _pipeline_cfg(weights_dir, tree, out, levels=_LEVELS).model_dump()
        raw["output"]["write_leaves"] = True
        with monkeypatch.context() as patch:
            patch.setattr(leaf_format, "FORMAT_VERSION", version)
            run_pipeline(
                MonteCarloPipelineConfig.model_validate(raw), stage="aggregate"
            )
        raw["output"].update(stem="again", leaves_stem="statistics")
        raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": 1}}
        with pytest.raises(
            ValueError, match=f"layout version {version}.*Write the leaves again"
        ):
            run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="reduce")
