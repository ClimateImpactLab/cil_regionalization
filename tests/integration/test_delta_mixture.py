"""The models of a delta run are mixed. Each model is a normal with the
central value of its leaf and the variance g V g' formed at the target,
and the statistics are the mean and the quantiles of the mixture by the
models' weights. The trees are those of the plan's tests, three models
weighted 0.2, 0.5 and 0.3."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr, ndtri

from cil_regionalization import gradients
from cil_regionalization.pipelines import delta
from cil_regionalization.pipelines.montecarlo import main as pipeline_main
from tests import under_disk
from tests.integration.test_delta_leaf import (
    SHARES,
    TARGETS,
    WINDOWS,
    by_hand,
    config,
    differences,
    edit,
    factor,
    no_people_in,
    read,
    stored,
)
from tests.integration.test_delta_plan import LEAF, UNITS, YEARS, _toml, build

netCDF4 = pytest.importorskip("netCDF4")

MODELS = {"m1": 0.2, "m2": 0.5, "m3": 0.3}
QUANTILES = [0.05, 0.5, 0.95]


def leaf_of(model: str) -> str:
    return f"rcp85/{model}/low/SSP3"


def normals(root: Path) -> dict:
    """Each model's mean and variance by target and window, from the
    files with numpy alone: the variance is g V g' of the gradient taken
    to the target."""
    matrix = read(stored(root), "vcv")
    out = {}
    for model in MODELS:
        values, gradients = by_hand(root, leaf_of(model))
        for key, value in values.items():
            g = gradients[key]
            out[model, key] = (value, float(g @ matrix @ g))
    return out


def inverted(weights, means, variances, q: float) -> float:
    """The quantile of a mixture of normals by bisection on its
    distribution function."""
    weights = np.asarray(weights) / np.sum(weights)
    sds = np.sqrt(variances)

    def below(x: float) -> float:
        return float(np.sum(weights * ndtr((x - np.asarray(means)) / sds)))

    lo = float(np.min(means - 12 * sds))
    hi = float(np.max(means + 12 * sds))
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if below(mid) < q else (lo, mid)
    return (lo + hi) / 2


def one_model_table(root: Path) -> None:
    """The table of a run of m2 alone, which takes its whole weight:
    the three-model table would leave m1 and m3 weighing in no model."""
    (root / "models.tsv").write_text("model\tweight\nm2\t0.5\n")


def statistics(result) -> dict:
    """The statistics a run wrote, by target, window and statistic."""
    frame = pd.read_parquet(result.stats_path)
    return {
        (row.target_id, row.window, row.statistic): row.value
        for row in frame.itertuples()
    }


class TestTheMixture:
    def test_the_mean_is_the_weighted_mean_of_the_models(self, tmp_path):
        result = delta.run_delta(config(build(tmp_path)), stage="all")
        ours = normals(tmp_path)
        said = statistics(result)
        for target in TARGETS:
            for label in WINDOWS:
                mean = sum(w * ours[m, (target, label)][0] for m, w in MODELS.items())
                assert said[target, label, "mean"] == pytest.approx(mean, rel=1e-12)

    def test_the_quantiles_are_those_of_the_mixture_inverted_apart(self, tmp_path):
        result = delta.run_delta(config(build(tmp_path)), stage="all")
        ours = normals(tmp_path)
        said = statistics(result)
        for target in TARGETS:
            for label in WINDOWS:
                means = [ours[m, (target, label)][0] for m in MODELS]
                variances = [ours[m, (target, label)][1] for m in MODELS]
                for q, name in zip(QUANTILES, ("q05", "q50", "q95")):
                    by_bisection = inverted(list(MODELS.values()), means, variances, q)
                    assert said[target, label, name] == pytest.approx(
                        by_bisection, rel=1e-8
                    )

    def test_one_model_gives_the_quantiles_of_its_normal(self, tmp_path):
        raw = build(tmp_path)
        raw["tree"]["expect"]["gcm"] = ["m2"]
        raw["stats"]["model_weight_names"] = {}
        one_model_table(tmp_path)
        result = delta.run_delta(config(raw), stage="all")
        ours = normals(tmp_path)
        said = statistics(result)
        for target in TARGETS:
            for label in WINDOWS:
                mean, variance = ours["m2", (target, label)]
                assert said[target, label, "mean"] == pytest.approx(mean, rel=1e-12)
                for q, name in zip(QUANTILES, ("q05", "q50", "q95")):
                    normal = mean + math.sqrt(variance) * ndtri(q)
                    assert said[target, label, name] == pytest.approx(normal, rel=1e-9)

    def test_the_variance_at_a_target_is_not_the_sum_of_its_regions(self, tmp_path):
        """T1 holds two regions whose gradients share coefficients, and
        the covariance has mass off its diagonal, so the variance of the
        sum has cross terms the sum of the variances lacks."""
        raw = build(tmp_path)
        raw["tree"]["expect"]["gcm"] = ["m2"]
        raw["stats"]["model_weight_names"] = {}
        one_model_table(tmp_path)
        result = delta.run_delta(config(raw), stage="all")
        said = statistics(result)
        matrix = read(stored(tmp_path), "vcv")
        _, gradient = differences(tmp_path, leaf_of("m2"))
        valued = gradient * factor(tmp_path)[None]
        key = ("T1", "2025")
        year = YEARS.index(2025)
        of_regions = sum(
            share**2
            * float(
                valued[:, year, UNITS.index(u)]
                @ matrix
                @ valued[:, year, UNITS.index(u)]
            )
            for (t, u), share in SHARES.items()
            if t == "T1"
        )
        _, at_target = normals(tmp_path)["m2", key]
        spread = (said[(*key, "q95")] - said[(*key, "q05")]) / (
            ndtri(0.95) - ndtri(0.05)
        )
        assert spread**2 == pytest.approx(at_target, rel=1e-9)
        assert abs(at_target - of_regions) > 1e-2 * at_target

    def test_a_statistic_has_its_models_and_its_share(self, tmp_path):
        result = delta.run_delta(config(build(tmp_path)), stage="all")
        frame = pd.read_parquet(result.stats_path)
        assert list(frame.columns) == [
            "target_id",
            "rcp",
            "iam",
            "ssp",
            "window",
            "statistic",
            "value",
            "n_models",
            "weight_share",
        ]
        assert len(frame) == len(TARGETS) * len(WINDOWS) * 4
        assert set(frame["statistic"]) == {"mean", "q05", "q50", "q95"}
        assert (frame["n_models"] == 3).all() and (frame["weight_share"] == 1.0).all()
        assert set(zip(frame["rcp"], frame["iam"], frame["ssp"])) == {
            ("rcp85", "low", "SSP3")
        }

    def test_the_mean_is_left_out_where_the_config_says_so(self, tmp_path):
        raw = build(tmp_path)
        raw["stats"]["include_mean"] = False
        result = delta.run_delta(config(raw), stage="all")
        assert set(pd.read_parquet(result.stats_path)["statistic"]) == {
            "q05",
            "q50",
            "q95",
        }

    def test_a_weight_is_taken_by_the_row_declared_for_the_model(self, tmp_path):
        """m3's row is model_three. With the rows of m1 and m3 exchanged
        in the table the mean is another."""
        raw = build(tmp_path)
        first = statistics(delta.run_delta(config(raw), stage="all"))
        (tmp_path / "models.tsv").write_text(
            "model\tweight\nm1\t0.3\nm2\t0.5\nmodel_three\t0.2\n"
        )
        raw["output"]["dir"] = str(tmp_path / "exchanged")
        second = statistics(delta.run_delta(config(raw), stage="all"))
        ours = normals(tmp_path)
        key = ("T1", "2025")
        exchanged = {"m1": 0.3, "m2": 0.5, "m3": 0.2}
        mean = sum(w * ours[m, key][0] for m, w in exchanged.items())
        assert second[(*key, "mean")] == pytest.approx(mean, rel=1e-12)
        assert first[(*key, "mean")] != pytest.approx(mean, rel=1e-6)

    def test_weights_that_do_not_sum_to_one_are_rescaled(self, tmp_path):
        raw = build(tmp_path)
        (tmp_path / "models.tsv").write_text(
            "model\tweight\nm1\t2\nm2\t5\nmodel_three\t3\n"
        )
        said = statistics(delta.run_delta(config(raw), stage="all"))
        ours = normals(tmp_path)
        key = ("T2", "2020-2022")
        mean = sum(w * ours[m, key][0] for m, w in MODELS.items())
        assert said[(*key, "mean")] == pytest.approx(mean, rel=1e-12)

    def test_the_two_stages_give_what_the_whole_run_gives(self, tmp_path):
        raw = build(tmp_path)
        whole = delta.run_delta(config(raw), stage="all")
        raw["output"]["dir"] = str(tmp_path / "staged")
        delta.run_delta(config(raw), stage="aggregate")
        staged = delta.run_delta(config(raw), stage="reduce")
        assert staged.stats_path.read_bytes() == whole.stats_path.read_bytes()

    def test_rows_solved_in_pieces_are_the_rows_solved_at_once(
        self, tmp_path, monkeypatch
    ):
        raw = build(tmp_path)
        at_once = delta.run_delta(config(raw), stage="all")
        monkeypatch.setattr(delta, "_ROWS_AT_ONCE", 4)
        raw["output"]["dir"] = str(tmp_path / "pieces")
        in_pieces = delta.run_delta(config(raw), stage="all")
        assert in_pieces.stats_path.read_bytes() == at_once.stats_path.read_bytes()

    def test_a_target_left_out_of_the_leaves_has_no_statistic(self, tmp_path):
        raw = build(tmp_path)
        no_people_in(tmp_path, "u2")
        frame = pd.read_parquet(delta.run_delta(config(raw), stage="all").stats_path)
        assert set(frame["target_id"]) == {"T1"}


def staged(raw: dict) -> None:
    delta.run_delta(config(raw), stage="aggregate")


def refused(raw: dict, stage: str = "reduce") -> str:
    with pytest.raises(delta.DeltaRefused) as caught:
        delta.run_delta(config(raw), stage=stage)
    return str(caught.value)


def leaves_manifest(root: Path) -> Path:
    return root / "out" / "leaves" / "delta.leaves.manifest.json"


class TestTheReduceRefuses:
    def test_a_folder_with_no_leaves(self, tmp_path):
        reason = refused(build(tmp_path))
        assert "has no leaves manifest" in reason and "--stage aggregate" in reason

    def test_the_leaves_of_a_run_that_was_refused(self, tmp_path):
        raw = build(tmp_path)
        edit(stored(tmp_path), "rebased", (YEARS.index(2021), 1), lambda v: v * 1.01)
        with pytest.raises(delta.DeltaRefused):
            staged(raw)
        reason = refused(raw)
        assert "was refused at leaf rcp85/m2/low/SSP3" in reason
        assert not (tmp_path / "out" / "delta.parquet").exists()

    def test_a_leaf_whose_bytes_are_not_the_manifest_s(self, tmp_path):
        raw = build(tmp_path)
        staged(raw)
        path = (
            tmp_path
            / "out"
            / "leaves"
            / "delta"
            / "rcp85"
            / "m2"
            / "low"
            / "SSP3.parquet"
        )
        table = delta.read_delta_leaf(path)
        delta._write_leaf(path, table.frame, table.gradient * 2, table.record)
        reason = refused(raw)
        assert (
            f"leaf {LEAF}" in reason
            and "is not the file the leaves manifest records" in reason
        )

    def test_a_leaf_that_is_gone(self, tmp_path):
        raw = build(tmp_path)
        staged(raw)
        (
            tmp_path
            / "out"
            / "leaves"
            / "delta"
            / "rcp85"
            / "m2"
            / "low"
            / "SSP3.parquet"
        ).unlink()
        assert f"leaf {LEAF}" in refused(raw)

    def test_a_leaf_the_manifest_does_not_record(self, tmp_path):
        raw = build(tmp_path)
        staged(raw)
        said = json.loads(leaves_manifest(tmp_path).read_text())
        said["leaves"] = [e for e in said["leaves"] if e["leaf"] != LEAF.split("/")]
        leaves_manifest(tmp_path).write_text(json.dumps(said))
        assert f"leaf {LEAF} is not in the leaves manifest" in refused(raw)

    def test_a_covariance_whose_bytes_are_not_the_manifest_s(self, tmp_path):
        raw = build(tmp_path)
        staged(raw)
        said = json.loads(leaves_manifest(tmp_path).read_text())
        path = tmp_path / "out" / "leaves" / said["covariances"][0]["file"]
        delta._write_covariance(
            path, delta.read_covariance(path) * 2, said["covariances"][0]["sha256"]
        )
        assert "is not the file the leaves manifest records" in refused(raw)

    @pytest.mark.parametrize(
        "change, key",
        [
            (
                lambda raw: raw["stats"].__setitem__("windows", [[2020, 2022]]),
                "windows",
            ),
            (lambda raw: raw["step"].pop(), "steps"),
            (
                lambda raw: raw["targets"].__setitem__("no_people_by", "weights"),
                "targets",
            ),
            (lambda raw: raw["data"].__setitem__("units", "kWh"), "data"),
            (
                lambda raw: raw["tree"]["expect"].__setitem__("gcm", ["m1", "m2"]),
                "expect",
            ),
        ],
    )
    def test_leaves_another_config_wrote(self, tmp_path, change, key):
        raw = build(tmp_path)
        staged(raw)
        change(raw)
        if key == "expect":
            raw["stats"]["model_weight_names"] = {}
        reason = refused(raw)
        assert f"differ in {key!r}" in reason
        assert "Aggregate again under another output.stem" in reason

    def test_what_the_reduce_alone_reads_may_change(self, tmp_path):
        """The quantiles and the models' weights are the reduce's own."""
        raw = build(tmp_path)
        staged(raw)
        raw["stats"]["quantiles"] = [0.17, 0.83]
        (tmp_path / "models.tsv").write_text(
            "model\tweight\nm1\t1\nm2\t1\nmodel_three\t1\n"
        )
        frame = pd.read_parquet(delta.run_delta(config(raw), stage="reduce").stats_path)
        assert set(frame["statistic"]) == {"mean", "q17", "q83"}

    def test_models_of_one_scenario_that_keep_different_targets(self, tmp_path):
        raw = build(tmp_path)
        staged(raw)
        path = (
            tmp_path
            / "out"
            / "leaves"
            / "delta"
            / "rcp85"
            / "m2"
            / "low"
            / "SSP3.parquet"
        )
        table = delta.read_delta_leaf(path)
        keep = (table.frame["target_id"] == "T1").to_numpy()
        delta._write_leaf(path, table.frame[keep], table.gradient[keep], table.record)
        said = json.loads(leaves_manifest(tmp_path).read_text())
        (entry,) = (e for e in said["leaves"] if e["leaf"] == LEAF.split("/"))
        entry.update(delta.file_record(path, path.parents[4]))
        leaves_manifest(tmp_path).write_text(json.dumps(said))
        reason = refused(raw)
        assert "rcp85/low/SSP3" in reason and "m2" in reason
        assert "do not keep the same targets and windows" in reason

    def test_models_of_one_scenario_with_different_shares(self, tmp_path):
        raw = build(tmp_path)
        staged(raw)
        path = (
            tmp_path
            / "out"
            / "leaves"
            / "delta"
            / "rcp85"
            / "m3"
            / "low"
            / "SSP3.parquet"
        )
        table = delta.read_delta_leaf(path)
        delta._write_leaf(
            path, table.frame.assign(weight_share=0.5), table.gradient, table.record
        )
        said = json.loads(leaves_manifest(tmp_path).read_text())
        (entry,) = (e for e in said["leaves"] if e["leaf"][1] == "m3")
        entry.update(delta.file_record(path, path.parents[4]))
        leaves_manifest(tmp_path).write_text(json.dumps(said))
        reason = refused(raw)
        assert "m3 keeps 6 rows and m1 keeps 6, or other ones" in reason

    def test_a_manifest_that_is_not_a_delta_run_s(self, tmp_path):
        raw = build(tmp_path)
        staged(raw)
        said = json.loads(leaves_manifest(tmp_path).read_text())
        leaves_manifest(tmp_path).write_text(json.dumps({**said, "kind": "leaves"}))
        assert "is not the leaves manifest of a delta run of format 1 or 2." in refused(
            raw
        )

    @pytest.mark.parametrize(
        "rows, said",
        [
            ("m1\t-0.2\nm2\t0.5\nmodel_three\t0.3\n", "models.tsv"),
            ("m1\t0\nm2\t0\nmodel_three\t0\n", "models.tsv"),
            # a row with weight that none of the three takes
            (
                "m1\t0.2\nm2\t0.5\nmodel_three\t0.2\nm4\t0.1\n",
                "taken by no member: 'm4' with weight 0.1.",
            ),
        ],
    )
    def test_weights_that_cannot_mix(self, tmp_path, rows, said):
        raw = build(tmp_path)
        staged(raw)
        (tmp_path / "models.tsv").write_text("model\tweight\n" + rows)
        reason = refused(raw)
        assert reason.startswith("the model weights at ") and said in reason
        assert not (tmp_path / "out" / "delta.parquet").exists()

    def test_a_row_of_weight_zero_no_model_takes_passes_and_is_recorded(self, tmp_path):
        """As agriculture's table holds access1-0* at 0.0 for a model its
        tree lacks."""
        raw = build(tmp_path)
        (tmp_path / "models.tsv").write_text(
            "model\tweight\nm1\t0.2\nm2\t0.5\nmodel_three\t0.3\nm4\t0\n"
        )
        delta.run_delta(config(raw), stage="all")
        said = json.loads((tmp_path / "out" / "delta.manifest.json").read_text())
        assert said["model_weights"]["unmatched_rows"] == {"m4": 0.0}

    def test_a_variance_below_zero(self, tmp_path):
        """A covariance that is not one: its quadratic form is negative
        for some gradients."""
        raw = build(tmp_path)
        matrix = -np.eye(4, dtype="float32")
        for path in (tmp_path / "gradient").rglob("*.nc4"):
            with netCDF4.Dataset(path, "a") as ds:
                held = np.asarray(ds.variables["rebased_bcde"][:], dtype="float64")
                ds.variables["vcv"][:] = matrix
                ds.variables["rebased"][:] = np.einsum(
                    "cyr,cd,dyr->yr", held, matrix, held
                )
        reason = refused(raw, stage="all")
        assert "leaf rcp85/m1/low/SSP3" in reason and "target ('T1',)" in reason
        assert "is below zero by more than the threshold of" in reason
        assert "that is 1e-06 of |g| |V| |g| = " in reason

    def test_statistics_already_written_under_the_stem(self, tmp_path):
        raw = build(tmp_path)
        delta.run_delta(config(raw), stage="all")
        reason = refused(raw)
        assert "already holds the statistics of a run" in reason


def raised_in(monkeypatch, where: dict) -> None:
    """The variances of a run as the one function forms them, with the
    rows of ``where`` given as raised to zero. ``where`` holds, for each
    model in the order they are mixed, the rows."""
    form = gradients.variances_at_targets
    calls = iter(where.values())

    def formed(gradient, covariance):
        variances, raised = form(gradient, covariance)
        variances, raised = variances.copy(), raised.copy()
        rows = next(calls)
        variances[rows], raised[rows] = 0.0, True
        return variances, raised

    monkeypatch.setattr(gradients, "variances_at_targets", formed)


# the rows of a leaf are T1 and then T2, each over the three windows
RAISED = {"m1": [0, 3], "m2": [3], "m3": [3, 5]}
SCENARIO = {"rcp": "rcp85", "iam": "low", "ssp": "SSP3"}


class TestAVarianceOfRounding:
    """A variance raised to zero is counted where it is, by target and
    window, and a target with none left in any model is named."""

    def test_the_reduce_forms_its_variances_by_the_one_function(
        self, tmp_path, monkeypatch
    ):
        raw = build(tmp_path)
        form, asked = gradients.variances_at_targets, []

        def recorded(gradient, covariance):
            asked.append(gradient.shape)
            variances, raised = form(gradient, covariance)
            return variances * 4.0, raised

        monkeypatch.setattr(gradients, "variances_at_targets", recorded)
        got = statistics(delta.run_delta(config(raw), stage="all"))
        ours = normals(tmp_path)
        assert asked == [(6, 4)] * 3
        key = ("T1", "2020-2022")
        means = [ours[m, key][0] for m in MODELS]
        variances = [4.0 * ours[m, key][1] for m in MODELS]
        assert got[(*key, "q95")] == pytest.approx(
            inverted(list(MODELS.values()), means, variances, 0.95), rel=1e-9
        )

    def test_the_manifest_says_which_targets_and_in_which_models(
        self, tmp_path, monkeypatch
    ):
        raw = build(tmp_path)
        raised_in(monkeypatch, RAISED)
        delta.run_delta(config(raw), stage="all")
        said = json.loads((tmp_path / "out" / "delta.manifest.json").read_text())
        assert said["negative_variance_tolerance"] == 1e-6
        assert said["variances_raised_to_zero"] == {
            "count": 5,
            "targets": [
                {
                    "scenario": SCENARIO,
                    "target": ["T1"],
                    "window": "2020-2022",
                    "models": ["m1"],
                },
                {
                    "scenario": SCENARIO,
                    "target": ["T2"],
                    "window": "2020-2022",
                    "models": ["m1", "m2", "m3"],
                },
                {
                    "scenario": SCENARIO,
                    "target": ["T2"],
                    "window": "2025",
                    "models": ["m3"],
                },
            ],
            "in_every_model": [
                {"scenario": SCENARIO, "target": ["T2"], "window": "2020-2022"}
            ],
        }

    def test_a_target_raised_in_every_model_keeps_the_spread_of_its_models(
        self, tmp_path, monkeypatch
    ):
        """Its quantiles are those of the models' central values alone,
        which are not one number. The 5th and the 95th are checked, as
        no sum of these weights is 0.05 or 0.95."""
        raw = build(tmp_path)
        raised_in(monkeypatch, RAISED)
        got = statistics(delta.run_delta(config(raw), stage="all"))
        ours = normals(tmp_path)
        key = ("T2", "2020-2022")
        means = [ours[m, key][0] for m in MODELS]
        assert got[(*key, "q05")] == pytest.approx(min(means), rel=1e-12)
        assert got[(*key, "q95")] == pytest.approx(max(means), rel=1e-12)
        assert min(means) < max(means)

    def test_nothing_raised_is_said_as_nothing(self, tmp_path):
        raw = build(tmp_path)
        delta.run_delta(config(raw), stage="all")
        said = json.loads((tmp_path / "out" / "delta.manifest.json").read_text())
        assert said["variances_raised_to_zero"] == {
            "count": 0,
            "targets": [],
            "in_every_model": [],
        }

    def test_the_run_prints_the_threshold_and_the_targets(
        self, tmp_path, capsys, monkeypatch
    ):
        config_path = _toml(build(tmp_path), tmp_path / "delta.toml")
        raised_in(monkeypatch, RAISED)
        assert pipeline_main([str(config_path)]) == 0
        out = capsys.readouterr().out
        assert (
            "Variances below zero by a rounding, given as zero: 5, in 3 targets "
            "and windows. One further below zero than 1e-06 of |g| |V| |g| is "
            "refused.\n" in out
        )
        assert (
            "In 1 of those targets and windows the variance is zero in every "
            "model, so the quantiles there are those of the models' central "
            "values alone (first: ('T2',) in 2020-2022 of rcp85/low/SSP3). The "
            "manifest lists them.\n" in out
        )

    def test_a_run_that_raised_nothing_prints_no_such_line(self, tmp_path, capsys):
        config_path = _toml(build(tmp_path), tmp_path / "delta.toml")
        assert pipeline_main([str(config_path)]) == 0
        assert "below zero" not in capsys.readouterr().out


class TestTheManifest:
    def test_it_says_what_was_mixed(self, tmp_path):
        raw = build(tmp_path)
        result = delta.run_delta(config(raw), stage="all")
        said = json.loads((tmp_path / "out" / "delta.manifest.json").read_text())
        assert said["kind"] == "delta statistics" and said["complete"] is True
        assert said["statistics"] == delta.file_record(
            result.stats_path, tmp_path / "out"
        )
        assert said["leaves_manifest"] == {
            **delta.file_record(leaves_manifest(tmp_path), tmp_path / "out"),
            "content_sha256": delta.leaf_format.content_sha256(
                json.loads(leaves_manifest(tmp_path).read_text())
            ),
        }
        assert said["mixed"] == {"level": "gcm", "members": ["m1", "m2", "m3"]}
        assert said["groups"] == [
            {"rcp": "rcp85", "iam": "low", "ssp": "SSP3", "n_models": 3, "rows": 6}
        ]
        assert said["model_weights"]["path"] == under_disk(
            raw["stats"]["model_weights"]
        )
        # as a Monte Carlo manifest records them: each member's row,
        # weight and leaves mixed, and every row no member took
        assert said["model_weights"]["members"] == {
            "m1": {"row": "m1", "weight": 0.2, "n_leaves": 1},
            "m2": {"row": "m2", "weight": 0.5, "n_leaves": 1},
            "m3": {"row": "model_three", "weight": 0.3, "n_leaves": 1},
        }
        assert said["model_weights"]["unmatched_rows"] == {}
        assert said["model_weights"]["table_names"] == {"m3": "model_three"}
        assert said["model_weights"]["table_names_unused"] == {}
        assert said["model_weights"]["rescaled"] == (
            "to sum to one over the models mixed in each target and window"
        )
        assert said["quantiles"] == QUANTILES and said["include_mean"] is True
        assert said["variance"] == "g V g' of the gradient at the target"


class TestTheCommandLine:
    def test_the_whole_run_writes_leaves_and_statistics(self, tmp_path, capsys):
        config_path = _toml(build(tmp_path), tmp_path / "delta.toml")
        assert pipeline_main([str(config_path)]) == 0
        out = capsys.readouterr().out
        assert "3 leaves aggregated" in out and "statistics at" in out
        assert (tmp_path / "out" / "delta.parquet").exists()

    def test_the_reduce_stage_reads_leaves_written_before(self, tmp_path, capsys):
        config_path = _toml(build(tmp_path), tmp_path / "delta.toml")
        assert pipeline_main([str(config_path), "--stage", "aggregate"]) == 0
        assert not (tmp_path / "out" / "delta.parquet").exists()
        assert pipeline_main([str(config_path), "--stage", "reduce"]) == 0
        assert (tmp_path / "out" / "delta.parquet").exists()

    def test_a_refused_reduce_exits_1(self, tmp_path, capsys):
        config_path = _toml(build(tmp_path), tmp_path / "delta.toml")
        assert pipeline_main([str(config_path), "--stage", "reduce"]) == 1
        assert "refused: " in capsys.readouterr().out
