"""The fuels of two delta runs are summed. Model by model the central
values add and the variances add, which holds where the two fuels'
coefficients have no covariance between them, and the config has to
declare that and name where it comes from. The two runs are the trees of
the plan's tests, the second with other values and another covariance."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtri

from cil_regionalization.pipelines import delta
from cil_regionalization.pipelines.montecarlo import main as pipeline_main
from tests.integration.test_delta_leaf import TARGETS, WINDOWS, config, no_people_in
from tests.integration.test_delta_mixture import (
    MODELS,
    QUANTILES,
    SCENARIO,
    inverted,
    normals,
    raised_in,
)
from tests.integration.test_delta_plan import (
    FILENAME,
    LEVELS,
    SUBTRACT,
    _toml,
    build,
    covariance,
    write_central,
    write_gradient,
)
from tests import ROOTS, under_disk

netCDF4 = pytest.importorskip("netCDF4")

SOURCE = "the estimation extracts the two fuels with one covariance whose cross block is zero"


def made(folder: Path) -> Path:
    folder.mkdir(parents=True)
    return folder


def second_fuel(root: Path, weights: dict) -> dict:
    """The trees of `build` with other values and twice the covariance,
    over the weights of the first run."""
    raw = build(root)
    for i, values in enumerate(itertools.product(*LEVELS.values())):
        matrix = 2 * covariance()
        write_gradient(
            root.joinpath("gradient", *values, FILENAME), 500 + 10 * i, matrix=matrix
        )
        write_gradient(
            root.joinpath("gradient", *values, SUBTRACT), 501 + 10 * i, matrix=matrix
        )
        write_central(root.joinpath("central", *values, FILENAME), 502 + 10 * i)
        write_central(root.joinpath("central", *values, SUBTRACT), 503 + 10 * i)
    raw["weights"] = weights
    return raw


def two_runs(root: Path) -> tuple[dict, dict, dict]:
    """Two runs aggregated, and the config of their total."""
    one = build(made(root / "one"))
    other = second_fuel(made(root / "other"), one["weights"])
    for raw in (one, other):
        delta.run_delta(config(raw), stage="aggregate")
    total = {
        "roots": ROOTS,
        "total": {
            "runs": [
                str(root / "one" / "out" / "leaves" / "delta.leaves.manifest.json"),
                str(root / "other" / "out" / "leaves" / "delta.leaves.manifest.json"),
            ],
            "cross_covariance": "zero",
            "cross_covariance_source": SOURCE,
        },
        "stats": {
            "include_mean": True,
            "quantiles": QUANTILES,
            "model_weights": one["stats"]["model_weights"],
            "model_weight_level": "gcm",
            "model_weight_names": {"m3": "model_three"},
        },
        "output": {"dir": str(root / "total"), "stem": "fuels"},
    }
    return one, other, total


def summed(root: Path) -> dict:
    """Each model's mean and variance in the total, by target and
    window: the two runs' means added and their variances added."""
    one, other = normals(root / "one"), normals(root / "other")
    return {
        key: (one[key][0] + other[key][0], one[key][1] + other[key][1]) for key in one
    }


def total_config(raw: dict) -> delta.DeltaTotalConfig:
    return delta.DeltaTotalConfig.model_validate(raw)


def statistics(path: Path) -> dict:
    frame = pd.read_parquet(path)
    return {(r.target_id, r.window, r.statistic): r.value for r in frame.itertuples()}


class TestTheTotal:
    def test_the_mean_is_the_weighted_mean_of_the_models_sums(self, tmp_path):
        _, _, total = two_runs(tmp_path)
        said = statistics(delta.run_total(total_config(total)).stats_path)
        ours = summed(tmp_path)
        for target in TARGETS:
            for label in WINDOWS:
                mean = sum(w * ours[m, (target, label)][0] for m, w in MODELS.items())
                assert said[target, label, "mean"] == pytest.approx(mean, rel=1e-12)

    def test_the_quantiles_are_those_of_normals_whose_variances_add(self, tmp_path):
        _, _, total = two_runs(tmp_path)
        said = statistics(delta.run_total(total_config(total)).stats_path)
        ours = summed(tmp_path)
        for target in TARGETS:
            for label in WINDOWS:
                means = [ours[m, (target, label)][0] for m in MODELS]
                variances = [ours[m, (target, label)][1] for m in MODELS]
                for q, name in zip(QUANTILES, ("q05", "q50", "q95")):
                    by_bisection = inverted(list(MODELS.values()), means, variances, q)
                    assert said[target, label, name] == pytest.approx(
                        by_bisection, rel=1e-8
                    )

    def test_one_model_s_total_is_one_normal(self, tmp_path):
        """And its spread is the root of the two variances' sum, which
        is under the sum of the two spreads."""
        one = build(made(tmp_path / "one"))
        other = second_fuel(made(tmp_path / "other"), one["weights"])
        for raw in (one, other):
            raw["tree"]["expect"]["gcm"] = ["m2"]
            raw["stats"]["model_weight_names"] = {}
            # the table of its one model, which takes its whole weight
            Path(raw["stats"]["model_weights"]).write_text("model\tweight\nm2\t0.5\n")
            delta.run_delta(config(raw), stage="aggregate")
        total = {
            "roots": ROOTS,
            "total": {
                "runs": [
                    str(
                        tmp_path
                        / name
                        / "out"
                        / "leaves"
                        / "delta.leaves.manifest.json"
                    )
                    for name in ("one", "other")
                ],
                "cross_covariance": "zero",
                "cross_covariance_source": SOURCE,
            },
            "stats": {
                "include_mean": True,
                "quantiles": QUANTILES,
                "model_weights": one["stats"]["model_weights"],
                "model_weight_level": "gcm",
            },
            "output": {"dir": str(tmp_path / "total"), "stem": "fuels"},
        }
        said = statistics(delta.run_total(total_config(total)).stats_path)
        first, second = normals(tmp_path / "one"), normals(tmp_path / "other")
        key = ("T1", "2025")
        mean = first["m2", key][0] + second["m2", key][0]
        variance = first["m2", key][1] + second["m2", key][1]
        for q, name in zip(QUANTILES, ("q05", "q50", "q95")):
            normal = mean + math.sqrt(variance) * ndtri(q)
            assert said[(*key, name)] == pytest.approx(normal, rel=1e-9)
        spread = said[(*key, "q95")] - said[(*key, "q05")]
        of_each = (ndtri(0.95) - ndtri(0.05)) * (
            math.sqrt(first["m2", key][1]) + math.sqrt(second["m2", key][1])
        )
        assert spread < 0.9 * of_each

    def test_a_statistic_has_its_models_and_its_share(self, tmp_path):
        _, _, total = two_runs(tmp_path)
        frame = pd.read_parquet(delta.run_total(total_config(total)).stats_path)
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
        assert (frame["n_models"] == 3).all() and (frame["weight_share"] == 1.0).all()

    def test_the_order_of_the_runs_does_not_matter(self, tmp_path):
        _, _, total = two_runs(tmp_path)
        one_way = delta.run_total(total_config(total)).stats_path.read_bytes()
        total["total"]["runs"].reverse()
        total["output"]["dir"] = str(tmp_path / "reversed")
        assert delta.run_total(total_config(total)).stats_path.read_bytes() == one_way


def refused(raw: dict) -> str:
    with pytest.raises(delta.DeltaRefused) as caught:
        delta.run_total(total_config(raw))
    return str(caught.value)


def aggregated_again(raw: dict, change) -> None:
    """The run of ``raw`` aggregated again under ``change``, over the
    leaves it wrote before."""
    out = Path(raw["output"]["dir"])
    for path in sorted(out.rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    change(raw)
    delta.run_delta(config(raw), stage="aggregate")


class TestTheDeclaration:
    @pytest.mark.parametrize(
        "change, match",
        [
            (
                lambda total: total.pop("cross_covariance"),
                r"total\.cross_covariance\s+Field required",
            ),
            (
                lambda total: total.__setitem__("cross_covariance", "0.3"),
                r"total\.cross_covariance\s+Input should be 'zero'",
            ),
            (
                lambda total: total.pop("cross_covariance_source"),
                r"total\.cross_covariance_source\s+Field required",
            ),
            (
                lambda total: total.__setitem__("cross_covariance_source", ""),
                r"total\.cross_covariance_source\s+String should have at least 1 character",
            ),
            (
                lambda total: total["runs"].pop(),
                r"total\.runs names 1 runs\. A total is over two\.",
            ),
            (
                lambda total: total["runs"].append(total["runs"][0]),
                r"total\.runs names 3 runs\. A total is over two\.",
            ),
        ],
    )
    def test_a_total_that_does_not_declare_what_it_rests_on_is_refused(
        self, tmp_path, change, match
    ):
        _, _, total = two_runs(tmp_path)
        change(total["total"])
        with pytest.raises(ValueError, match=match):
            total_config(total)

    def test_the_manifest_says_it_was_declared_and_not_read(self, tmp_path):
        _, _, total = two_runs(tmp_path)
        result = delta.run_total(total_config(total))
        said = json.loads((tmp_path / "total" / "fuels.manifest.json").read_text())
        assert said["kind"] == "delta total statistics" and said["complete"] is True
        assert said["cross_covariance"] == {
            "declared": "zero",
            "source": SOURCE,
            "read": False,
        }
        assert (
            said["sum"]
            == "model by model, the central values add and the variances add"
        )
        assert said["statistics"] == delta.file_record(
            result.stats_path, tmp_path / "total"
        )
        assert [run["leaves_manifest"] for run in said["runs"]] == [
            under_disk(run) for run in total["total"]["runs"]
        ]
        for run, path in zip(said["runs"], total["total"]["runs"]):
            theirs = json.loads(Path(path).read_text())
            assert run["sha256"] == delta.leaf_format.file_sha256(path)
            # what each tree was read as, and not where it was
            assert run["trees"] == {
                name: {key: value for key, value in tree.items() if key != "root"}
                for name, tree in theirs["trees"].items()
            }
            assert run["versions_stated"] == theirs["versions_stated"]
        assert said["mixed"] == {"level": "gcm", "members": ["m1", "m2", "m3"]}
        assert said["groups"] == [
            {"rcp": "rcp85", "iam": "low", "ssp": "SSP3", "n_models": 3, "rows": 6}
        ]
        assert said["model_weights"]["members"]["m3"] == {
            "row": "model_three",
            "weight": 0.3,
            "n_leaves": 1,
        }
        assert said["model_weights"]["unmatched_rows"] == {}


# for each model the first run and then the second, by the rows raised
RAISED_IN_A_TOTAL = {
    ("m1", "one"): [3, 5],
    ("m1", "other"): [0, 3],
    ("m2", "one"): [3, 5],
    ("m2", "other"): [3],
    ("m3", "one"): [3, 5],
    ("m3", "other"): [3],
}


class TestAVarianceOfRounding:
    """A total says of each run what the run's own statistics would
    say, and names what has no variance left in either."""

    def test_the_manifest_says_which_run_and_which_models(self, tmp_path, monkeypatch):
        _, _, total = two_runs(tmp_path)
        raised_in(monkeypatch, RAISED_IN_A_TOTAL)
        delta.run_total(total_config(total))
        said = json.loads((tmp_path / "total" / "fuels.manifest.json").read_text())
        one, other = (under_disk(run) for run in total["total"]["runs"])
        every = ["m1", "m2", "m3"]

        def row(run, target, window, models=None):
            entry = {
                "run": run,
                "scenario": SCENARIO,
                "target": [target],
                "window": window,
            }
            return entry if models is None else {**entry, "models": models}

        assert said["negative_variance_tolerance"] == 1e-6
        assert said["variances_raised_to_zero"] == {
            "count": 10,
            "targets": [
                row(one, "T2", "2020-2022", every),
                row(one, "T2", "2025", every),
                row(other, "T1", "2020-2022", ["m1"]),
                row(other, "T2", "2020-2022", every),
            ],
            "in_every_model": [
                row(one, "T2", "2020-2022"),
                row(one, "T2", "2025"),
                row(other, "T2", "2020-2022"),
            ],
            "in_every_model_of_both_runs": [
                {"scenario": SCENARIO, "target": ["T2"], "window": "2020-2022"}
            ],
        }

    def test_what_one_run_lost_the_other_still_spreads(self, tmp_path, monkeypatch):
        """T2 in 2025 has no variance in the first run and keeps the
        second's, and T2 in 2020-2022 has none in either."""
        _, _, total = two_runs(tmp_path)
        raised_in(monkeypatch, RAISED_IN_A_TOTAL)
        said = statistics(delta.run_total(total_config(total)).stats_path)
        ours = summed(tmp_path)
        other = normals(tmp_path / "other")
        key = ("T2", "2025")
        means = [ours[m, key][0] for m in MODELS]
        variances = [other[m, key][1] for m in MODELS]
        assert said[(*key, "q95")] == pytest.approx(
            inverted(list(MODELS.values()), means, variances, 0.95), rel=1e-8
        )
        key = ("T2", "2020-2022")
        means = [ours[m, key][0] for m in MODELS]
        assert said[(*key, "q05")] == pytest.approx(min(means), rel=1e-12)
        assert said[(*key, "q95")] == pytest.approx(max(means), rel=1e-12)

    def test_nothing_raised_is_said_as_nothing(self, tmp_path):
        _, _, total = two_runs(tmp_path)
        delta.run_total(total_config(total))
        said = json.loads((tmp_path / "total" / "fuels.manifest.json").read_text())
        assert said["variances_raised_to_zero"] == {
            "count": 0,
            "targets": [],
            "in_every_model": [],
            "in_every_model_of_both_runs": [],
        }

    def test_the_total_prints_the_threshold_and_the_targets(
        self, tmp_path, capsys, monkeypatch
    ):
        _, _, total = two_runs(tmp_path)
        path = _toml(total, tmp_path / "total.toml")
        raised_in(monkeypatch, RAISED_IN_A_TOTAL)
        assert pipeline_main([str(path)]) == 0
        out = capsys.readouterr().out
        assert (
            "Variances below zero by a rounding, given as zero: 10, in 4 targets "
            "and windows of a run. One further below zero than 1e-06 of "
            "|g| |V| |g| is refused.\n" in out
        )
        assert (
            "In 3 of those the variance of the run is zero in every model. Zero "
            "in every model of both runs, where the quantiles are those of the "
            "models' central values alone: 1 (first: ('T2',) in 2020-2022 of "
            "rcp85/low/SSP3). The manifest lists them.\n" in out
        )

    def test_a_total_that_raised_nothing_prints_no_such_line(self, tmp_path, capsys):
        _, _, total = two_runs(tmp_path)
        path = _toml(total, tmp_path / "total.toml")
        assert pipeline_main([str(path)]) == 0
        assert "below zero" not in capsys.readouterr().out


class TestTwoRunsThatDiffer:
    def test_one_run_named_twice(self, tmp_path):
        _, _, total = two_runs(tmp_path)
        total["total"]["runs"][1] = total["total"]["runs"][0]
        assert "names one run twice" in refused(total)

    @pytest.mark.parametrize(
        "change, key",
        [
            (
                lambda raw: raw["stats"].__setitem__(
                    "windows", [[2020, 2022], [2025, 2025]]
                ),
                "windows",
            ),
            (
                lambda raw: (
                    raw["tree"]["expect"].__setitem__("gcm", ["m1", "m2"]),
                    raw["stats"].__setitem__("model_weight_names", {}),
                    # the table of its own two models
                    Path(raw["stats"]["model_weights"]).write_text(
                        "model\tweight\nm1\t0.2\nm2\t0.5\n"
                    ),
                ),
                "expect",
            ),
        ],
    )
    def test_runs_of_other_windows_or_models(self, tmp_path, change, key):
        _, other, total = two_runs(tmp_path)
        aggregated_again(other, change)
        reason = refused(total)
        assert f"differ in {key!r}" in reason
        assert not (tmp_path / "total").exists()

    def test_the_same_weights_in_another_folder_are_the_same_targets(self, tmp_path):
        """The runs are set side by side by the hash of the table, so
        the same table built a second time is the same."""
        _, other, total = two_runs(tmp_path)
        aggregated_again(
            other,
            lambda raw: raw.__setitem__(
                "weights", build(made(tmp_path / "third"))["weights"]
            ),
        )
        delta.run_total(total_config(total))

    def test_runs_over_another_weights_table(self, tmp_path):
        _, other, total = two_runs(tmp_path)
        path = Path(total["total"]["runs"][1])
        said = json.loads(path.read_text())
        said["weights"]["sha256"]["table"] = "0" * 64
        path.write_text(json.dumps(said))
        reason = refused(total)
        assert "differ in 'weights'" in reason and "the same targets" in reason

    def test_a_run_whose_aggregate_was_refused(self, tmp_path):
        _, _, total = two_runs(tmp_path)
        path = Path(total["total"]["runs"][1])
        said = json.loads(path.read_text())
        said.update(
            complete=False,
            refused={"leaf": ["rcp85", "m2", "low", "SSP3"], "reason": "x"},
        )
        path.write_text(json.dumps(said))
        assert "was refused at leaf rcp85/m2/low/SSP3" in refused(total)

    def test_a_model_whose_two_leaves_keep_other_targets(self, tmp_path):
        _, other, total = two_runs(tmp_path)
        aggregated_again(other, lambda raw: no_people_in(tmp_path / "other", "u2"))
        reason = refused(total)
        assert "leaf rcp85/m1/low/SSP3" in reason
        assert "do not keep the same targets and windows" in reason

    def test_a_model_that_keeps_other_targets_in_both_runs(self, tmp_path):
        """The two runs agree leaf by leaf, and the models of the
        scenario do not."""
        _, _, total = two_runs(tmp_path)
        for name in ("one", "other"):
            manifest = tmp_path / name / "out" / "leaves" / "delta.leaves.manifest.json"
            path = manifest.parent / "delta" / "rcp85" / "m3" / "low" / "SSP3.parquet"
            table = delta.read_delta_leaf(path)
            keep = (table.frame["target_id"] == "T1").to_numpy()
            delta._write_leaf(
                path, table.frame[keep], table.gradient[keep], table.record
            )
            said = json.loads(manifest.read_text())
            (entry,) = (e for e in said["leaves"] if e["leaf"][1] == "m3")
            entry.update(delta.file_record(path, manifest.parent))
            manifest.write_text(json.dumps(said))
        reason = refused(total)
        assert (
            "the models of rcp85/low/SSP3 do not keep the same targets and windows"
            in reason
        )
        assert "m3 keeps 3 rows and m1 keeps 6" in reason

    def test_a_leaf_whose_bytes_are_not_the_manifest_s(self, tmp_path):
        _, _, total = two_runs(tmp_path)
        path = (
            tmp_path
            / "other"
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
        assert "is not the file the leaves manifest records" in refused(total)

    def test_statistics_already_written_under_the_stem(self, tmp_path):
        _, _, total = two_runs(tmp_path)
        delta.run_total(total_config(total))
        assert "already holds the statistics of a run" in refused(total)

    def test_a_level_the_runs_do_not_have(self, tmp_path):
        _, _, total = two_runs(tmp_path)
        total["stats"]["model_weight_level"] = "model"
        assert (
            "stats.model_weight_level 'model' is not one of the runs' levels"
            in refused(total)
        )


class TestTheCommandLine:
    def test_a_total_is_run_from_its_config(self, tmp_path, capsys):
        _, _, total = two_runs(tmp_path)
        path = _toml(total, tmp_path / "total.toml")
        assert delta.is_total_config(path)
        assert pipeline_main([str(path)]) == 0
        assert "statistics at" in capsys.readouterr().out
        assert (tmp_path / "total" / "fuels.parquet").exists()

    def test_a_dry_run_reads_the_two_manifests_and_writes_nothing(
        self, tmp_path, capsys
    ):
        _, _, total = two_runs(tmp_path)
        path = _toml(total, tmp_path / "total.toml")
        assert pipeline_main([str(path), "--dry-run"]) == 0
        out = capsys.readouterr().out
        assert "2 runs" in out and "3 models of gcm" in out and "declared zero" in out
        assert not (tmp_path / "total").exists()

    def test_a_dry_run_of_two_runs_that_differ_exits_1(self, tmp_path, capsys):
        _, other, total = two_runs(tmp_path)
        aggregated_again(
            other, lambda raw: raw["stats"].__setitem__("windows", [[2020, 2022]])
        )
        path = _toml(total, tmp_path / "total.toml")
        assert pipeline_main([str(path), "--dry-run"]) == 1
        assert "REFUSED: " in capsys.readouterr().out

    def test_a_dry_run_reads_the_models_weights(self, tmp_path, capsys):
        _, _, total = two_runs(tmp_path)
        total["stats"]["model_weight_names"] = {}
        path = _toml(total, tmp_path / "total.toml")
        assert pipeline_main([str(path), "--dry-run"]) == 1
        out = capsys.readouterr().out
        assert out.startswith("REFUSED: the model weights at ") and "'m3'" in out

    def test_a_total_aggregates_nothing(self, tmp_path, capsys):
        _, _, total = two_runs(tmp_path)
        path = _toml(total, tmp_path / "total.toml")
        assert pipeline_main([str(path), "--stage", "aggregate"]) == 1
        assert "a total reads leaves two runs wrote" in capsys.readouterr().out

    def test_a_relative_path_is_read_from_the_config_s_folder(self, tmp_path):
        _, _, total = two_runs(tmp_path)
        total["total"]["runs"] = [
            "one/out/leaves/delta.leaves.manifest.json",
            "other/out/leaves/delta.leaves.manifest.json",
        ]
        total["output"]["dir"] = "total"
        total["stats"]["model_weights"] = "one/models.tsv"
        cfg = delta.load_total_config(_toml(total, tmp_path / "total.toml"))
        assert cfg.total.runs[0] == str(
            (tmp_path / "one/out/leaves/delta.leaves.manifest.json").resolve()
        )
        assert cfg.output.dir == str((tmp_path / "total").resolve())
        assert cfg.stats.model_weights == str((tmp_path / "one/models.tsv").resolve())


def test_the_two_runs_of_the_tests_are_two(tmp_path):
    """The second run's normals are not the first's, or a total of the
    two would not tell a sum from a doubling."""
    two_runs(tmp_path)
    first, second = normals(tmp_path / "one"), normals(tmp_path / "other")
    key = ("m2", ("T1", "2025"))
    assert not np.isclose(first[key][0], second[key][0])
    assert not np.isclose(2 * first[key][1], second[key][1])


def test_a_run_of_a_total_under_no_declared_root_is_refused():
    raw = {
        "total": {
            "runs": ["/data/one.json", "/data/other.json"],
            "cross_covariance": "zero",
            "cross_covariance_source": SOURCE,
        },
        "stats": {
            "include_mean": True,
            "quantiles": [0.05, 0.95],
            "model_weights": "/data/models.tsv",
            "model_weight_level": "gcm",
        },
        "output": {"dir": "/anywhere", "stem": "fuels"},
    }
    with pytest.raises(
        ValueError, match=r"total.runs\[0\] is /data/one.json, which is under no root"
    ):
        delta.DeltaTotalConfig.model_validate(raw)
