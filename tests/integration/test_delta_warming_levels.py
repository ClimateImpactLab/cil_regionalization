"""A delta run at warming levels, as a montecarlo run takes them: in each
period a member, one series of the temperature table, is at the level
whose band holds its mean, the period's window is its impact span for
every member, and the members at a level are mixed counting alike.

The trees are the plan tests', with the three models under rcp45 as
well as rcp85, so a member is a model and a scenario. The temperature
table here puts each member where the tests say: in 2020-2022, m1 and m2
of rcp45 at 1, m3 of rcp45 and m1 and m2 of rcp85 at 2, m3 of rcp85 at
none; in 2024-2025, nobody at 1.5, m2 and m3 of rcp45 at 2.5, m1 of
rcp45 and every member of rcp85 at 3.5, so m1 twice, and nobody at 4.5."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.special import ndtr

from cil_regionalization.pipelines import delta
from cil_regionalization.pipelines.montecarlo import main as pipeline_main
from tests.integration.test_delta_group_by import table as grouped_table
from tests.integration.test_delta_plan import (
    FILENAME,
    SUBTRACT,
    YEARS,
    _toml,
    build,
    covariance,
    write_central,
    write_gradient,
)

netCDF4 = pytest.importorskip("netCDF4")

MODELS = ["m1", "m2", "m3"]
RCPS = ["rcp45", "rcp85"]
# each member's warming, in 2020-2022 and 2024-2025, above 2018-2019
WARMING = {
    ("m1", "rcp45"): (1.1, 3.2),
    ("m2", "rcp45"): (0.8, 2.6),
    ("m3", "rcp45"): (2.2, 2.4),
    ("m1", "rcp85"): (1.9, 3.3),
    ("m2", "rcp85"): (2.0, 3.6),
    ("m3", "rcp85"): (5.0, 3.5),
}
LEVELS_AT = {
    "2020-2022": {
        1.0: [("m1", "rcp45"), ("m2", "rcp45")],
        2.0: [("m3", "rcp45"), ("m1", "rcp85"), ("m2", "rcp85")],
    },
    "2024-2025": {
        2.5: [("m2", "rcp45"), ("m3", "rcp45")],
        3.5: [("m1", "rcp45"), ("m1", "rcp85"), ("m2", "rcp85"), ("m3", "rcp85")],
    },
}
PERIODS = [
    {"gmst_span": [2020, 2022], "impact_span": [2020, 2022], "levels": [1.0, 2.0]},
    {
        "gmst_span": [2024, 2025],
        "impact_span": [2024, 2025],
        "levels": [1.5, 2.5, 3.5, 4.5],
    },
]


def write_gmst(root: Path, drop=()) -> Path:
    """The temperature table: zero in 2018-2019, and in each period each
    member's warming, every year alike."""
    rows = []
    for (gcm, rcp), (early, late) in WARMING.items():
        if (gcm, rcp) in drop:
            continue
        for year in YEARS:
            temp = early if 2020 <= year <= 2022 else late if year >= 2024 else 0.0
            rows.append({"gcm": gcm, "rcp": rcp, "year": year, "temp": temp})
    path = root / "gmst.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def warming_run(root: Path, join="declared", stem: str = "levels") -> dict:
    """The plan tests' config over both scenarios, at warming levels."""
    root.mkdir(parents=True, exist_ok=True)
    raw = build(root)
    for i, model in enumerate(MODELS):
        values = ("rcp45", model, "low", "SSP3")
        write_gradient(root.joinpath("gradient", *values, FILENAME), 100 + 10 * i)
        write_gradient(root.joinpath("gradient", *values, SUBTRACT), 101 + 10 * i)
        write_central(root.joinpath("central", *values, FILENAME), 102 + 10 * i)
        write_central(root.joinpath("central", *values, SUBTRACT), 103 + 10 * i)
    raw["tree"]["expect"]["rcp"] = list(RCPS)
    raw["stats"] = {
        "sample_dims": ["gcm", "rcp"],
        "time_col": "year",
        "include_mean": True,
        "quantiles": [0.05, 0.5, 0.95],
        "model_dims": ["gcm"],
        "warming_levels": {
            "gmst": str(write_gmst(root)),
            "member": ["gcm", "rcp"],
            "reference_period": [2018, 2019],
            "offset": 0.0,
            "half_width": 0.5,
            "smoothing": "none, the tests' table",
            "join": join,
            "periods": copy.deepcopy(PERIODS),
        },
    }
    raw["output"] = {"dir": str(root / "out"), "stem": stem}
    return raw


def config(raw: dict) -> delta.DeltaPipelineConfig:
    return delta.DeltaPipelineConfig.model_validate(raw)


def normals(result: delta.DeltaResult) -> dict:
    """Each member's normal at each (target, window), with numpy alone:
    the leaf's value, and g V g' of its gradient."""
    cov = covariance().astype("float64")
    out = {}
    for name, path in result.leaf_paths.items():
        rcp, gcm, _, _ = name.split("/")
        leaf = delta.read_delta_leaf(path)
        for i, key in enumerate(zip(leaf.frame["target_id"], leaf.frame["window"])):
            g = leaf.gradient[i]
            out[(gcm, rcp), key] = (
                float(leaf.frame["value"].iat[i]),
                float(g @ cov @ g),
            )
    return out


def quantile(parts: list[tuple[float, float]], q: float) -> float:
    """The q quantile of the mixture of the normals ``parts``, counting
    alike, solved apart from the library."""
    means = np.array([m for m, _ in parts])
    sds = np.sqrt(np.array([v for _, v in parts]))
    cdf = lambda x: float(np.mean(ndtr((x - means) / sds))) - q  # noqa: E731
    span = 20 * sds.max() + 1e-12
    return brentq(cdf, means.min() - span, means.max() + span, xtol=1e-14, rtol=1e-15)


def test_each_level_mixes_the_members_at_it_alike(tmp_path):
    result = delta.run_delta(config(warming_run(tmp_path)), stage="all")
    stats = pd.read_parquet(result.stats_path)
    assert list(stats.columns) == [
        "target_id",
        "iam",
        "ssp",
        "warming_level",
        "window",
        "statistic",
        "value",
        "n_members",
        "n_models",
        "weight_share",
    ]
    parts = normals(result)
    seen = set()
    for row in stats.itertuples(index=False):
        members = LEVELS_AT[row.window][row.warming_level]
        assert row.n_members == len(members)
        assert row.n_models == len({gcm for gcm, _ in members})
        at = [parts[m, (row.target_id, row.window)] for m in members]
        if row.statistic == "mean":
            want = float(np.mean([m for m, _ in at]))
        else:
            want = quantile(at, float(row.statistic.lstrip("q")) / 100)
        assert row.value == pytest.approx(want, rel=1e-10, abs=1e-10)
        seen.add((row.window, row.warming_level))
    # every level reached has rows, and 4.5, which no member reaches, has none
    assert seen == {(w, level) for w, at in LEVELS_AT.items() for level in at}


def test_the_rows_come_period_by_period_and_levels_ascending(tmp_path):
    result = delta.run_delta(config(warming_run(tmp_path)), stage="all")
    stats = pd.read_parquet(result.stats_path)
    means = stats[(stats["target_id"] == "T1") & (stats["statistic"] == "mean")]
    assert list(zip(means["window"], means["warming_level"])) == [
        ("2020-2022", 1.0),
        ("2020-2022", 2.0),
        ("2024-2025", 2.5),
        ("2024-2025", 3.5),
    ]
    assert stats["warming_level"].dtype == "float64"


def test_a_temperature_table_outside_the_roots_is_refused(tmp_path):
    raw = warming_run(tmp_path / "run")
    raw["roots"] = {"run": str(tmp_path / "run")}
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    raw["stats"]["warming_levels"]["gmst"] = str(write_gmst(elsewhere))
    with pytest.raises(ValueError, match="stats.warming_levels.gmst"):
        config(raw)


def test_a_relative_temperature_table_is_read_from_the_config_s_folder(tmp_path):
    raw = warming_run(tmp_path)
    raw["stats"]["warming_levels"]["gmst"] = "gmst.csv"
    del raw["roots"]
    loaded = delta.load_delta_config(_toml(raw, tmp_path / "levels.toml"))
    assert loaded.stats.warming_levels.gmst == str(tmp_path / "gmst.csv")


def test_the_manifest_records_each_member_s_level(tmp_path):
    result = delta.run_delta(config(warming_run(tmp_path)), stage="all")
    record = result.stats_manifest["warming_levels"]
    assert record["join"] == "declared"
    assert result.stats_manifest["mixed"]["levels"] == ["gcm", "rcp"]
    assert "model_weights" not in result.stats_manifest
    assert record["n_members"] == {
        f"{p['impact_span'][0]}-{p['impact_span'][1]}": {
            f"{level:g}": len(
                LEVELS_AT[f"{p['impact_span'][0]}-{p['impact_span'][1]}"].get(level, [])
            )
            for level in p["levels"]
        }
        for p in PERIODS
    }
    assert record["n_models"]["2024-2025"] == {"1.5": 0, "2.5": 2, "3.5": 3, "4.5": 0}
    assert record["n_in_no_band"] == {"2020-2022": 1, "2024-2025": 0}
    for entry in record["members"]:
        member = (entry["member"]["gcm"], entry["member"]["rcp"])
        for window, level in entry["warming_level"].items():
            want = [lv for lv, at in LEVELS_AT[window].items() if member in at]
            assert level == (want[0] if want else None), (member, window)


def test_a_member_outside_the_join_is_at_no_level(tmp_path):
    raw = warming_run(tmp_path, join={"gcm": ["m1", "m2"]})
    result = delta.run_delta(config(raw), stage="all")
    stats = pd.read_parquet(result.stats_path)
    for row in stats.itertuples(index=False):
        members = [m for m in LEVELS_AT[row.window][row.warming_level] if m[0] != "m3"]
        assert row.n_members == len(members)


def test_the_leaves_are_those_of_a_calendar_run_over_the_impact_spans(tmp_path):
    levels = delta.run_delta(
        config(warming_run(tmp_path / "levels")), stage="aggregate"
    )
    raw = warming_run(tmp_path / "calendar", stem="calendar")
    raw["tree"]["expect"]["rcp"] = ["rcp85"]
    stats = raw["stats"]
    del stats["warming_levels"], stats["model_dims"]
    stats.update(
        sample_dims=["gcm"],
        windows=[p["impact_span"] for p in PERIODS],
        model_weights=str(tmp_path / "calendar" / "models.tsv"),
        model_weight_level="gcm",
        model_weight_names={"m3": "model_three"},
    )
    calendar = delta.run_delta(config(raw), stage="aggregate")
    for name, path in calendar.leaf_paths.items():
        assert path.read_bytes() == levels.leaf_paths[name].read_bytes(), name


def test_the_plan_gives_the_members_at_each_level(tmp_path):
    plan = delta.plan_delta(config(warming_run(tmp_path)))
    assert not plan.refusals
    notes = "\n".join(plan.notes)
    assert "warming levels 2020-2022, of 6 members: 2 at 1, 3 at 2, 1 at none" in notes
    assert (
        "warming levels 2024-2025, of 6 members: 0 at 1.5, 2 at 2.5, 4 at 3.5, 0 at 4.5, 0 at none"
        in notes
    )


def test_a_member_without_a_row_in_the_table_is_refused_in_the_plan(tmp_path):
    raw = warming_run(tmp_path)
    write_gmst(tmp_path, drop=[("m3", "rcp85")])
    plan = delta.plan_delta(config(raw))
    assert any("no row in the temperature table" in r for r in plan.refusals)


def stats_of(**change) -> dict:
    stats = {
        "sample_dims": ["gcm", "rcp"],
        "time_col": "year",
        "include_mean": True,
        "quantiles": [0.5],
        "model_dims": ["gcm"],
        "warming_levels": {
            "gmst": "gmst.csv",
            "member": ["gcm", "rcp"],
            "reference_period": [2018, 2019],
            "offset": 0.0,
            "half_width": 0.5,
            "smoothing": "none",
            "join": "declared",
            "periods": copy.deepcopy(PERIODS),
        },
    }
    stats.update(change)
    return stats


@pytest.mark.parametrize(
    "change, said",
    [
        ({"windows": [[2020, 2022]]}, "given together"),
        ({"model_weights": "models.tsv"}, "count alike"),
        ({"model_weight_level": "gcm"}, "count alike"),
        ({"sample_dims": ["gcm"]}, "is not stats.warming_levels.member"),
        ({"model_dims": None}, "stats.model_dims"),
        ({"model_dims": ["iam"]}, "stats.model_dims"),
    ],
)
def test_a_warming_level_run_that_weighs_or_dates_its_members_is_refused(change, said):
    with pytest.raises(ValueError, match=said):
        delta.DeltaStatsConfig.model_validate(stats_of(**change))


def test_two_periods_of_one_impact_span_are_refused():
    stats = stats_of()
    stats["warming_levels"]["periods"][1]["impact_span"] = [2020, 2022]
    with pytest.raises(ValueError, match="one impact span"):
        delta.DeltaStatsConfig.model_validate(stats)


def test_calendar_statistics_declare_their_windows_and_weights():
    calendar = stats_of(sample_dims=["gcm"], model_dims=None, warming_levels=None)
    with pytest.raises(ValueError, match="model_weights or model_weight_level"):
        delta.DeltaStatsConfig.model_validate(calendar)
    calendar.update(model_weights="models.tsv", model_weight_level="gcm")
    with pytest.raises(ValueError, match="declares no windows"):
        delta.DeltaStatsConfig.model_validate(calendar)


def test_a_member_that_is_not_a_tree_level_is_refused(tmp_path):
    raw = warming_run(tmp_path)
    raw["stats"]["warming_levels"]["member"] = ["gcm", "scenario"]
    raw["stats"]["sample_dims"] = ["gcm", "scenario"]
    with pytest.raises(ValueError, match="are not tree.levels"):
        config(raw)


def total_raw(one: dict, other: dict, out: Path, warming: dict) -> dict:
    return {
        "roots": one["roots"],
        "total": {
            "runs": [
                str(
                    Path(raw["output"]["dir"])
                    / "leaves"
                    / f"{raw['output']['stem']}.leaves.manifest.json"
                )
                for raw in (one, other)
            ],
            "cross_covariance": "zero",
            "cross_covariance_source": "the tests",
        },
        "stats": {
            "include_mean": True,
            "quantiles": [0.05, 0.5, 0.95],
            "model_dims": ["gcm"],
            "warming_levels": warming,
        },
        "output": {"dir": str(out), "stem": "total"},
    }


def total(one: dict, other: dict, out: Path, warming: dict) -> delta.DeltaTotalConfig:
    return delta.DeltaTotalConfig.model_validate(total_raw(one, other, out, warming))


def two_runs_at_levels(root: Path, group_by=None) -> tuple[dict, dict]:
    """Two runs at warming levels whose leaves are written, the second with
    a constant of 2, both grouped by ``group_by`` where it is given."""
    runs = []
    for stem in ("one", "other"):
        raw = warming_run(root / stem, stem=stem)
        if group_by is not None:
            raw["weights"] = {
                "dir": str(grouped_table(root / stem / "table")),
                "weight": "area",
                "group_by": group_by,
            }
        runs.append(raw)
    runs[1]["step"][-1]["constant"] = 2.0
    for raw in runs:
        delta.run_delta(config(raw), stage="aggregate")
    return runs[0], runs[1]


def test_a_total_at_warming_levels_is_planned_from_the_temperature_table(tmp_path):
    """The plan of a total at warming levels reads each member's level
    from the temperature table, as its runs' plans do, and writes
    nothing."""
    one, other = two_runs_at_levels(tmp_path)
    lines = delta.plan_total(
        total(one, other, tmp_path / "total", one["stats"]["warming_levels"])
    )
    assert not [line for line in lines if line.startswith("REFUSED: ")]
    assert (
        lines[0]
        == "2 runs, 1 scenarios, 6 members of gcm/rcp, 2 periods at warming levels"
    )
    assert (
        lines[1] == "warming levels 2020-2022, of 6 members: 2 at 1, 3 at 2, 1 at none"
    )
    assert lines[2] == (
        "warming levels 2024-2025, of 6 members: 0 at 1.5, 2 at 2.5, 4 at 3.5, 0 at 4.5, 0 at none"
    )
    assert lines[3].startswith("run ") and lines[4].startswith("run ")
    assert "declared zero" in lines[5]
    assert not (tmp_path / "total").exists()


def test_the_dry_run_of_a_total_at_warming_levels_exits_0(tmp_path, capsys):
    one, other = two_runs_at_levels(tmp_path)
    raw = total_raw(one, other, tmp_path / "total", one["stats"]["warming_levels"])
    path = _toml(raw, tmp_path / "total.toml")
    assert pipeline_main([str(path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "6 members of gcm/rcp" in out and "4 at 3.5" in out
    assert not (tmp_path / "total").exists()


def test_the_plan_and_the_run_of_a_total_refuse_a_member_with_no_temperature(tmp_path):
    one, other = two_runs_at_levels(tmp_path)
    warming = copy.deepcopy(one["stats"]["warming_levels"])
    warming["gmst"] = str(write_gmst(tmp_path, drop=[("m3", "rcp85")]))
    cfg = total(one, other, tmp_path / "total", warming)
    lines = delta.plan_total(cfg)
    assert (
        lines[0].startswith("REFUSED: ")
        and "no row in the temperature table" in lines[0]
    )
    with pytest.raises(delta.DeltaRefused, match="no row in the temperature table"):
        delta.run_total(cfg)
    assert not (tmp_path / "total").exists()


def test_the_plan_and_the_run_of_a_total_refuse_a_member_off_the_runs_levels(tmp_path):
    one, other = two_runs_at_levels(tmp_path)
    warming = copy.deepcopy(one["stats"]["warming_levels"])
    warming["member"] = ["gcm", "scenario"]
    cfg = total(one, other, tmp_path / "total", warming)
    lines = delta.plan_total(cfg)
    assert lines[0].startswith("REFUSED: ") and "are not levels of the runs" in lines[0]
    with pytest.raises(delta.DeltaRefused, match="are not levels of the runs"):
        delta.run_total(cfg)


def test_the_dry_run_of_a_grouped_total_at_warming_levels_exits_0(tmp_path, capsys):
    """A total of two runs grouped into countries at warming levels, as
    energy's ADM0 level tables are, is planned as an ungrouped one is."""
    one, other = two_runs_at_levels(tmp_path, group_by=["country"])
    raw = total_raw(one, other, tmp_path / "total", one["stats"]["warming_levels"])
    path = _toml(raw, tmp_path / "total.toml")
    assert pipeline_main([str(path), "--dry-run"]) == 0
    assert "6 members of gcm/rcp" in capsys.readouterr().out
    assert pipeline_main([str(path)]) == 0
    written = pd.read_parquet(tmp_path / "total" / "total.parquet")
    assert "country" in written.columns and "warming_level" in written.columns


def test_a_total_mixes_each_level_s_summed_members_alike(tmp_path):
    """Member by member the two runs' means add and their variances add,
    and each level mixes the members at it, as a run's reduce does."""
    one = warming_run(tmp_path / "one", stem="one")
    other = warming_run(tmp_path / "other", stem="other")
    other["step"][-1]["constant"] = 2.0
    results = [delta.run_delta(config(raw), stage="aggregate") for raw in (one, other)]
    result = delta.run_total(
        total(one, other, tmp_path / "total", one["stats"]["warming_levels"])
    )
    stats = pd.read_parquet(result.stats_path)
    a, b = (normals(r) for r in results)
    for row in stats.itertuples(index=False):
        members = LEVELS_AT[row.window][row.warming_level]
        at = [
            tuple(
                x + y
                for x, y in zip(
                    a[m, (row.target_id, row.window)], b[m, (row.target_id, row.window)]
                )
            )
            for m in members
        ]
        want = (
            float(np.mean([m for m, _ in at]))
            if row.statistic == "mean"
            else quantile(at, float(row.statistic.lstrip("q")) / 100)
        )
        assert row.value == pytest.approx(want, rel=1e-10, abs=1e-10)
        assert row.n_members == len(members)
    assert result.stats_manifest["warming_levels"]["join"] == "declared"
