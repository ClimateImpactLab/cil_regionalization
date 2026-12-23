"""The regroup stage takes a run's countries from its states' leaves,
year by year, and gives what a run aggregated to the countries gives.

States A1 and A2 make country A, B1, B2 and B3 country B, and C1
country C. Each source unit lies inside one state and is one square
degree, so a unit's weight is 1 and its basis its area. The values are
whole numbers, so every sum is exact and the two routes agree to the
bit. B1 holds two units, and u4 has no data, so B1 and B rest on part
of their basis."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from cil_regionalization import leaves
from cil_regionalization.apply import WeightsArtifact
from cil_regionalization.backends.local import LocalBackend
from cil_regionalization.cli import main as cli_main
from cil_regionalization.config import Config
from cil_regionalization.io import write_result
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from cil_regionalization.pipelines.regroup import (
    RegroupPipelineConfig,
    run_regroup,
)
from cil_regionalization.regions import RegionSet
from cil_regionalization.regroup import regroup, target_basis
from cil_regionalization.stats import pooled_statistics
from cil_regionalization.weights import from_config_list
from tests.integration.weights_tables import write_table
from tests import ROOTS, absolute, under_disk

SOURCE_VERSION = "units-v1"
LEVELS = {"kumquat": ["k0", "k1"], "zeppelin": ["z0", "z1", "z2"]}
YEARS = [2050, 2051, 2080, 2081]
STATES = {
    ("A", "A1"): box(0, 0, 4, 4),
    ("A", "A2"): box(4, 0, 8, 4),
    ("B", "B1"): box(0, 4, 4, 8),
    ("B", "B2"): box(4, 4, 8, 8),
    ("B", "B3"): box(8, 4, 12, 8),
    ("C", "C1"): box(8, 0, 12, 4),
}
COUNTRIES = {"A": box(0, 0, 8, 4), "B": box(0, 4, 12, 8), "C": box(8, 0, 12, 4)}
UNITS = {
    "u1": box(1, 1, 2, 2),
    "u2": box(5, 1, 6, 2),
    "u3": box(1, 5, 2, 6),
    "u4": box(2.5, 5, 3.5, 6),
    "u5": box(5, 5, 6, 6),
    "u6": box(9, 5, 10, 6),
    "u7": box(9, 1, 10, 2),
}


def _weights(
    root: Path,
    name: str,
    targets: dict,
    id_fields: list[str],
    normalization: str = "per_source",
) -> Path:
    frame = gpd.GeoDataFrame(
        {
            **{
                field: [key[i] if isinstance(key, tuple) else key for key in targets]
                for i, field in enumerate(id_fields)
            },
            "geometry": list(targets.values()),
        },
        crs="EPSG:4326",
    )
    units = gpd.GeoDataFrame(
        {"unit_id": list(UNITS), "geometry": list(UNITS.values())}, crs="EPSG:4326"
    )
    tp, sp = root / f"{name}_targets.parquet", root / f"{name}_units.parquet"
    frame.to_parquet(tp)
    units.to_parquet(sp)
    out = root / f"{name}_weights"
    cfg = Config.model_validate(
        {
            "project": {"name": name},
            "regions": {
                "path": str(tp),
                "id_fields": id_fields,
                "version": f"{name}-v1",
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
            "output": {"dir": str(out)},
            "normalization": normalization,
        }
    )
    result = LocalBackend().compute(
        RegionSet.from_config(cfg.regions), None, from_config_list(cfg.weights), cfg
    )
    write_result(result, str(out), "parquet")
    return out


def _tree(root: Path, gdp=None, drop=(), with_gdp=True) -> Path:
    """Whole numbers in every leaf, u4 left out. ``gdp`` gives a unit's
    denominator in a leaf and year, and ``drop`` the (leaf, unit, year)
    rows a leaf lacks. Without ``with_gdp`` the leaves hold no
    denominator, which would be a dimension of a total."""
    tree = root / "tree"
    for i, combo in enumerate(itertools.product(*LEVELS.values())):
        leaf_dir = tree.joinpath(*combo)
        leaf_dir.mkdir(parents=True)
        rows = []
        for j, (unit, year) in enumerate(itertools.product(UNITS, YEARS)):
            if unit == "u4" or (combo, unit, year) in drop:
                continue
            row = {"unit_id": unit, "year": year, "value": float(10 * i + j)}
            if with_gdp:
                row["gdp"] = float(
                    gdp(combo, unit, year) if gdp else 3 + int(unit[1]) + i
                )
            rows.append(row)
        pd.DataFrame(rows).to_parquet(leaf_dir / "damages.parquet", index=False)
    return tree


def _run_cfg(weights: Path, tree: Path, out: Path, kind: str) -> dict:
    return {
        "weights": {"dir": str(weights), "weight": "area"},
        "roots": ROOTS,
        "tree": {
            "root": str(tree),
            "levels": list(LEVELS),
            "filename": "damages.parquet",
            "expect": LEVELS,
        },
        "data": {
            "kind": kind,
            "version": SOURCE_VERSION,
            "value_col": "value",
            **({"denominator_col": "gdp"} if kind == "ratio" else {}),
        },
        "stats": _stats(),
        "output": {"dir": str(out), "write_leaves": True},
        "reduce": {"pandas": {"memory_gb": 1.0, "n_workers": 1}},
        # u4 has no data anywhere
        "policies": {"on_absent_from_data": "skip"},
    }


def _stats(**extra) -> dict:
    windows = (
        {}
        if extra.get("time_reduction") == "per_year"
        else {"windows": [[2050, 2051], [2080, 2081]]}
    )
    return {
        "sample_dims": list(LEVELS),
        "model_dims": ["zeppelin"],
        "time_col": "year",
        "quantile_method": "linear",
        "summation": "exact",
        "time_reduction": "window_mean",
        "quantiles": [0.05, 0.5, 0.95],
        "include_n_members": True,
        **windows,
        **extra,
    }


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """The state and country weights, with two states a row group, so B
    spans row groups 1 and 2."""
    monkeypatch.setattr(leaves, "TARGETS_PER_GROUP", 2)
    return {
        "root": tmp_path,
        "states": _weights(tmp_path, "states", STATES, ["iso", "adm1"]),
        "countries": _weights(tmp_path, "countries", COUNTRIES, ["iso"]),
    }


def _aggregate(setup, kind, tree=None, name="states"):
    root = setup["root"]
    tree = tree or _tree(root, with_gdp=kind == "ratio")
    out = root / f"{name}_{kind}"
    cfg = _run_cfg(setup[name], tree, out, kind)
    run_pipeline(MonteCarloPipelineConfig.model_validate(cfg))
    return out, tree


def _without_basis(setup, isos: list[str]) -> None:
    """The states' and the countries' weights with no raw basis in
    ``isos``, as a country fed by the area fallback alone has none."""
    for name in ("states", "countries"):
        path = setup[name] / "weights.parquet"
        frame = pd.read_parquet(path)
        frame.loc[frame["iso"].isin(isos), "area_raw"] = 0.0
        write_table(setup[name], frame)


def _regroup_cfg(leaves_dir: Path, out: Path, **extra) -> dict:
    cfg = {
        "roots": ROOTS,
        "regroup": {
            "leaves_manifest": str(
                leaves_dir / "leaves" / "statistics.leaves.manifest.json"
            ),
            "by": ["iso"],
        },
        "stats": _stats(),
        "output": {"dir": str(out)},
        "reduce": {"pandas": {"memory_gb": 1.0, "n_workers": 1}},
    }
    for key, value in extra.items():
        cfg[key] = value
    return cfg


def _regroup(cfg: dict):
    return run_regroup(RegroupPipelineConfig.model_validate(cfg))


def _direct(setup, kind, tree):
    """The statistics a run aggregated to the countries gives."""
    out, _ = _aggregate(setup, kind, tree=tree, name="countries")
    return pd.read_parquet(out / "statistics.parquet")


class TestAgainstACountryRun:
    @pytest.mark.parametrize("kind", ["ratio", "extensive"])
    def test_it_gives_what_a_run_aggregated_to_the_countries_gives(self, setup, kind):
        """With the states' basis, every share as well. It went red with
        no regroup stage."""
        states, tree = _aggregate(setup, kind)
        got = _regroup(
            _regroup_cfg(
                states,
                setup["root"] / "regrouped",
                weights={"dir": str(setup["states"]), "weight": "area"},
            )
        ).stats
        want = _direct(setup, kind, tree)
        pd.testing.assert_frame_equal(got, want, check_exact=True)
        # B1 and so B rest on part of their basis
        b = got[got["iso"] == "B"]["weight_share"].unique().tolist()
        assert b == [0.75]

    @pytest.mark.parametrize("kind", ["ratio", "extensive"])
    def test_a_country_with_no_basis_is_measured_by_its_weights(self, setup, kind):
        """As `apply_weights` measures a target fed by the area fallback
        alone, which has none of the raster's basis. A is whole and B
        rests on 3 of its 4 units by weight. It went red with NaN for
        both."""
        _without_basis(setup, ["A", "B"])
        states, tree = _aggregate(setup, kind)
        result = _regroup(
            _regroup_cfg(
                states,
                setup["root"] / "regrouped",
                weights={"dir": str(setup["states"]), "weight": "area"},
            )
        )
        got = result.stats
        want = _direct(setup, kind, tree)
        pd.testing.assert_frame_equal(got, want, check_exact=True)
        shares = got.groupby("iso")["weight_share"].unique()
        assert shares.to_dict() == {"A": [1.0], "B": [0.75], "C": [1.0]}
        # both routes name the two countries, in one key and one shape
        named = {"count": 2, "ids": [["A"], ["B"]]}
        regrouped = json.loads(Path(result.paths["manifest"]).read_text())
        direct = json.loads(
            (
                setup["root"] / f"countries_{kind}" / "statistics.manifest.json"
            ).read_text()
        )
        assert regrouped["target_coverage"]["measured_by_weights"] == named
        assert direct["target_coverage"]["measured_by_weights"] == named

    def test_the_dry_run_says_which_countries_are_measured_by_weights(self, setup):
        _without_basis(setup, ["A", "B"])
        states, _ = _aggregate(setup, "extensive")
        cfg = _regroup_cfg(
            states,
            setup["root"] / "regrouped",
            weights={"dir": str(setup["states"]), "weight": "area"},
        )
        plan = run_regroup(RegroupPipelineConfig.model_validate(cfg), dry_run=True)
        assert (
            "regroup: 2 groups have no area_raw basis and are measured by "
            "their weights (first: ['A'], ['B'])"
        ) in plan.lines

    def test_the_manifest_names_its_file_and_what_made_it(self, setup):
        """It went red with the statistics named by their stem alone."""
        from cil_regionalization.leaves import canonical_digest
        from cil_regionalization.manifest import STATISTICS_MANIFEST_VERSION

        states, _ = _aggregate(setup, "extensive")
        out = setup["root"] / "regrouped"
        result = _regroup(_regroup_cfg(states, out))
        manifest = json.loads(Path(result.paths["manifest"]).read_text())
        leaves = json.loads(
            (states / "leaves" / "statistics.leaves.manifest.json").read_text()
        )
        stats = Path(result.paths["statistics"])
        assert manifest["manifest_version"] == STATISTICS_MANIFEST_VERSION == 3
        assert manifest["statistics"] == {
            "file": stats.name,
            "size": stats.stat().st_size,
            "sha256": hashlib.sha256(stats.read_bytes()).hexdigest(),
        }
        assert manifest["regroup"]["aggregation"] == leaves["aggregation"]
        identity = manifest["statistics_identity"]
        assert identity["regroup_digest"] == manifest["regroup"]["digest"]
        assert manifest["statistics_digest"] == canonical_digest(identity)

    def test_the_manifest_names_its_roots_and_no_path_from_the_root(self, setup):
        """Went red with the leaves manifest named from the root of the
        disk."""
        states, _ = _aggregate(setup, "extensive")
        result = _regroup(_regroup_cfg(states, setup["root"] / "regrouped"))
        manifest = json.loads(Path(result.paths["manifest"]).read_text())
        assert absolute(manifest) == []
        assert manifest["roots"] == ROOTS
        assert manifest["regroup"]["leaves_manifest"] == under_disk(
            states / "leaves" / "statistics.leaves.manifest.json"
        )

    def test_its_identity_is_of_what_the_leaves_manifest_says(self, setup):
        """Went red with the identity made of the hash of the leaves
        manifest's file, which holds what its run measured."""
        from cil_regionalization.leaves import canonical_digest, content_sha256

        states, _ = _aggregate(setup, "extensive")
        result = _regroup(_regroup_cfg(states, setup["root"] / "regrouped"))
        record = json.loads(Path(result.paths["manifest"]).read_text())["regroup"]
        path = states / "leaves" / "statistics.leaves.manifest.json"
        assert (
            record["leaves_manifest_sha256"]
            == hashlib.sha256(path.read_bytes()).hexdigest()
        )
        said = content_sha256(json.loads(path.read_text()))
        assert record["leaves_manifest_content_sha256"] == said
        assert record["digest"] == canonical_digest(
            {
                "by": ["iso"],
                "leaves_manifest_content_sha256": said,
                "weights_sha256": record["weights_sha256"],
            }
        )

    def test_without_a_basis_a_share_is_the_smallest_of_its_states(self, setup):
        states, _ = _aggregate(setup, "ratio")
        got = _regroup(_regroup_cfg(states, setup["root"] / "regrouped")).stats
        shares = got.groupby("iso")["weight_share"].unique()
        assert shares.to_dict() == {"A": [1.0], "B": [0.5], "C": [1.0]}

    def test_the_blocks_change_no_bit(self, setup):
        """One row group a block, which B's two then make one block, and
        every row group in one."""
        states, _ = _aggregate(setup, "ratio")
        frames = [
            _regroup(
                _regroup_cfg(
                    states,
                    setup["root"] / f"regrouped_{n}",
                    reduce={"pandas": {"targets_per_block": n, "n_workers": 1}},
                )
            ).stats
            for n in (2, 6)
        ]
        pd.testing.assert_frame_equal(frames[0], frames[1], check_exact=True)


def test_a_total_is_what_regroup_gives_from_the_window_means(setup):
    """`regroup` sums the states' window means and the stage sums their
    years first. Whole numbers make both orders exact, so they agree to
    the bit here, and to rounding in general."""
    root = setup["root"]
    out = root / "states_reduced"
    cfg = _run_cfg(setup["states"], _tree(root, with_gdp=False), out, "extensive")
    cfg["output"]["write_reduced"] = True
    run_pipeline(MonteCarloPipelineConfig.model_validate(cfg))
    stage = _regroup(
        _regroup_cfg(
            out,
            root / "regrouped",
            weights={"dir": str(setup["states"]), "weight": "area"},
        )
    ).stats
    grouped = regroup(
        pd.read_parquet(out / "statistics.reduced.parquet"),
        id_fields=["iso", "adm1"],
        by=["iso"],
        kind="extensive",
        value_col="value",
        summation="exact",
        basis=target_basis(WeightsArtifact.load(setup["states"]), "area"),
    )
    stats = _stats()
    library = pooled_statistics(
        grouped,
        sample_dims=stats["sample_dims"],
        quantiles=stats["quantiles"],
        include_n_members=True,
        model_dims=stats["model_dims"],
        quantile_method=stats["quantile_method"],
        summation=stats["summation"],
    )
    keys = ["iso", "window", "statistic"]
    merged = stage.merge(library, on=keys, suffixes=("", "_library"))
    assert len(merged) == len(stage) == len(library)
    for column in ("value", "weight_share", "n_members"):
        assert merged[column].tolist() == merged[f"{column}_library"].tolist()


def test_the_cli_runs_a_regroup_config(setup, capsys):
    states, _ = _aggregate(setup, "ratio")
    root = setup["root"]
    manifest = states / "leaves" / "statistics.leaves.manifest.json"
    config = root / "regroup.toml"
    config.write_text(
        "[regroup]\n"
        f'leaves_manifest = "{manifest.relative_to(root)}"\n'
        'by = ["iso"]\n'
        "[stats]\n"
        'sample_dims = ["kumquat", "zeppelin"]\n'
        'time_col = "year"\n'
        'quantile_method = "linear"\n'
        'summation = "fast"\n'
        'time_reduction = "window_mean"\n'
        "windows = [[2050, 2051], [2080, 2081]]\n"
        "quantiles = [0.05, 0.95]\n"
        "[output]\n"
        'dir = "regrouped"\n'
        "[reduce.pandas]\n"
        "memory_gb = 1.0\n"
    )
    assert cli_main(["pipeline", str(config), "--dry-run"]) == 0
    assert "regroup: ratio run of 6 leaves" in capsys.readouterr().out
    assert not (root / "regrouped").exists()
    assert cli_main(["pipeline", str(config)]) == 0
    assert (root / "regrouped" / "statistics.parquet").exists()
    with pytest.raises(SystemExit, match="aggregates nothing"):
        cli_main(["pipeline", str(config), "--stage", "aggregate"])


class TestGaps:
    def test_a_state_lacking_its_denominator_leaves_its_country_none_that_year(
        self, setup
    ):
        """u6, all of B3, has no denominator in 2051 in leaf k0/z0, so B
        has no value that year in that leaf and four members behind its
        2051 statistics, where a country run would sum B's other units."""
        tree = _tree(
            setup["root"],
            gdp=lambda combo, unit, year: (
                np.nan
                if (combo, unit, year) == (("k0", "z0"), "u6", 2051)
                else 3 + int(unit[1])
            ),
        )
        states, _ = _aggregate(setup, "ratio", tree=tree)
        got = _regroup(
            _regroup_cfg(
                states,
                setup["root"] / "regrouped",
                stats=_stats(time_reduction="per_year", years=[2050, 2051]),
            )
        ).stats
        members = got.groupby(["iso", "year"])["n_members"].first().to_dict()
        assert members[("B", 2051)] == 5 and members[("B", 2050)] == 6
        assert members[("A", 2051)] == 6

    def test_a_state_left_out_of_a_leaf_leaves_its_country_out_of_it(self, setup):
        """u7, all of C1, has no row in leaf k1/z2, so C1 is left out of
        it for no data and C has five members behind it."""
        drop = {(("k1", "z2"), "u7", year) for year in YEARS}
        states, _ = _aggregate(setup, "ratio", tree=_tree(setup["root"], drop=drop))
        got = _regroup(_regroup_cfg(states, setup["root"] / "regrouped")).stats
        members = got.groupby("iso")["n_members"].unique().to_dict()
        assert members == {"A": [6], "B": [6], "C": [5]}

    def test_a_state_left_out_of_every_leaf_leaves_its_country_out_on_record(
        self, setup
    ):
        """u2, all of A2, has no row anywhere, so A2 is left out for no
        data and A has no statistics, and the manifest says why. It went
        red with A kept as a country of no value."""
        drop = {
            (combo, "u2", year)
            for combo in itertools.product(*LEVELS.values())
            for year in YEARS
        }
        states, _ = _aggregate(setup, "ratio", tree=_tree(setup["root"], drop=drop))
        result = _regroup(_regroup_cfg(states, setup["root"] / "regrouped"))
        assert set(result.stats["iso"]) == {"B", "C"}
        manifest = json.loads(Path(result.paths["manifest"]).read_text())
        assert manifest["target_coverage"]["left_out"]["member left out"] == {
            "count": 1,
            "ids": [["A"]],
        }

    def test_a_country_whose_denominator_sums_to_zero_is_left_out(self, setup):
        """C1 has no GDP anywhere, as a country run would find of C."""
        tree = _tree(
            setup["root"],
            gdp=lambda combo, unit, year: 0 if unit == "u7" else 3 + int(unit[1]),
        )
        states, _ = _aggregate(setup, "ratio", tree=tree)
        result = _regroup(_regroup_cfg(states, setup["root"] / "regrouped"))
        assert set(result.stats["iso"]) == {"A", "B"}
        manifest = json.loads(Path(result.paths["manifest"]).read_text())
        left = manifest["target_coverage"]["left_out"]
        assert left["zero denominator"] == {"count": 1, "ids": [["C"]]}
        direct = json.loads(
            (
                _aggregate(setup, "ratio", tree=tree, name="countries")[0]
                / "statistics.manifest.json"
            ).read_text()
        )
        assert (
            direct["target_coverage"]["left_out"]["zero denominator"]
            == (left["zero denominator"])
        )


class TestRefusals:
    @pytest.fixture
    def ratio_states(self, setup):
        return _aggregate(setup, "ratio")[0]

    @pytest.mark.parametrize("by", [["adm1"], ["iso", "adm1"]])
    def test_by_has_to_be_fewer_leading_id_fields(self, setup, ratio_states, by):
        cfg = _regroup_cfg(ratio_states, setup["root"] / "regrouped")
        cfg["regroup"]["by"] = by
        with pytest.raises(ValueError, match="leading run"):
            _regroup(cfg)

    def test_another_weights_artifact_is_refused(self, setup, ratio_states):
        cfg = _regroup_cfg(
            ratio_states,
            setup["root"] / "regrouped",
            weights={"dir": str(setup["countries"]), "weight": "area"},
        )
        with pytest.raises(ValueError, match="not the one the run"):
            _regroup(cfg)

    def test_an_intensive_run_is_refused(self, setup):
        setup["means"] = _weights(
            setup["root"], "means", STATES, ["iso", "adm1"], "per_destination"
        )
        states, _ = _aggregate(setup, "intensive", name="means")
        with pytest.raises(ValueError, match="window means"):
            _regroup(_regroup_cfg(states, setup["root"] / "regrouped"))

    def test_a_statistics_manifest_is_refused(self, setup, ratio_states):
        cfg = _regroup_cfg(ratio_states, setup["root"] / "regrouped")
        cfg["regroup"]["leaves_manifest"] = str(
            ratio_states / "statistics.manifest.json"
        )
        with pytest.raises(ValueError, match="not a leaves manifest"):
            _regroup(cfg)

    @pytest.mark.parametrize("key", ["write_leaves", "write_reduced"])
    def test_it_writes_its_statistics_only(self, setup, ratio_states, key):
        cfg = _regroup_cfg(ratio_states, setup["root"] / "regrouped")
        cfg["output"][key] = True
        with pytest.raises(ValueError, match="statistics and nothing else"):
            RegroupPipelineConfig.model_validate(cfg)


def test_the_dry_run_says_what_it_would_regroup(setup):
    states, _ = _aggregate(setup, "ratio")
    plan = run_regroup(
        RegroupPipelineConfig.model_validate(
            _regroup_cfg(states, setup["root"] / "regrouped")
        ),
        dry_run=True,
    )
    assert plan.lines[0] == (
        "regroup: ratio run of 6 leaves, 6 targets into 3 groups by ['iso']"
    )
    assert not (setup["root"] / "regrouped").exists()


class TestPlannedBeforeTheLeaves:
    """A regroup's dry run given the pipeline config whose aggregate
    writes the leaves it names plans the regroup before they exist, by
    the regroup's own code. A regroup run reads the leaves its config
    names, and nothing else."""

    @staticmethod
    def _configs(setup, memory_gb=1.0):
        root = setup["root"]
        tree = _tree(root)
        out = root / "states_ratio"
        run = MonteCarloPipelineConfig.model_validate(
            _run_cfg(setup["states"], tree, out, "ratio")
        )
        cfg = RegroupPipelineConfig.model_validate(
            _regroup_cfg(
                out,
                root / "regrouped",
                reduce={"pandas": {"memory_gb": memory_gb, "n_workers": 1}},
            )
        )
        return run, cfg, out

    @staticmethod
    def _paths(root):
        return {
            str(p.relative_to(root)): (
                hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
            )
            for p in sorted(root.rglob("*"))
        }

    def test_the_plan_is_the_one_the_regroup_makes_once_the_leaves_exist(self, setup):
        """It went red with no way to plan a regroup before its leaves."""
        run, cfg, _ = self._configs(setup)
        before = self._paths(setup["root"])
        lines = run_regroup(cfg, dry_run=True, leaves_from=run).lines
        assert self._paths(setup["root"]) == before
        assert lines[0].startswith("reduce: planned from leaf k0/z0, aggregated here")
        run_pipeline(run)
        assert list(lines[1:]) == list(run_regroup(cfg, dry_run=True).lines)

    def test_a_budget_the_regroup_refuses_is_refused_before_its_leaves(self, setup):
        """The same refusal the regroup gives once the leaves exist."""
        run, cfg, out = self._configs(setup, memory_gb=1e-9)
        with pytest.raises(
            ValueError,
            match=r"^regroup: refused before the leaves it names are written, "
            r"since its reduce refuses the blocks: \[reduce.pandas\] memory_gb",
        ) as refused:
            run_regroup(cfg, dry_run=True, leaves_from=run)
        assert not out.exists()
        reason = str(refused.value).split("refuses the blocks: ", 1)[1]
        run_pipeline(run)
        with pytest.raises(ValueError) as after:
            run_regroup(cfg, dry_run=True)
        assert str(after.value) == reason

    def test_the_leaves_are_the_ones_the_regroup_names(self, setup):
        run, cfg, _ = self._configs(setup)
        other = MonteCarloPipelineConfig.model_validate(
            {
                **run.model_dump(),
                "output": {**run.model_dump()["output"], "stem": "other"},
            }
        )
        with pytest.raises(ValueError, match=r"\[regroup\] leaves_manifest is "):
            run_regroup(cfg, dry_run=True, leaves_from=other)

    def test_a_regroup_run_reads_only_the_leaves_its_config_names(self, setup):
        run, cfg, _ = self._configs(setup)
        with pytest.raises(ValueError, match="with dry_run. A regroup run reads"):
            run_regroup(cfg, leaves_from=run)
        with pytest.raises(ValueError, match="goes with leaves_from"):
            run_regroup(cfg, dry_run=True, read_every_leaf=True)

    def test_a_per_year_regroup_says_the_refusal_and_does_not_refuse_on_it(self, setup):
        """The regroup's own reduction decides whether the plan from one
        leaf is the reduce's, not the run's. It went red with the run's
        window means taken for the regroup's."""
        root = setup["root"]
        out = root / "states_ratio"
        run = MonteCarloPipelineConfig.model_validate(
            _run_cfg(setup["states"], _tree(root), out, "ratio")
        )
        cfg = RegroupPipelineConfig.model_validate(
            _regroup_cfg(
                out,
                root / "regrouped",
                stats=_stats(time_reduction="per_year", years=[min(YEARS), max(YEARS)]),
                reduce={"pandas": {"memory_gb": 1e-9, "n_workers": 1}},
            )
        )
        lines = run_regroup(cfg, dry_run=True, leaves_from=run).lines
        assert lines[-1].startswith(
            "reduce: the dry run does not refuse on it. Under "
            "stats.time_reduction = 'per_year'"
        )


def test_a_leaves_manifest_under_no_declared_root_is_refused(tmp_path):
    raw = _regroup_cfg(Path("/data/run"), tmp_path / "out")
    raw.pop("roots")
    with pytest.raises(
        ValueError,
        match=r"regroup.leaves_manifest is /data/run/leaves/statistics.leaves.manifest.json, "
        r"which is under no root",
    ):
        RegroupPipelineConfig.model_validate(raw)


FEWER = {"kumquat": ["k0", "k1"], "zeppelin": ["z0", "z2"]}


def _narrowed(states: Path, out: Path, expect=FEWER, exclude=(), **extra) -> dict:
    cfg = _regroup_cfg(states, out, **extra)
    cfg["regroup"]["expect"] = expect
    if exclude:
        cfg["regroup"]["exclude"] = [list(cell) for cell in exclude]
    return cfg


def _manifest(out: Path) -> dict:
    return json.loads((out / "statistics.manifest.json").read_text())


def _same_bits(a: pd.DataFrame, b: pd.DataFrame) -> None:
    keys = [c for c in a.columns if c not in ("value", "weight_share")]
    a = a.sort_values(keys).reset_index(drop=True)
    b = b.sort_values(keys).reset_index(drop=True)
    assert list(a.columns) == list(b.columns)
    for column in a.columns:
        if a[column].dtype.kind == "f":
            assert (
                a[column].to_numpy().view("i8") == b[column].to_numpy().view("i8")
            ).all(), column
        else:
            assert a[column].astype(str).tolist() == b[column].astype(str).tolist()


class TestFewerLeaves:
    """A regroup takes fewer leaves than its run aggregated, as a reduce
    does, by ``expect`` and ``exclude``."""

    @pytest.mark.parametrize("kind", ["extensive", "ratio"])
    def test_it_is_the_regroup_of_a_run_of_those_leaves(self, setup, kind):
        """It went red with a regroup that took every leaf its run
        aggregated and had no word to take fewer."""
        root = setup["root"]
        states, tree = _aggregate(setup, kind)
        fewer = _regroup(_narrowed(states, root / "fewer")).stats
        # the same leaves, as a run that aggregated no others gives them
        cfg = _run_cfg(setup["states"], tree, root / "only_those", kind)
        cfg["tree"]["expect"] = FEWER
        run_pipeline(MonteCarloPipelineConfig.model_validate(cfg))
        whole = _regroup(_regroup_cfg(root / "only_those", root / "whole")).stats
        _same_bits(fewer, whole)
        assert set(fewer["n_members"]) == {4}

    def test_a_cell_of_exclude_comes_out_and_a_star_is_every_value(self, setup):
        root = setup["root"]
        states, _ = _aggregate(setup, "extensive")
        by_expect = _regroup(_narrowed(states, root / "by_expect"))
        by_exclude = _regroup(
            _narrowed(states, root / "by_exclude", expect=LEVELS, exclude=[("*", "z1")])
        )
        _same_bits(by_expect.stats, by_exclude.stats)
        # the same leaves, so one identity, however they were declared
        assert (
            _manifest(root / "by_expect")["regroup"]["digest"]
            == _manifest(root / "by_exclude")["regroup"]["digest"]
        )

    def test_the_leaves_taken_are_in_what_made_the_statistics(self, setup):
        root = setup["root"]
        states, _ = _aggregate(setup, "extensive")
        _regroup(_regroup_cfg(states, root / "every"))
        _regroup(_narrowed(states, root / "fewer"))
        _regroup(
            _narrowed(
                states, root / "others", expect={**FEWER, "zeppelin": ["z0", "z1"]}
            )
        )
        made = {name: _manifest(root / name) for name in ("every", "fewer", "others")}
        for key in ("statistics_digest",):
            assert len({m[key] for m in made.values()}) == 3
        assert len({m["regroup"]["digest"] for m in made.values()}) == 3
        # a regroup of every leaf is made by what it was made by before
        # the key: the three fields and no other
        every = made["every"]["regroup"]
        assert every["digest"] == leaves.canonical_digest(
            {
                "by": ["iso"],
                "leaves_manifest_content_sha256": every[
                    "leaves_manifest_content_sha256"
                ],
                "weights_sha256": every["weights_sha256"],
            }
        )
        assert "expect" not in every and "n_leaves_aggregated" not in every
        assert every["n_leaves"] == 6

    def test_the_record_says_what_was_declared_and_what_was_taken(self, setup):
        root = setup["root"]
        states, _ = _aggregate(setup, "extensive")
        _regroup(
            _narrowed(states, root / "fewer", expect=LEVELS, exclude=[("k1", "z1")])
        )
        record = _manifest(root / "fewer")["regroup"]
        assert record["expect"] == LEVELS
        assert record["exclude"] == [["k1", "z1"]]
        assert record["n_leaves"] == 5
        assert record["n_leaves_aggregated"] == 6

    def test_a_regroup_that_declares_every_leaf_says_so(self, setup):
        """Its statistics are those of a regroup that declares none, and
        its identity holds the leaves it named."""
        root = setup["root"]
        states, _ = _aggregate(setup, "extensive")
        every = _regroup(_regroup_cfg(states, root / "every")).stats
        named = _regroup(_narrowed(states, root / "named", expect=LEVELS)).stats
        _same_bits(every, named)
        assert (
            _manifest(root / "every")["regroup"]["digest"]
            != _manifest(root / "named")["regroup"]["digest"]
        )

    def test_the_counts_are_written_whatever_the_config_asks(self, setup):
        root = setup["root"]
        states, _ = _aggregate(setup, "extensive")
        asked_for_none = _narrowed(
            states, root / "fewer", stats=_stats(include_n_members=False)
        )
        stats = _regroup(asked_for_none).stats
        assert set(stats["n_members"]) == {4}
        unnamed = _stats(include_n_members=False)
        del unnamed["model_dims"]
        with pytest.raises(
            ValueError, match="2 of the 6 aggregated leaves are not declared"
        ):
            _regroup(_narrowed(states, root / "unnamed", stats=unnamed))

    def test_a_model_weight_is_asked_only_of_the_models_taken(self, setup):
        root = setup["root"]
        states, _ = _aggregate(setup, "extensive")
        table = root / "model_weights.tsv"
        table.write_text("quantile\tmodel\tweight\n1\tz0\t0.25\n1\tz2\t0.75\n")
        weighted = _stats(
            model_weights=str(table),
            model_weight_level="zeppelin",
            quantile_method="inverted_cdf",
        )
        with pytest.raises(ValueError, match="z1"):
            _regroup(_regroup_cfg(states, root / "every", stats=weighted))
        taken = _regroup(_narrowed(states, root / "fewer", stats=weighted))
        assert not taken.stats.empty
        record = _manifest(root / "fewer")["model_weights_record"]
        assert "z1" not in json.dumps(record)

    def test_a_row_with_weight_no_model_taken_takes_is_refused(self, setup):
        """A regroup's members are those of the leaves it takes. So one
        that leaves out a model its table weights is refused, as a reduce
        with that table would be, and one that takes every model is not."""
        root = setup["root"]
        states, _ = _aggregate(setup, "extensive")
        table = root / "model_weights.tsv"
        table.write_text(
            "quantile\tmodel\tweight\n1\tz0\t0.25\n1\tz1\t0.25\n1\tz2\t0.5\n"
        )
        weighted = _stats(
            model_weights=str(table),
            model_weight_level="zeppelin",
            quantile_method="inverted_cdf",
        )
        assert not _regroup(
            _regroup_cfg(states, root / "every", stats=weighted)
        ).stats.empty
        with pytest.raises(
            ValueError,
            match=r"taken by no member: 'z1' with weight 0\.25\.",
        ):
            _regroup(_narrowed(states, root / "fewer", stats=weighted))

    def test_a_leaf_it_does_not_take_is_not_read(self, setup):
        root = setup["root"]
        states, _ = _aggregate(setup, "extensive")
        (states / "leaves" / "k0" / "z1" / "damages.aggregated.parquet").unlink()
        with pytest.raises(ValueError, match="is not the one its leaves manifest"):
            _regroup(_regroup_cfg(states, root / "every"))
        assert not _regroup(_narrowed(states, root / "fewer")).stats.empty

    def test_the_dry_run_says_how_many_leaves_it_takes(self, setup):
        states, _ = _aggregate(setup, "ratio")
        plan = run_regroup(
            RegroupPipelineConfig.model_validate(
                _narrowed(states, setup["root"] / "regrouped")
            ),
            dry_run=True,
        )
        assert plan.lines[0] == (
            "regroup: ratio run of 4 of the 6 leaves it aggregated, 6 targets "
            "into 3 groups by ['iso']"
        )

    def test_exclude_without_expect_is_refused(self, setup):
        states, _ = _aggregate(setup, "extensive")
        cfg = _regroup_cfg(states, setup["root"] / "out")
        cfg["regroup"]["exclude"] = [["k0", "z1"]]
        with pytest.raises(ValueError, match="regroup.expect is not set"):
            RegroupPipelineConfig.model_validate(cfg)

    @pytest.mark.parametrize(
        "expect, exclude, says",
        [
            (
                {"kumquat": ["k0"]},
                [],
                r"regroup.expect keys \['kumquat'\] must match the levels of "
                r"the leaves \['kumquat', 'zeppelin'\] exactly",
            ),
            (
                {"kumquat": ["k0"], "zeppelin": []},
                [],
                "regroup.expect.zeppelin must list at least one value",
            ),
            (
                {"kumquat": ["k0", "k1"], "zeppelin": ["z0", "z9"]},
                [],
                r"2 declared leaves are not in the leaves manifest .* \(first: "
                r"k0/z9\). A regroup can take fewer leaves than were "
                r"aggregated, not more",
            ),
            (LEVELS, [["k0"]], "must have one value per level"),
            (LEVELS, [["k0", "z9"]], "'z9' is not a declared value of level"),
            (LEVELS, [["*", "*"]], "leaves out every leaf"),
        ],
    )
    def test_a_declaration_the_leaves_do_not_bear_is_refused(
        self, setup, expect, exclude, says
    ):
        states, _ = _aggregate(setup, "extensive")
        cfg = _narrowed(states, setup["root"] / "out", expect=expect, exclude=exclude)
        with pytest.raises(ValueError, match=says):
            _regroup(cfg)
        assert not (setup["root"] / "out").exists()


# Temperatures of the three members, made up: 0 over the reference
# years, then one value by mid century and one by its end. With the
# offset of 0.6 and bands of half a degree, z0 and z1 are at 1.5 and z2
# at 2.0 in 2050-2051, and z0 is at 2.0 and z1 and z2 at 3.0 in
# 2080-2081. Nobody is at 4.0.
TEMPERATURES = {"z0": (0.9, 1.4), "z1": (0.9, 2.4), "z2": (1.15, 2.4)}
AT_A_LEVEL = {
    ("2050-2051", 1.5): 4,
    ("2050-2051", 2.0): 2,
    ("2080-2081", 2.0): 2,
    ("2080-2081", 3.0): 4,
}


def _gmst(root: Path, temperatures=TEMPERATURES) -> Path:
    rows = [
        {"zeppelin": member, "year": year, "temp": temp}
        for member, (mid, end) in temperatures.items()
        for year, temp in (
            (2000, 0.0),
            (2001, 0.0),
            (2050, mid),
            (2051, mid),
            (2080, end),
            (2081, end),
        )
    ]
    path = root / "gmst.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _at_levels(gmst: Path, **extra) -> dict:
    """``[stats]`` with warming levels in place of the windows."""
    stats = _stats(quantile_method="inverted_cdf")
    del stats["windows"]
    stats["warming_levels"] = {
        "gmst": str(gmst),
        "member": ["zeppelin"],
        "reference_period": [2000, 2001],
        "offset": 0.6,
        "half_width": 0.25,
        "smoothing": "none, made up",
        "join": "declared",
        "periods": [
            {"gmst_span": list(span), "impact_span": list(span), "levels": LEVELS_AT}
            for span in ((2050, 2051), (2080, 2081))
        ],
    }
    stats.update(extra)
    return stats


LEVELS_AT = [1.5, 2.0, 3.0, 4.0]


def _aggregate_at_levels(setup, kind, tree, gmst, name):
    out = setup["root"] / f"{name}_{kind}_at_levels"
    cfg = _run_cfg(setup[name], tree, out, kind)
    cfg["stats"] = _at_levels(gmst)
    run_pipeline(MonteCarloPipelineConfig.model_validate(cfg))
    return out


class TestWarmingLevels:
    """A regroup takes its periods from a temperature table, as a reduce
    does: each leaf's groups year by year, the mean over a period, and
    the leaves pooled by the level their member has in it."""

    @pytest.mark.parametrize("kind", ["extensive", "ratio"])
    def test_it_gives_what_a_run_aggregated_to_the_countries_gives(self, setup, kind):
        """It went red with warming levels refused for a regroup."""
        root = setup["root"]
        gmst = _gmst(root)
        states, tree = _aggregate(setup, kind)
        result = _regroup(
            _regroup_cfg(
                states,
                root / "regrouped",
                stats=_at_levels(gmst),
                weights={"dir": str(setup["states"]), "weight": "area"},
            )
        )
        got = result.stats
        direct = _aggregate_at_levels(setup, kind, tree, gmst, "countries")
        want = pd.read_parquet(direct / "statistics.parquet")
        pd.testing.assert_frame_equal(got, want, check_exact=True)
        members = got.groupby(["window", "warming_level"])["n_members"].unique()
        assert {k: v.tolist() for k, v in members.items()} == {
            k: [n] for k, n in AT_A_LEVEL.items()
        }
        # the record of the levels is the one the country run wrote
        regrouped = _manifest(root / "regrouped")
        assert (
            regrouped["warming_levels"]
            == json.loads((direct / "statistics.manifest.json").read_text())[
                "warming_levels"
            ]
        )
        assert regrouped["windows"] == ["2050-2051", "2080-2081"]

    def test_the_table_is_in_what_made_the_statistics(self, setup):
        root = setup["root"]
        states, _ = _aggregate(setup, "extensive")
        (root / "other").mkdir()
        tables = {
            "one": _gmst(root),
            # z0 warmer by mid century, and still in the band of 1.5
            "other": _gmst(root / "other", {**TEMPERATURES, "z0": (1.0, 1.4)}),
        }
        made = {}
        for name, gmst in tables.items():
            _regroup(_regroup_cfg(states, root / name, stats=_at_levels(gmst)))
            made[name] = _manifest(root / name)
        sha256 = hashlib.sha256(tables["one"].read_bytes()).hexdigest()
        assert made["one"]["statistics_identity"]["gmst_sha256"] == sha256
        assert made["one"]["statistics_digest"] != made["other"]["statistics_digest"]
        # the same leaves by the same groups
        assert made["one"]["regroup"]["digest"] == made["other"]["regroup"]["digest"]

    def test_fewer_leaves_at_levels_are_the_regroup_of_a_run_of_those(self, setup):
        root = setup["root"]
        gmst = _gmst(root)
        states, tree = _aggregate(setup, "extensive")
        cfg = _narrowed(states, root / "fewer", stats=_at_levels(gmst))
        fewer = _regroup(cfg).stats
        only = _run_cfg(setup["states"], tree, root / "only_those", "extensive")
        only["tree"]["expect"] = FEWER
        run_pipeline(MonteCarloPipelineConfig.model_validate(only))
        whole = _regroup(
            _regroup_cfg(root / "only_those", root / "whole", stats=_at_levels(gmst))
        ).stats
        _same_bits(fewer, whole)
        # z1 is not among them, so 1.5 holds z0 alone by mid century
        at = fewer[(fewer["window"] == "2050-2051") & (fewer["warming_level"] == 1.5)]
        assert set(at["n_bin_members"]) == {1}
        # and the record counts the members of the leaves taken, not the run's
        record = _manifest(root / "fewer")["warming_levels"]
        assert record["n_members"]["2050-2051"] == {"1.5": 1, "2": 1, "3": 0, "4": 0}
        every = _regroup(_regroup_cfg(states, root / "every", stats=_at_levels(gmst)))
        assert set(every.stats["n_bin_members"]) == {1, 2}
        assert _manifest(root / "every")["warming_levels"]["n_members"][
            "2050-2051"
        ] == {"1.5": 2, "2": 1, "3": 0, "4": 0}

    def test_without_warming_levels_the_manifest_has_no_word_of_them(self, setup):
        states, _ = _aggregate(setup, "extensive")
        _regroup(_regroup_cfg(states, setup["root"] / "plain"))
        manifest = _manifest(setup["root"] / "plain")
        assert "warming_levels" not in manifest
        assert "gmst_sha256" not in manifest["statistics_identity"]

    def test_a_member_column_the_leaves_do_not_have_is_refused(self, setup):
        root = setup["root"]
        states, _ = _aggregate(setup, "extensive")
        stats = _at_levels(_gmst(root), sample_dims=["kumquat", "zeppelin", "rcp"])
        stats["warming_levels"]["member"] = ["zeppelin", "rcp"]
        with pytest.raises(
            ValueError,
            match=r"stats.sample_dims \['rcp'\] must be tree levels "
            r"\['kumquat', 'zeppelin'\]",
        ):
            _regroup(_regroup_cfg(states, root / "out", stats=stats))
        assert not (root / "out").exists()

    def test_a_member_with_no_row_in_the_table_is_refused(self, setup):
        root = setup["root"]
        states, _ = _aggregate(setup, "extensive")
        gmst = _gmst(root, {k: v for k, v in TEMPERATURES.items() if k != "z2"})
        with pytest.raises(ValueError, match="have no row in the temperature table"):
            _regroup(_regroup_cfg(states, root / "out", stats=_at_levels(gmst)))
        assert not (root / "out").exists()

    def test_a_country_without_a_year_of_a_period_is_left_out_there(self, setup):
        """u6, all of B3, has no denominator in 2051 in leaf k0/z0, so B
        has a value for one of the two years of 2050-2051 there, and a
        mean over fewer years than the period is another quantity. The
        member is left out at B in that period and the manifest names it.
        0.8.1 refused the table."""
        root = setup["root"]
        tree = _tree(
            root,
            gdp=lambda combo, unit, year: (
                np.nan
                if (combo, unit, year) == (("k0", "z0"), "u6", 2051)
                else 3 + int(unit[1])
            ),
        )
        states, _ = _aggregate(setup, "ratio", tree=tree)
        got = _regroup(
            _regroup_cfg(states, root / "out", stats=_at_levels(_gmst(root)))
        ).stats
        (manifest,) = (root / "out").glob("*.manifest.json")
        record = json.loads(manifest.read_text())["partial_windows"]
        assert record["left_out"] == 1
        ((named,),) = [record["first"]]
        assert named["leaf"] == "k0/z0"
        assert named["window"].startswith("2050-2051 at ")
        assert named["at"] == {"iso": "B"}
        assert (named["years"], named["of"]) == (1, 2)
        apart = {**setup, "root": root / "whole"}
        whole_tree = _tree(
            apart["root"], gdp=lambda combo, unit, year: 3 + int(unit[1])
        )
        whole = _regroup(
            _regroup_cfg(
                _aggregate(apart, "ratio", tree=whole_tree)[0],
                root / "whole" / "out",
                stats=_at_levels(_gmst(root)),
            )
        ).stats
        keys = ["iso", "warming_level", "window", "statistic"]
        both = whole.merge(got, on=keys, suffixes=("_whole", "_got"))
        moved = both["n_members_whole"] != both["n_members_got"]
        assert moved.any()
        assert set(both.loc[moved, "iso"]) == {"B"}
        assert set(both.loc[moved, "window"]) == {"2050-2051"}
        assert (
            both.loc[moved, "n_members_whole"] - both.loc[moved, "n_members_got"] == 1
        ).all()

    def test_the_dry_run_plans_it_and_writes_nothing(self, setup):
        root = setup["root"]
        states, _ = _aggregate(setup, "extensive")
        plan = run_regroup(
            RegroupPipelineConfig.model_validate(
                _regroup_cfg(states, root / "out", stats=_at_levels(_gmst(root)))
            ),
            dry_run=True,
        )
        assert "6 leaves" in plan.summary()
        assert not (root / "out").exists()

    def test_a_table_given_beside_the_config_is_found(self, setup):
        """A relative ``gmst`` resolves against the config's folder, as a
        pipeline config's does."""
        from cil_regionalization.pipelines.regroup import load_regroup_config

        root = setup["root"]
        states, _ = _aggregate(setup, "extensive")
        gmst = _gmst(root)
        manifest = states / "leaves" / "statistics.leaves.manifest.json"
        (root / "regroup.toml").write_text(
            "[regroup]\n"
            f'leaves_manifest = "{manifest.relative_to(root)}"\n'
            'by = ["iso"]\n'
            "[stats]\n"
            'sample_dims = ["kumquat", "zeppelin"]\n'
            'model_dims = ["zeppelin"]\n'
            'time_col = "year"\n'
            'quantile_method = "inverted_cdf"\n'
            'summation = "exact"\n'
            'time_reduction = "window_mean"\n'
            "quantiles = [0.5]\n"
            "[stats.warming_levels]\n"
            f'gmst = "{gmst.name}"\n'
            'member = ["zeppelin"]\n'
            "reference_period = [2000, 2001]\n"
            "offset = 0.6\n"
            "half_width = 0.25\n"
            'smoothing = "none, made up"\n'
            'join = "declared"\n'
            "[[stats.warming_levels.periods]]\n"
            "gmst_span = [2050, 2051]\n"
            "impact_span = [2050, 2051]\n"
            "levels = [1.5, 2.0]\n"
            "[output]\n"
            'dir = "regrouped"\n'
            "[reduce.pandas]\n"
            "memory_gb = 1.0\n"
        )
        cfg = load_regroup_config(root / "regroup.toml")
        assert cfg.stats.warming_levels.gmst == str(gmst.resolve())
        assert cfg.read_paths()["stats.warming_levels.gmst"] == str(gmst.resolve())
        assert cli_main(["pipeline", str(root / "regroup.toml")]) == 0
        written = pd.read_parquet(root / "regrouped" / "statistics.parquet")
        assert sorted(set(written["warming_level"])) == [1.5, 2.0]


def test_a_temperature_table_under_no_declared_root_is_refused(tmp_path):
    raw = _regroup_cfg(
        tmp_path / "run", tmp_path / "out", stats=_at_levels(Path("/data/gmst.csv"))
    )
    raw["roots"] = {"here": str(tmp_path)}
    with pytest.raises(
        ValueError,
        match=r"stats.warming_levels.gmst is /data/gmst.csv, which is under no root",
    ):
        RegroupPipelineConfig.model_validate(raw)


class TestPartialWindows:
    def test_a_country_that_covers_a_window_in_part_is_left_out_there(self, setup):
        """u6, all of B3, has no row in 2051 in leaf k0/z0, so B has a
        value for one of the two years of 2050-2051 there. The member is
        left out at B in that window, where 0.8.1 took 2050 as its mean,
        and the manifest names it."""
        root = setup["root"]
        tree = _tree(root, drop={(("k0", "z0"), "u6", 2051)})
        states, _ = _aggregate(setup, "ratio", tree=tree)
        got = _regroup(_regroup_cfg(states, root / "out")).stats
        (manifest,) = (root / "out").glob("*.manifest.json")
        assert json.loads(manifest.read_text())["partial_windows"] == {
            "left_out": 1,
            "first": [
                {
                    "leaf": "k0/z0",
                    "window": "2050-2051",
                    "at": {"iso": "B"},
                    "years": 1,
                    "of": 2,
                }
            ],
        }
        apart = {**setup, "root": root / "whole"}
        whole = _regroup(
            _regroup_cfg(
                _aggregate(apart, "ratio", tree=_tree(apart["root"]))[0],
                root / "whole" / "out",
            )
        ).stats
        keys = ["iso", "window", "statistic"]
        both = whole.merge(got, on=keys, suffixes=("_whole", "_got"))
        moved = both["n_members_whole"] != both["n_members_got"]
        assert set(map(tuple, both.loc[moved, ["iso", "window"]].values)) == {
            ("B", "2050-2051")
        }
        assert (
            both.loc[moved, "n_members_whole"] - both.loc[moved, "n_members_got"] == 1
        ).all()
