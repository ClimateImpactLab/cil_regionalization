"""A weight read from a table of one value per source unit, declared in
the config as a raster weight is. Today the crop-area weights are built
by examples/montecarlo/runs/build_crop_weights.py. These describe the
proposed ``[weights.unit_table]`` and fail until it is built.

Layout on the lon/lat plane, as in test_polygon_mode:

    T1 = [0, 4] x [0, 4]      T2 = [4, 8] x [0, 4]
    u1 = [0.5, 1.5] x [0.5, 1.5]   in T1
    u2 = [2.5, 3.5] x [0.5, 1.5]   in T1
    u3 = [5.0, 7.5] x [0.5, 1.5]   in T2
    u4 = [3.5, 4.5] x [2.5, 3.5]   straddles T1 and T2 at lon 4 in two
                                   halves of equal geodesic area

The table gives u1 10, u2 2, u3 6 and u4 8, so u4 brings 4 to each
target. T1 then holds 10, 2 and 4 of 16, and T2 holds 6 and 4 of 10.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from cil_regionalization.backends.local import LocalBackend
from cil_regionalization.config import Config
from cil_regionalization.regions import RegionSet
from cil_regionalization.weights import from_config_list

VALUES = {"u1": 10.0, "u2": 2.0, "u3": 6.0, "u4": 8.0}


@pytest.fixture
def targets(tmp_path: Path) -> Path:
    gdf = gpd.GeoDataFrame(
        {
            "target_id": ["T1", "T2"],
            "geometry": [box(0.0, 0.0, 4.0, 4.0), box(4.0, 0.0, 8.0, 4.0)],
        },
        crs="EPSG:4326",
    )
    path = tmp_path / "targets.parquet"
    gdf.to_parquet(path)
    return path


@pytest.fixture
def units(tmp_path: Path) -> Path:
    gdf = gpd.GeoDataFrame(
        {
            "unit_id": ["u1", "u2", "u3", "u4"],
            "geometry": [
                box(0.5, 0.5, 1.5, 1.5),
                box(2.5, 0.5, 3.5, 1.5),
                box(5.0, 0.5, 7.5, 1.5),
                box(3.5, 2.5, 4.5, 3.5),
            ],
        },
        crs="EPSG:4326",
    )
    path = tmp_path / "units.parquet"
    gdf.to_parquet(path)
    return path


def _table(tmp_path: Path, values: dict, name: str = "crop.csv") -> Path:
    path = tmp_path / name
    pd.DataFrame({"unit_id": list(values), "corn": list(values.values())}).to_csv(
        path, index=False
    )
    return path


def _weight(table: Path, **declared) -> dict:
    unit_table = {
        "path": str(table),
        "keys": {"unit_id": "unit_id"},
        "column": "corn",
        "on_missing": "error",
        "split": "area",
    }
    unit_table.update(declared)
    return {"name": "croparea", "fallback": "nan", "unit_table": unit_table}


def _cfg(targets: Path, units: Path, weights: list[dict], **top) -> Config:
    return Config.model_validate(
        {
            "project": {"name": "unit_table_test"},
            "regions": {
                "path": str(targets),
                "id_fields": ["target_id"],
                "version": "synthetic-targets-v1",
                "on_invalid_geometry": "repair",
            },
            "source": {
                "path": str(units),
                "id_fields": ["unit_id"],
                "version": "synthetic-units-v1",
                "on_invalid_geometry": "repair",
            },
            "weights": weights,
            "backend": {"kind": "local", "coverage": "exact_fraction"},
            "output": {"dir": "unused"},
            "normalization": top.get("normalization", "per_destination"),
        }
    )


def _run(cfg: Config):
    return LocalBackend().compute(
        RegionSet.from_config(cfg.regions), None, from_config_list(cfg.weights), cfg
    )


def _rows(frame: pd.DataFrame) -> dict:
    return {
        (t, u): (w, r, m)
        for t, u, w, r, m in frame[
            ["target_id", "unit_id", "cropareawt", "croparea_raw", "croparea_method"]
        ].itertuples(index=False, name=None)
    }


class TestTheConfig:
    def test_on_missing_has_no_default(self, tmp_path, targets, units):
        """A unit the table lacks has no value, and what that means is
        the declarer's to say, as for a join."""
        weight = _weight(_table(tmp_path, VALUES))
        del weight["unit_table"]["on_missing"]
        with pytest.raises(ValueError, match=r"on_missing.*'error'.*'nan'"):
            _cfg(targets, units, [weight])

    def test_split_has_no_default(self, tmp_path, targets, units):
        """A table holds nothing below a unit, so how a unit that
        straddles targets is shared is an assumption to declare."""
        weight = _weight(_table(tmp_path, VALUES))
        del weight["unit_table"]["split"]
        with pytest.raises(ValueError, match=r"unit_table\.split"):
            _cfg(targets, units, [weight])

    @pytest.mark.parametrize(
        "key, value",
        [
            ("raster", "/tmp/crop.tif"),
            ("table", "project.dataset.table"),
            ("column", "corn"),
            ("kind", "point_sum"),
        ],
    )
    def test_it_takes_nothing_of_a_raster_or_a_bigquery_weight(
        self, tmp_path, targets, units, key, value
    ):
        weight = {**_weight(_table(tmp_path, VALUES)), key: value}
        with pytest.raises(ValueError, match=rf"weights\.croparea.*{key}"):
            _cfg(targets, units, [weight])

    def test_it_needs_polygon_source_units(self, tmp_path):
        """A grid cell has no row in a table of source units."""
        with pytest.raises(ValueError, match=r"unit_table.*\[source\]"):
            Config.model_validate(
                {
                    "project": {"name": "grid"},
                    "regions": {
                        "path": "/tmp/regions.shp",
                        "id_fields": ["hierid"],
                        "on_invalid_geometry": "repair",
                    },
                    "grid": {
                        "mode": "generate",
                        "resolution": 1.0,
                        "offset": "center",
                        "lon_convention": "[-180,180)",
                    },
                    "weights": [_weight(_table(tmp_path, VALUES))],
                    "backend": {"kind": "local", "coverage": "exact_fraction"},
                    "output": {"dir": "/tmp/out"},
                    "normalization": "per_destination",
                }
            )


class TestTheWeights:
    def test_a_unit_s_value_is_its_raw_basis(self, tmp_path, targets, units):
        frame = _run(_cfg(targets, units, [_weight(_table(tmp_path, VALUES))])).frame
        got = _rows(frame)
        want = {
            ("T1", "u1"): (10 / 16, 10.0),
            ("T1", "u2"): (2 / 16, 2.0),
            ("T1", "u4"): (4 / 16, 4.0),
            ("T2", "u3"): (6 / 10, 6.0),
            ("T2", "u4"): (4 / 10, 4.0),
        }
        assert set(got) == set(want)
        for key, (weight, raw) in want.items():
            assert got[key][0] == pytest.approx(weight, rel=1e-12)
            assert got[key][1] == pytest.approx(raw, rel=1e-12)
            assert got[key][2] == "native"

    def test_it_is_what_build_crop_weights_writes(self, tmp_path, targets, units):
        """The script splits a unit's value by the per-source area
        weights of the same geometry and normalizes per destination."""
        table = _table(tmp_path, VALUES)
        area = _run(
            _cfg(targets, units, [{"name": "area"}], normalization="per_source")
        ).frame
        values = pd.read_csv(table)
        merged = area.merge(values, on="unit_id", how="left", validate="many_to_one")
        raw = (
            merged["corn"]
            * merged["areawt"]
            / merged.groupby("unit_id")["areawt"].transform("sum")
        )
        script = merged[["target_id", "unit_id"]].assign(croparea_raw=raw)
        totals = script.groupby("target_id")["croparea_raw"].transform("sum")
        script["cropareawt"] = script["croparea_raw"] / totals.where(totals > 0)

        got = _run(_cfg(targets, units, [_weight(table)])).frame
        keys = ["target_id", "unit_id"]
        pd.testing.assert_frame_equal(
            got[keys + ["cropareawt", "croparea_raw"]]
            .sort_values(keys)
            .reset_index(drop=True),
            script[keys + ["cropareawt", "croparea_raw"]]
            .sort_values(keys)
            .reset_index(drop=True),
            check_exact=False,
            rtol=1e-12,
        )

    def test_a_target_whose_units_are_all_zero_takes_its_fallback(
        self, tmp_path, targets, units
    ):
        """As a raster weight's target with no pixels does, here 'nan'."""
        table = _table(tmp_path, {**VALUES, "u3": 0.0, "u4": 0.0})
        frame = _run(_cfg(targets, units, [_weight(table)])).frame
        t2 = frame[frame["target_id"] == "T2"]
        assert t2["cropareawt"].isna().all()
        assert (t2["croparea_method"] == "nan").all()


class TestAUnitTheTableLacks:
    def test_under_error_it_is_refused_by_name(self, tmp_path, targets, units):
        table = _table(tmp_path, {k: v for k, v in VALUES.items() if k != "u3"})
        with pytest.raises(ValueError, match=r"1 source unit.*u3.*crop\.csv"):
            _run(_cfg(targets, units, [_weight(table)]))

    def test_under_nan_it_has_no_weight_and_is_listed(self, tmp_path, targets, units):
        """Its rows have no weight and a marker of their own, so the
        record tells a unit the table lacks from a target whose total is
        zero, and T2 rests on u4 alone."""
        table = _table(tmp_path, {k: v for k, v in VALUES.items() if k != "u3"})
        result = _run(_cfg(targets, units, [_weight(table, on_missing="nan")]))
        got = _rows(result.frame)
        weight, raw, method = got[("T2", "u3")]
        assert np.isnan(weight) and np.isnan(raw) and method == "missing"
        assert got[("T2", "u4")][0] == pytest.approx(1.0, rel=1e-12)
        record = result.manifest.extra["unit_tables"]["croparea"]
        assert record["missing"] == [["u3"]]


class TestTheTableItself:
    def test_a_duplicated_key_is_refused(self, tmp_path, targets, units):
        path = tmp_path / "crop.csv"
        pd.DataFrame({"unit_id": ["u1", "u1"], "corn": [1.0, 2.0]}).to_csv(
            path, index=False
        )
        with pytest.raises(ValueError, match=r"u1.*more than one row"):
            _run(_cfg(targets, units, [_weight(path)]))

    def test_a_key_of_another_kind_is_refused(self, tmp_path, targets, units):
        path = tmp_path / "crop.csv"
        pd.DataFrame({"unit_id": [1, 2, 3, 4], "corn": [1.0, 2.0, 3.0, 4.0]}).to_csv(
            path, index=False
        )
        with pytest.raises(ValueError, match=r"unit_id.*integer.*string"):
            _run(_cfg(targets, units, [_weight(path)]))

    def test_the_manifest_records_the_table_by_its_hash(self, tmp_path, targets, units):
        table = _table(tmp_path, VALUES)
        manifest = _run(_cfg(targets, units, [_weight(table)])).manifest
        assert (
            manifest.inputs["weight:croparea"]
            == hashlib.sha256(table.read_bytes()).hexdigest()
        )
        record = manifest.extra["unit_tables"]["croparea"]
        assert {k: record[k] for k in ("keys", "column", "split", "on_missing")} == {
            "keys": {"unit_id": "unit_id"},
            "column": "corn",
            "split": "area",
            "on_missing": "error",
        }
        assert record["missing"] == []


class TestTheRulings:
    def test_a_nan_value_is_a_unit_the_table_lacks(self, tmp_path, targets, units):
        """A NaN is the table saying it has no value, as no row does, so
        on_missing decides both. It went red with the key unknown."""
        table = _table(tmp_path, {**VALUES, "u3": float("nan")})
        with pytest.raises(ValueError, match=r"1 source unit.*u3"):
            _run(_cfg(targets, units, [_weight(table)]))
        result = _run(_cfg(targets, units, [_weight(table, on_missing="nan")]))
        assert _rows(result.frame)[("T2", "u3")][2] == "missing"
        assert result.manifest.extra["unit_tables"]["croparea"]["missing"] == [["u3"]]

    def test_rows_for_units_the_layer_lacks_are_counted(self, tmp_path, targets, units):
        """A table may cover more than one geometry vintage."""
        table = _table(tmp_path, {**VALUES, "u9": 1.0, "u8": 2.0})
        result = _run(_cfg(targets, units, [_weight(table)]))
        record = result.manifest.extra["unit_tables"]["croparea"]
        assert record["not_in_layer"] == {"count": 2, "first": [["u8"], ["u9"]]}

    def test_a_zero_is_a_value_and_weighs_zero(self, tmp_path, targets, units):
        """As a raster's zero pixels do, in a target that has others."""
        table = _table(tmp_path, {**VALUES, "u2": 0.0})
        got = _rows(_run(_cfg(targets, units, [_weight(table)])).frame)
        assert got[("T1", "u2")] == (0.0, 0.0, "native")

    def test_per_source_reaches_the_basis_and_says_so(self, tmp_path, targets, units):
        """Each unit is divided by its own total, so the weights are the
        area shares and the table survives in the basis alone."""
        from cil_regionalization.weights import unit_table_notes

        table = _table(tmp_path, VALUES)
        cfg = _cfg(targets, units, [_weight(table)], normalization="per_source")
        (note,) = unit_table_notes(cfg)
        assert "croparea" in note and "basis" in note and "not the weights" in note
        frame = _run(cfg).frame
        u4 = frame[frame["unit_id"] == "u4"]
        assert u4["cropareawt"].to_numpy() == pytest.approx([0.5, 0.5], rel=1e-9)
        assert u4["croparea_raw"].to_numpy() == pytest.approx([4.0, 4.0], rel=1e-9)
        assert unit_table_notes(_cfg(targets, units, [_weight(table)])) == []

    def test_a_relative_path_is_taken_from_the_config(self, tmp_path, targets, units):
        from cil_regionalization.config import load_config
        from cil_regionalization.generate import check_inputs_exist

        _table(tmp_path, VALUES)
        cfg_path = tmp_path / "w.toml"
        cfg_path.write_text(
            f'normalization = "per_destination"\n[project]\nname = "t"\n'
            f'[regions]\npath = "{targets}"\nid_fields = ["target_id"]\n'
            f'version = "v"\non_invalid_geometry = "repair"\n'
            f'[source]\npath = "{units}"\nid_fields = ["unit_id"]\nversion = "v"\n'
            f'on_invalid_geometry = "repair"\n'
            f'[[weights]]\nname = "croparea"\nfallback = "nan"\n'
            f'[weights.unit_table]\npath = "crop.csv"\nkeys = {{ unit_id = "unit_id" }}\n'
            f'column = "corn"\nsplit = "area"\non_missing = "error"\n'
            f'[backend]\nkind = "local"\ncoverage = "exact_fraction"\n'
            f'[output]\ndir = "out"\n'
        )
        cfg = load_config(cfg_path)
        assert cfg.weights[0].unit_table.path == str(tmp_path / "crop.csv")
        assert check_inputs_exist(cfg) == []
        (tmp_path / "crop.csv").unlink()
        assert check_inputs_exist(cfg) == [
            f"weights.croparea.unit_table.path does not exist: {tmp_path / 'crop.csv'}"
        ]


def test_validate_says_a_per_source_table_reaches_the_basis(
    tmp_path, targets, units, capsys
):
    """cilreg validate prints the plan of a weights run, so it is where
    the note belongs. It went red with no note printed."""
    from cil_regionalization.cli import main

    _table(tmp_path, VALUES)
    cfg_path = tmp_path / "w.toml"
    cfg_path.write_text(
        f'normalization = "per_source"\n[project]\nname = "t"\n'
        f'[regions]\npath = "{targets}"\nid_fields = ["target_id"]\n'
        f'version = "v"\non_invalid_geometry = "repair"\n'
        f'[source]\npath = "{units}"\nid_fields = ["unit_id"]\nversion = "v"\n'
        f'on_invalid_geometry = "repair"\n'
        f'[[weights]]\nname = "croparea"\nfallback = "nan"\n'
        f'[weights.unit_table]\npath = "crop.csv"\nkeys = {{ unit_id = "unit_id" }}\n'
        f'column = "corn"\nsplit = "area"\non_missing = "error"\n'
        f'[backend]\nkind = "local"\ncoverage = "exact_fraction"\n'
        f'[output]\ndir = "out"\n'
    )
    assert main(["validate", str(cfg_path)]) == 0
    assert (
        "reaches the basis, croparea_raw, and not the weights"
        in capsys.readouterr().out
    )
