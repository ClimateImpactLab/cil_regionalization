"""Dissolve step: key uniqueness, area conservation, and the loud paths."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

from cil_regionalization.dissolve import (
    LevelSpec,
    dissolve_layer,
    prepare_target_layers,
)


def _pieces() -> gpd.GeoDataFrame:
    """Six non-overlapping pieces in two countries.

    C1 has two level-1 units (a: two pieces, b: one); C2 has one unit of
    three pieces. Total planar area is 6 unit squares by construction.
    """
    return gpd.GeoDataFrame(
        {
            "iso": ["C1", "C1", "C1", "C2", "C2", "C2"],
            "id1": [1, 1, 2, 1, 1, 1],
            "name1": ["Alpha", "Alpha", "Beta", "Gamma", "Gamma", "Gamma"],
            "geometry": [
                box(0, 0, 1, 1),
                box(1, 0, 2, 1),
                box(2, 0, 3, 1),
                box(0, 2, 1, 3),
                box(1, 2, 2, 3),
                box(2, 2, 3, 3),
            ],
        },
        crs="EPSG:4326",
    )


class TestDissolveLayer:
    def test_units_and_unique_keys(self):
        out, report = dissolve_layer(_pieces(), ["iso", "id1"], name_columns=["name1"])
        assert len(out) == 3
        assert not out.duplicated(subset=["iso", "id1"]).any()
        assert report.n_source_features == 6
        assert report.n_units == 3
        named = out.set_index(["iso", "id1"])["name1"]
        assert named.loc[("C1", 1)] == "Alpha"
        assert named.loc[("C2", 1)] == "Gamma"

    def test_area_conserved_within_tolerance(self):
        out, report = dissolve_layer(_pieces(), ["iso", "id1"])
        assert report.source_area == pytest.approx(6.0)
        assert report.dissolved_area == pytest.approx(6.0)
        assert report.area_rel_diff <= report.tolerance

    def test_overlapping_pieces_fail_conservation(self):
        # Two pieces of the same unit overlap by half a square; union
        # keeps 1.5 units where the pieces sum to 2.0. The check must
        # refuse rather than silently absorb the loss.
        gdf = gpd.GeoDataFrame(
            {
                "iso": ["C1", "C1"],
                "id1": [1, 1],
                "geometry": [box(0, 0, 1, 1), box(0.5, 0, 1.5, 1)],
            },
            crs="EPSG:4326",
        )
        with pytest.raises(ValueError, match="not conserved"):
            dissolve_layer(gdf, ["iso", "id1"])

    def test_null_key_raises_naming_offenders(self):
        gdf = _pieces()
        gdf.loc[0, "id1"] = None
        with pytest.raises(ValueError, match="null key"):
            dissolve_layer(gdf, ["iso", "id1"])

    def test_missing_column_raises(self):
        with pytest.raises(ValueError, match="missing columns"):
            dissolve_layer(_pieces(), ["iso", "adm_code"])

    def test_invalid_geometry_repaired_and_counted(self):
        from shapely.geometry import Polygon

        gdf = _pieces()
        bowtie = Polygon([(4, 0), (5, 1), (5, 0), (4, 1)])
        gdf.loc[len(gdf)] = {
            "iso": "C3",
            "id1": 1,
            "name1": "Bow",
            "geometry": bowtie,
        }
        out, report = dissolve_layer(gdf, ["iso", "id1"])
        assert report.n_repaired_geometries == 1
        assert len(out) == 4


class TestPrepareTargetLayers:
    def test_levels_written_with_manifest(self, tmp_path):
        source = tmp_path / "combined.parquet"
        _pieces().to_parquet(source)
        manifest = prepare_target_layers(
            source,
            [
                LevelSpec("adm0", ("iso",), ("name1",)),
                LevelSpec("adm1", ("iso", "id1"), ("name1",)),
            ],
            tmp_path / "targets",
            version="synthetic-combined-v1",
        )
        adm0 = gpd.read_parquet(tmp_path / "targets" / "adm0.parquet")
        adm1 = gpd.read_parquet(tmp_path / "targets" / "adm1.parquet")
        assert len(adm0) == 2
        assert len(adm1) == 3

        on_disk = json.loads(
            (tmp_path / "targets" / "targets.manifest.json").read_text()
        )
        assert on_disk["version"] == "synthetic-combined-v1"
        assert on_disk["n_source_features"] == 6
        assert on_disk["levels"]["adm0"]["n_units"] == 2
        assert on_disk["levels"]["adm1"]["n_units"] == 3
        assert len(on_disk["source_sha256"]) == 64
        assert on_disk["levels"]["adm1"]["area_rel_diff"] <= 1e-6
        assert manifest["levels"]["adm1"]["n_units"] == 3

    def test_each_level_file_by_its_size_and_hash(self, tmp_path):
        """It went red with each file named by its path alone."""
        import hashlib

        from cil_regionalization.manifest import TARGETS_MANIFEST_VERSION

        source = tmp_path / "combined.parquet"
        _pieces().to_parquet(source)
        prepare_target_layers(
            source,
            [LevelSpec("adm0", ("iso",), ("name1",))],
            tmp_path / "targets",
            version="synthetic-combined-v1",
        )
        on_disk = json.loads(
            (tmp_path / "targets" / "targets.manifest.json").read_text()
        )
        level = tmp_path / "targets" / "adm0.parquet"
        assert on_disk["manifest_version"] == TARGETS_MANIFEST_VERSION
        assert on_disk["levels"]["adm0"]["size"] == level.stat().st_size
        assert (
            on_disk["levels"]["adm0"]["sha256"]
            == hashlib.sha256(level.read_bytes()).hexdigest()
        )

    def test_manifest_says_what_machine_and_libraries_made_the_layers(self, tmp_path):
        """It went red with a manifest that named the packages and
        neither Python, the machine, GEOS, PROJ nor GDAL."""
        from cil_regionalization.manifest import collect_environment, python_version

        source = tmp_path / "combined.parquet"
        _pieces().to_parquet(source)
        prepare_target_layers(
            source,
            [LevelSpec("adm0", ("iso",), ("name1",))],
            tmp_path / "targets",
            version="synthetic-combined-v1",
        )
        on_disk = json.loads(
            (tmp_path / "targets" / "targets.manifest.json").read_text()
        )
        assert on_disk["environment"] == collect_environment()
        assert on_disk["python_version"] == python_version()

    def test_shapefile_source_named_file_by_file(self, tmp_path):
        """It went red with the source named by its .shp alone."""
        import hashlib

        folder = tmp_path / "source"
        folder.mkdir()
        source = folder / "combined.shp"
        _pieces().to_file(source)
        (folder / "combined.cpg").unlink()
        (folder / "combined.dbf~").write_bytes(b"an older table")
        (folder / "combined.fgh").write_bytes(b"not a file a reader opens")
        (folder / "other.dbf").write_bytes(b"of another layer")
        prepare_target_layers(
            source,
            [LevelSpec("adm0", ("iso",), ("name1",))],
            tmp_path / "targets",
            version="synthetic-combined-v1",
        )
        on_disk = json.loads(
            (tmp_path / "targets" / "targets.manifest.json").read_text()
        )
        by_name = {entry["file"]: entry for entry in on_disk["source_set"]}
        assert list(by_name) == [
            "combined.shp",
            "combined.shx",
            "combined.dbf",
            "combined.prj",
            "combined.cpg",
        ]
        for name in ("combined.shp", "combined.shx", "combined.dbf", "combined.prj"):
            path = folder / name
            assert by_name[name] == {
                "file": name,
                "size": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        assert by_name["combined.cpg"] == {"file": "combined.cpg", "absent": True}
        assert on_disk["source_not_read"] == ["combined.dbf~", "combined.fgh"]
        assert on_disk["source_sha256"] == by_name["combined.shp"]["sha256"]
        assert on_disk["manifest_version"] == 3

    def test_parquet_source_is_a_set_of_one(self, tmp_path):
        import hashlib

        source = tmp_path / "combined.parquet"
        _pieces().to_parquet(source)
        (tmp_path / "combined.notes.txt").write_text("beside the source")
        prepare_target_layers(
            source,
            [LevelSpec("adm0", ("iso",), ("name1",))],
            tmp_path / "targets",
            version="synthetic-combined-v1",
        )
        on_disk = json.loads(
            (tmp_path / "targets" / "targets.manifest.json").read_text()
        )
        sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
        assert on_disk["source_set"] == [
            {
                "file": "combined.parquet",
                "size": source.stat().st_size,
                "sha256": sha256,
            }
        ]
        assert on_disk["source_not_read"] == ["combined.notes.txt"]
        assert on_disk["source_sha256"] == sha256

    def test_another_format_says_nothing_of_what_was_not_read(self, tmp_path):
        source = tmp_path / "combined.geojson"
        _pieces().to_file(source, driver="GeoJSON")
        (tmp_path / "combined.qmd").write_text("beside the source")
        prepare_target_layers(
            source,
            [LevelSpec("adm0", ("iso",), ("name1",))],
            tmp_path / "targets",
            version="synthetic-combined-v1",
        )
        on_disk = json.loads(
            (tmp_path / "targets" / "targets.manifest.json").read_text()
        )
        assert [entry["file"] for entry in on_disk["source_set"]] == [
            "combined.geojson"
        ]
        assert "source_not_read" not in on_disk

    def test_set_found_whatever_the_case_of_an_extension(self):
        from cil_regionalization.manifest import _shapefile_set

        held, others = _shapefile_set(
            "A.SHP", ["A.SHP", "A.SHX", "A.dbf", "A.DBF~", "B.PRJ"]
        )
        assert held == {
            ".shp": "A.SHP",
            ".shx": "A.SHX",
            ".dbf": "A.dbf",
            ".prj": None,
            ".cpg": None,
        }
        assert others == ["A.DBF~"]

    def test_two_names_for_one_extension_refused(self):
        from cil_regionalization.manifest import _shapefile_set

        with pytest.raises(ValueError, match="a.DBF.*a.dbf"):
            _shapefile_set("a.shp", ["a.shp", "a.shx", "a.dbf", "a.DBF"])

    def test_layer_named_for_a_shapefile_refused(self, tmp_path):
        source = tmp_path / "combined.shp"
        _pieces().to_file(source)
        with pytest.raises(ValueError, match="holds one layer and takes no name"):
            prepare_target_layers(
                source,
                [LevelSpec("adm0", ("iso",), ("name1",))],
                tmp_path / "targets",
                version="synthetic-combined-v1",
                layer="combined",
            )

    def test_source_of_another_size_after_the_read_refused(self, tmp_path, monkeypatch):
        import cil_regionalization.dissolve as dissolve

        source = tmp_path / "combined.shp"
        _pieces().to_file(source)
        table = tmp_path / "combined.dbf"
        real = gpd.read_file

        def reads_while_another_writes(path, **kwargs):
            frame = real(path, **kwargs)
            table.write_bytes(table.read_bytes() + b"a row another program added")
            return frame

        monkeypatch.setattr(dissolve.gpd, "read_file", reads_while_another_writes)
        with pytest.raises(
            ValueError, match=r"combined\.dbf held \d+ bytes before .* and holds \d+"
        ):
            prepare_target_layers(
                source,
                [LevelSpec("adm0", ("iso",), ("name1",))],
                tmp_path / "targets",
                version="synthetic-combined-v1",
            )
        assert not (tmp_path / "targets" / "targets.manifest.json").exists()

    def test_source_without_crs_rejected(self, tmp_path):
        source = tmp_path / "no_crs.parquet"
        bare = gpd.GeoDataFrame(
            _pieces().drop(columns="geometry"),
            geometry=list(_pieces().geometry),
        )
        bare.to_parquet(source)
        with pytest.raises(ValueError, match="no CRS"):
            prepare_target_layers(
                source,
                [LevelSpec("adm0", ("iso",))],
                tmp_path / "targets",
                version="v1",
            )


def _geopackage(folder: Path) -> Path:
    """A GeoPackage of two layers, whose first holds one feature and
    whose second, ``units``, holds the six pieces."""
    folder.mkdir()
    path = folder / "combined.gpkg"
    _pieces().iloc[:1].to_file(path, layer="first", driver="GPKG")
    _pieces().to_file(path, layer="units", driver="GPKG")
    return path


class TestGeoPackageSource:
    LEVELS = [LevelSpec("adm0", ("iso",), ("name1",))]

    def _prepare(self, path, tmp_path, **kwargs):
        return prepare_target_layers(
            path,
            self.LEVELS,
            tmp_path / "targets",
            version="synthetic-combined-v1",
            **kwargs,
        )

    def test_layer_read_recorded_with_its_features(self, tmp_path):
        """It went red with the first layer read, whatever layer held the
        units, and nothing in the manifest to say which."""
        import hashlib

        path = _geopackage(tmp_path / "source")
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self._prepare(path, tmp_path, layer="units")
        on_disk = json.loads(
            (tmp_path / "targets" / "targets.manifest.json").read_text()
        )
        assert on_disk["source_layer"] == {"name": "units", "features": 6}
        assert on_disk["n_source_features"] == 6
        assert on_disk["levels"]["adm0"]["n_units"] == 2
        assert on_disk["source_set"] == [
            {"file": "combined.gpkg", "size": path.stat().st_size, "sha256": sha256},
            {"file": "combined.gpkg-wal", "absent": True},
            {"file": "combined.gpkg-shm", "absent": True},
            {"file": "combined.gpkg-journal", "absent": True},
        ]
        assert on_disk["source_not_read"] == []
        assert on_disk["source_sha256"] == sha256
        # the read wrote nothing beside the file and left its bytes alone
        assert [p.name for p in path.parent.iterdir()] == ["combined.gpkg"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha256

    def test_no_layer_named_refused(self, tmp_path):
        path = _geopackage(tmp_path / "source")
        with pytest.raises(
            ValueError, match=r"no layer is named. It holds \['first', 'units'\]"
        ):
            self._prepare(path, tmp_path)

    def test_layer_it_does_not_hold_refused(self, tmp_path):
        path = _geopackage(tmp_path / "source")
        with pytest.raises(
            ValueError, match=r"has no layer 'unit'. It holds \['first', 'units'\]"
        ):
            self._prepare(path, tmp_path, layer="unit")

    @pytest.mark.parametrize(
        "added, says",
        [
            ("-wal", "write-ahead log and can hold pages that are not in the file"),
            ("-journal", "journal of a write that did not finish"),
            ("-shm", "the log is not there"),
        ],
    )
    def test_file_sqlite_left_beside_it_refused(self, tmp_path, added, says):
        path = _geopackage(tmp_path / "source")
        beside = path.parent / (path.name + added)
        beside.write_bytes(b"left by a writer")
        with pytest.raises(ValueError, match=says) as refusal:
            self._prepare(path, tmp_path, layer="units")
        assert beside.name in str(refusal.value)
        assert "select count(*) from gpkg_contents" in str(refusal.value)
        assert not (tmp_path / "targets" / "targets.manifest.json").exists()

    def test_log_named_before_its_index(self, tmp_path):
        """With the log there, its index does not say the log is gone."""
        path = _geopackage(tmp_path / "source")
        for added in ("-wal", "-shm"):
            (path.parent / (path.name + added)).write_bytes(b"left by a writer")
        with pytest.raises(ValueError, match="write-ahead log") as refusal:
            self._prepare(path, tmp_path, layer="units")
        assert "the log is not there" not in str(refusal.value)

    def test_file_that_comes_to_lie_beside_it_during_the_read_refused(
        self, tmp_path, monkeypatch
    ):
        import cil_regionalization.dissolve as dissolve

        path = _geopackage(tmp_path / "source")
        real = gpd.read_file

        def reads_while_another_writes(source, **kwargs):
            frame = real(source, **kwargs)
            (path.parent / "combined.gpkg-wal").write_bytes(b"another writer's")
            return frame

        monkeypatch.setattr(dissolve.gpd, "read_file", reads_while_another_writes)
        with pytest.raises(
            ValueError,
            match=r"combined\.gpkg-wal was not there before .* is there after",
        ):
            self._prepare(path, tmp_path, layer="units")
        assert not (tmp_path / "targets" / "targets.manifest.json").exists()

    def test_read_that_gives_fewer_features_than_the_layer_holds_refused(
        self, tmp_path, monkeypatch
    ):
        import cil_regionalization.dissolve as dissolve

        path = _geopackage(tmp_path / "source")
        real = gpd.read_file
        monkeypatch.setattr(
            dissolve.gpd, "read_file", lambda source, **kw: real(source, **kw).iloc[:5]
        )
        with pytest.raises(ValueError, match="holds 6 features and the read gave 5"):
            self._prepare(path, tmp_path, layer="units")

    def test_sqlite_file_the_real_thing_leaves_refused(self, tmp_path):
        """A write-ahead log as SQLite itself leaves it, not a stand-in:
        a writer that committed and was not closed."""
        import sqlite3

        path = _geopackage(tmp_path / "source")
        writer = sqlite3.connect(path)
        try:
            writer.execute("pragma journal_mode=wal").fetchone()
            writer.execute("pragma wal_autocheckpoint=0")
            writer.execute("create table left_open (x)")
            writer.commit()
            assert (path.parent / "combined.gpkg-wal").exists()
            with pytest.raises(ValueError, match="write-ahead log"):
                self._prepare(path, tmp_path, layer="units")
        finally:
            writer.close()


class TestDropQuery:
    def test_drop_recorded_in_manifest(self, tmp_path):
        # An overlapping duplicate piece breaks conservation; a declared
        # exclusion removes it, and the manifest records the decision.
        import pandas as pd

        scrap = gpd.GeoDataFrame(
            {
                "iso": ["C1"],
                "id1": [9],
                "name1": ["Scrap"],
                "geometry": [box(0.2, 0.2, 0.8, 0.8)],  # inside (C1, 1)
            },
            crs="EPSG:4326",
        )
        gdf = pd.concat([_pieces(), scrap], ignore_index=True)
        source = tmp_path / "with_scrap.parquet"
        gdf.to_parquet(source)

        # The scrap is its own (C1, 9) unit at adm1, so adm1 conserves;
        # only the adm0 union collapses the duplicated area.
        levels = [
            LevelSpec("adm1", ("iso", "id1")),
            LevelSpec("adm0", ("iso",)),
        ]
        with pytest.raises(ValueError, match="not conserved"):
            prepare_target_layers(source, levels, tmp_path / "t1", version="v1")

        manifest = prepare_target_layers(
            source,
            levels,
            tmp_path / "t2",
            version="v1",
            drop_query="iso == 'C1' and id1 == 9",
        )
        assert manifest["n_dropped_features"] == 1
        assert manifest["drop_query"] == "iso == 'C1' and id1 == 9"
        assert manifest["levels"]["adm0"]["n_units"] == 2
        assert manifest["levels"]["adm1"]["n_units"] == 3

    def test_stale_drop_query_raises(self, tmp_path):
        source = tmp_path / "clean.parquet"
        _pieces().to_parquet(source)
        with pytest.raises(ValueError, match="matched no features"):
            prepare_target_layers(
                source,
                [LevelSpec("adm0", ("iso",))],
                tmp_path / "t",
                version="v1",
                drop_query="iso == 'ZZ'",
            )


class TestRepair:
    def test_repair_applied_and_recorded(self, tmp_path):
        source = tmp_path / "blank_key.parquet"
        frame = _pieces()
        # One feature lost its id1; the repair restores it from evidence.
        frame.loc[1, "id1"] = 0
        frame.to_parquet(source)

        def fix(gdf):
            gdf = gdf.copy()
            gdf.loc[gdf["id1"] == 0, "id1"] = 1
            return gdf

        record = {"name": "restore id1 on one feature", "rows": 1}
        manifest = prepare_target_layers(
            source,
            [LevelSpec("adm1", ("iso", "id1"), ("name1",))],
            tmp_path / "targets",
            version="v1",
            repair=fix,
            repair_record=record,
        )
        assert manifest["repair"] == record
        assert manifest["levels"]["adm1"]["n_units"] == 3
        on_disk = json.loads(
            (tmp_path / "targets" / "targets.manifest.json").read_text()
        )
        assert on_disk["repair"] == record

    def test_repair_without_record_refused(self, tmp_path):
        source = tmp_path / "clean.parquet"
        _pieces().to_parquet(source)
        with pytest.raises(ValueError, match="recorded account"):
            prepare_target_layers(
                source,
                [LevelSpec("adm0", ("iso",))],
                tmp_path / "t",
                version="v1",
                repair=lambda g: g,
            )
        with pytest.raises(ValueError, match="recorded account"):
            prepare_target_layers(
                source,
                [LevelSpec("adm0", ("iso",))],
                tmp_path / "t",
                version="v1",
                repair_record={"name": "phantom"},
            )

    def test_repair_may_not_change_feature_count(self, tmp_path):
        source = tmp_path / "clean.parquet"
        _pieces().to_parquet(source)
        with pytest.raises(ValueError, match="feature count"):
            prepare_target_layers(
                source,
                [LevelSpec("adm0", ("iso",))],
                tmp_path / "t",
                version="v1",
                repair=lambda g: g.head(3),
                repair_record={"name": "bad", "rows": 3},
            )
