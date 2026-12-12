"""`WeightsArtifact.load` takes a table only if it hashes to the sha256
its manifest records for it, under the table's own name. A build writes
the table and then the manifest, each in place, so one that stops
between the two leaves a table beside a manifest that describes another.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from cil_regionalization.apply import WeightsArtifact
from tests.integration.test_montecarlo_pipeline import _weights_artifact


@pytest.fixture
def built(tmp_path: Path) -> Path:
    return _weights_artifact(tmp_path, ["T1", "T2"])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _written_again(table: Path) -> None:
    """The same rows in another compression, so the bytes differ."""
    pd.read_parquet(table).to_parquet(table, index=False, compression="gzip")


class TestTheTableItsManifestHashes:
    def test_a_table_as_a_build_wrote_it_loads(self, built):
        assert len(WeightsArtifact.load(built).frame) > 0

    def test_a_table_written_again_under_the_old_manifest_is_refused(self, built):
        """It went red with the table never compared with its manifest."""
        table, manifest = built / "weights.parquet", built / "weights.manifest.json"
        recorded = json.loads(manifest.read_text())["outputs"]["weights.parquet"]
        _written_again(table)
        with pytest.raises(ValueError) as refused:
            WeightsArtifact.load(built)
        assert str(refused.value) == (
            f"weights table {table} hashes to {_sha256(table)}, and its manifest "
            f"{manifest} records {recorded} for it. No setting loads a table its "
            f"manifest does not describe. Write the table and its manifest again "
            f"together, by building the weights or by fetching them."
        )

    @pytest.mark.parametrize(
        "outputs",
        [{}, {"ir_adm1_per_source.parquet": "0" * 64}],
        ids=["none", "under_another_name"],
    )
    def test_a_manifest_with_no_sha256_under_the_table_s_name_is_refused(
        self, built, outputs
    ):
        """A sha256 under another name is not one for this table, whatever
        else the manifest records. It went red with the table never
        compared with its manifest."""
        manifest = built / "weights.manifest.json"
        document = json.loads(manifest.read_text())
        manifest.write_text(json.dumps({**document, "outputs": outputs}))
        with pytest.raises(ValueError) as refused:
            WeightsArtifact.load(built)
        assert str(refused.value) == (
            f"weights manifest {manifest} records no sha256 for weights.parquet "
            f"(outputs: {sorted(outputs)}), so the table beside it cannot be "
            f"checked. No setting loads a table its manifest does not hash. Build "
            f"the weights again, and the manifest records it."
        )

    def test_a_table_under_another_stem_is_checked_under_that_name(
        self, built, tmp_path
    ):
        folder = tmp_path / "under_a_stem"
        folder.mkdir()
        document = json.loads((built / "weights.manifest.json").read_text())
        document["outputs"] = {"adm1.parquet": document["outputs"]["weights.parquet"]}
        (folder / "adm1.manifest.json").write_text(json.dumps(document))
        shutil.copy(built / "weights.parquet", folder / "adm1.parquet")
        assert len(WeightsArtifact.load(folder, stem="adm1").frame) > 0
        _written_again(folder / "adm1.parquet")
        with pytest.raises(ValueError, match=r"adm1.parquet hashes to"):
            WeightsArtifact.load(folder, stem="adm1")

    def test_a_table_on_gs_is_checked_as_a_local_one_is(
        self, built, tmp_path, monkeypatch
    ):
        bucket = tmp_path / "bucket"
        shutil.copytree(built, bucket / "b" / "w")

        class GCSFileSystem:
            def open(self, uri, mode="rb"):
                return open(bucket / uri.removeprefix("gs://"), mode)

        module = types.ModuleType("gcsfs")
        module.GCSFileSystem = GCSFileSystem
        monkeypatch.setitem(sys.modules, "gcsfs", module)
        assert len(WeightsArtifact.load("gs://b/w").frame) > 0
        _written_again(bucket / "b" / "w" / "weights.parquet")
        with pytest.raises(ValueError, match=r"weights table gs://b/w/weights.parquet"):
            WeightsArtifact.load("gs://b/w")


class TestOneRead:
    """A load reads the table and its manifest once each, so what it
    hashes is what it parses."""

    @staticmethod
    def _loaded(built: Path):
        from cil_regionalization.pipelines import montecarlo

        return montecarlo._load_artifact(str(built), "weights")

    def test_a_table_replaced_between_its_hash_and_its_parse_is_not_what_loads(
        self, built, monkeypatch
    ):
        """It went red with the load refused, the weights having changed
        while they were being loaded."""
        table, manifest = built / "weights.parquet", built / "weights.manifest.json"
        hashes = {"table": _sha256(table), "manifest": _sha256(manifest)}
        frame = pd.read_parquet(table)
        real, replaced = pd.read_parquet, []

        def read_parquet(source, *args, **kwargs):
            if not replaced:
                replaced.append(table.read_bytes())
                frame.iloc[::-1].to_parquet(table, index=False)
            return real(source, *args, **kwargs)

        monkeypatch.setattr(pd, "read_parquet", read_parquet)
        artifact, found = self._loaded(built)
        monkeypatch.undo()
        assert replaced and table.read_bytes() != replaced[0]
        assert found == hashes
        pd.testing.assert_frame_equal(artifact.frame, frame)

    def test_each_file_replaced_as_soon_as_it_is_read_changes_nothing(
        self, built, monkeypatch
    ):
        """A second read of either file, to hash it or to parse it, would
        meet other bytes. It went red with no read of a file to follow."""
        from cil_regionalization import apply

        table, manifest = built / "weights.parquet", built / "weights.manifest.json"
        hashes = {"table": _sha256(table), "manifest": _sha256(manifest)}
        frame = pd.read_parquet(table)
        real, read = apply._read_bytes, []

        def read_bytes(location):
            found = real(location)
            read.append(Path(location).name)
            Path(location).write_bytes(b"not what was read")
            return found

        monkeypatch.setattr(apply, "_read_bytes", read_bytes)
        artifact, found = self._loaded(built)
        assert sorted(read) == ["weights.manifest.json", "weights.parquet"]
        assert found == hashes
        pd.testing.assert_frame_equal(artifact.frame, frame)
