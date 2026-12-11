"""examples/montecarlo/runs/build_crop_weights.py writes crop-area
weights that `WeightsArtifact.load` takes, since it records the sha256 of
each table it writes, as a build of the library does."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd

from cil_regionalization.apply import WeightsArtifact

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "montecarlo"
    / "runs"
    / "build_crop_weights.py"
)


def _script():
    spec = importlib.util.spec_from_file_location("build_crop_weights", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_table_it_writes_is_one_its_manifest_hashes(tmp_path):
    """It went red with the manifest written with no sha256, which
    `WeightsArtifact.load` refuses."""
    script = _script()
    base = tmp_path / "ir_adm1_full"
    base.mkdir()
    pd.DataFrame(
        {
            "gadmid": ["A", "A", "B"],
            "hierid": ["u1", "u2", "u2"],
            "areawt": [1.0, 0.5, 0.5],
        }
    ).to_parquet(base / "weights.parquet", index=False)
    (base / "weights.manifest.json").write_text(
        json.dumps(
            {
                "id_fields": ["gadmid"],
                "source_version": "units-v1",
                "regions_version": "targets-v1",
            }
        )
    )
    areas = pd.DataFrame({"hierid": ["u1", "u2"], **dict.fromkeys(script.CROPS, 2.0)})
    script.build("adm1", areas, "0" * 64, tmp_path, tmp_path / "areas.csv")
    for crop in script.CROPS:
        folder = tmp_path / f"ir_adm1_croparea_{crop}"
        table = folder / "weights.parquet"
        outputs = json.loads((folder / "weights.manifest.json").read_text())["outputs"]
        assert outputs == {
            "weights.parquet": hashlib.sha256(table.read_bytes()).hexdigest()
        }
        assert len(WeightsArtifact.load(folder).frame) == 3
