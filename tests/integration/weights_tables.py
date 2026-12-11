"""A weights table written again in a test, as a build writes one."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from cil_regionalization.manifest import hash_file


def write_table(folder: Path, frame: pd.DataFrame, stem: str = "weights") -> None:
    """``frame`` as the table ``{stem}.parquet`` in ``folder``, with its
    sha256 recorded in the manifest beside it, as a build records it. A
    table written without the second step is one its manifest does not
    describe, which `WeightsArtifact.load` refuses."""
    table = folder / f"{stem}.parquet"
    frame.to_parquet(table, index=False)
    manifest = folder / f"{stem}.manifest.json"
    document = json.loads(manifest.read_text())
    document["outputs"][table.name] = hash_file(table)
    manifest.write_text(json.dumps(document))
