"""A store run refused at a leaf: a declared member that is NaN in every
cell (#18), or whose subtracted variable is (#19). The run stops at the
leaf, both manifests record the refusal and each leaf's outcome, the
message is rendered from the manifest as it was written, and a reduce
over the leaves says the run was refused, at which leaf and why.

The store holds gcms g0, g1, g2 and pad, chunked two along gcm, and pad
holds no value under rcp45, as the padding of the mortality stores
does. In plan order the leaves under rcp45 come first, and pad is the
last gcm."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    run_pipeline,
)
from tests.conftest import needs

from .test_montecarlo_pipeline import _weights_artifact
from .test_zarr_stores import MODELS, _dataset, _raw
from .zarr_stores import write_store

pytestmark = needs("xarray", "zarr")

GCMS = ("g0", "g1", "g2", "pad")
EXPECT = {
    "batch": ["batch0"],
    "rcp": ["rcp45", "rcp85"],
    "gcm": list(GCMS),
    "iam": MODELS,
}
PAD = ["batch0", "rcp45", "pad", "IIASA GDP"]


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    return _weights_artifact(tmp_path, ["T1", "T2"])


def _padded(root: Path, *, histclim_only: bool = False) -> Path:
    """The store, with rcp45 x pad NaN in both variables, or in the
    histclim deaths alone."""
    ds = _dataset(0, gcms=GCMS)
    ds["histclim_deaths"][0, 3] = np.nan
    if not histclim_only:
        ds["deaths"][0, 3] = np.nan
    chunks = (1, 2, 1, 2, 4)
    write_store(
        root / "damages_batch0.zarr",
        ds,
        chunks={"deaths": chunks, "histclim_deaths": chunks},
    )
    return root


def _run(weights_dir, tmp_path, *, n_workers=1, stage="all", exclude=(), **output):
    root = _padded(tmp_path / "stores", **output.pop("store", {}))
    raw = _raw(weights_dir, root, tmp_path / "out", expect=EXPECT)
    raw["run"] = {"n_workers": n_workers}
    raw["tree"]["exclude"] = [list(cell) for cell in exclude]
    raw["output"].update(output)
    cfg = MonteCarloPipelineConfig.model_validate(raw)
    with pytest.raises(ValueError) as error:
        run_pipeline(cfg, stage=stage)
    return str(error.value), tmp_path / "out", raw


def _leaves(out: Path) -> dict:
    return json.loads((out / "leaves" / "statistics.leaves.manifest.json").read_text())


def _counts(document: dict) -> Counter:
    return Counter(entry["outcome"] for entry in document["leaves"])


def test_18_the_run_is_refused_at_the_member(weights_dir, tmp_path):
    """One worker takes the tasks in plan order, two leaves each, and
    stops at the first pad leaf, the second of its task."""
    message, out, _ = _run(weights_dir, tmp_path)
    path = out / "leaves" / "statistics.leaves.manifest.json"
    assert message == (
        "pipeline: the run is refused. leaf batch0/rcp45/pad/IIASA GDP: deaths in "
        "damages_batch0.zarr is NaN in all 8 cells, 2 regions in 4 years. A "
        "declared member holds values, and this one holds none. Leave the member "
        'out with tree.exclude, as the cell ["batch0", "rcp45", "pad", "IIASA '
        'GDP"]. A value in a cell can also be "*", which stands for every value '
        "of its level, so where the whole member is known to hold no values it "
        f"is left out everywhere by one cell. Its manifest, {path}, records 5 "
        "leaves aggregated, 1 refused and 10 not read, and no statistics were "
        "written."
    )
    leaves = _leaves(out)
    assert leaves["complete"] is False
    assert leaves["refused"] == {
        "leaf": PAD,
        "refusal": 18,
        "store": "damages_batch0.zarr",
        "variable": "deaths",
        "cells": 8,
        "nan_cells": 8,
        "regions": 2,
        "years": 4,
    }
    assert _counts(leaves) == {"aggregated": 5, "refused": 1, "not read": 10}
    assert not (out / "statistics.parquet").exists()


def test_in_a_new_folder_a_leaf_is_aggregated_when_its_file_is_there(
    weights_dir, tmp_path
):
    """In a folder no earlier run used, a leaf is aggregated in the
    record when its leaf file is there, and the message counts the
    record's entries."""
    message, out, _ = _run(weights_dir, tmp_path)
    leaves = _leaves(out)
    for entry in leaves["leaves"]:
        there = (out / "leaves" / entry["file"]).exists()
        assert there == (entry["outcome"] == "aggregated"), entry
    said = re.search(r"records (.*), and no statistics", message).group(1)
    counts = _counts(leaves)
    assert said == (
        f"{counts['aggregated']} leaves aggregated, {counts['refused']} refused "
        f"and {counts['not read']} not read"
    )


def test_an_aggregated_leaf_names_the_file_this_run_wrote(weights_dir, tmp_path):
    """By its size and sha256, so a file an earlier run left at the path
    of a leaf this run did not read is told apart. It went red with no
    hash in the entry."""
    _, out, _ = _run(weights_dir, tmp_path)
    for entry in _leaves(out)["leaves"]:
        path = out / "leaves" / entry["file"]
        if entry["outcome"] == "aggregated":
            assert entry["size"] == path.stat().st_size
            assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            assert "size" not in entry and "sha256" not in entry


def test_the_run_manifest_says_what_made_the_leaves(weights_dir, tmp_path):
    """The identity the run was refused under, as the leaves manifest
    holds it, and the version of the document."""
    from cil_regionalization.manifest import STATISTICS_MANIFEST_VERSION

    _, out, _ = _run(weights_dir, tmp_path)
    manifest = json.loads((out / "statistics.manifest.json").read_text())
    leaves = _leaves(out)
    assert manifest["aggregation"] == leaves["aggregation"]
    assert manifest["aggregation_digest"] == leaves["aggregation_digest"]
    assert manifest["manifest_version"] == STATISTICS_MANIFEST_VERSION
    assert "statistics_identity" not in manifest


def test_two_workers_finish_the_tasks_in_flight(weights_dir, tmp_path):
    """The tasks handed out when the run stops finish and are recorded, so
    every leaf aggregated is on disk and no leaf not read is. The pad
    leaf of another task in flight can be refused as well."""
    message, out, _ = _run(weights_dir, tmp_path, n_workers=2)
    leaves = _leaves(out)
    counts = _counts(leaves)
    assert set(counts) <= {"aggregated", "refused", "not read"}
    assert counts["refused"] >= 1
    assert leaves["refused"]["leaf"][2] == "pad"
    assert sum(counts.values()) == 16
    for entry in leaves["leaves"]:
        there = (out / "leaves" / entry["file"]).exists()
        assert there == (entry["outcome"] == "aggregated"), entry
    for outcome, n in counts.items():
        assert f"{n} " in message and outcome in message


def test_both_manifests_record_the_refusal(weights_dir, tmp_path):
    """The run manifest is written although no statistics are, and names
    the leaves manifest, which holds the entries."""
    _, out, _ = _run(weights_dir, tmp_path)
    leaves_path = out / "leaves" / "statistics.leaves.manifest.json"
    manifest = json.loads((out / "statistics.manifest.json").read_text())
    assert manifest["refused"] == _leaves(out)["refused"]
    assert manifest["statistics"] is None
    assert "target_coverage" not in manifest
    assert "leaves" not in manifest
    assert manifest["leaves_manifest"] == f"leaves/{leaves_path.name}"
    assert (
        manifest["leaves_manifest_sha256"]
        == hashlib.sha256(leaves_path.read_bytes()).hexdigest()
    )
    for document in (manifest, _leaves(out)):
        [store] = document["stores"]
        assert store["zarr_format"] == 2 and store["zarr_python"]


def test_a_run_that_writes_no_leaves_holds_the_entries(weights_dir, tmp_path):
    message, out, _ = _run(weights_dir, tmp_path, write_leaves=False)
    path = out / "statistics.manifest.json"
    manifest = json.loads(path.read_text())
    assert manifest["leaves_manifest"] is None
    assert manifest["refused"]["leaf"] == PAD
    assert _counts(manifest) == {"aggregated": 5, "refused": 1, "not read": 10}
    assert f"Its manifest, {path}, records 5 leaves aggregated" in message
    assert not (out / "leaves").exists()


def test_19_the_subtracted_variable_with_no_value(weights_dir, tmp_path):
    message, out, _ = _run(weights_dir, tmp_path, store={"histclim_only": True})
    assert (
        "leaf batch0/rcp45/pad/IIASA GDP: histclim_deaths in damages_batch0.zarr "
        "is NaN in all 8 cells, 2 regions in 4 years, and deaths is not, so the "
        "difference would be NaN everywhere. Leave the member out with "
        "tree.exclude" in message
    )
    refused = _leaves(out)["refused"]
    assert refused["refusal"] == 19
    assert (refused["variable"], refused["value_col"]) == ("histclim_deaths", "deaths")
    assert refused["value_nan_cells"] == 0


def test_the_cell_the_message_names_leaves_the_member_out(weights_dir, tmp_path):
    """The instruction works: the run refused at the first pad leaf is
    refused at the second once the first is left out, and runs once both
    are."""
    cells = []
    for attempt in range(2):
        message, _, _ = _run(weights_dir, tmp_path / str(attempt), exclude=cells)
        cells.append(json.loads(re.search(r"as the cell (\[.*?\])", message).group(1)))
    assert cells == [PAD, ["batch0", "rcp45", "pad", "OECD Env-Growth"]]
    root = _padded(tmp_path / "last" / "stores")
    raw = _raw(weights_dir, root, tmp_path / "last" / "out", expect=EXPECT)
    raw["tree"]["exclude"] = cells
    result = run_pipeline(MonteCarloPipelineConfig.model_validate(raw))
    assert len(result.leaf_reports) == 14


def test_one_cell_with_a_star_leaves_the_member_out(weights_dir, tmp_path):
    """The second way the message names: "*" for the level the member's
    leaves differ on, which a user who knows the member is padding under
    every value of it can declare at once."""
    root = _padded(tmp_path / "stores")
    raw = _raw(weights_dir, root, tmp_path / "out", expect=EXPECT)
    raw["tree"]["exclude"] = [["batch0", "rcp45", "pad", "*"]]
    result = run_pipeline(MonteCarloPipelineConfig.model_validate(raw))
    assert len(result.leaf_reports) == 14


def test_the_rest_of_the_task_is_not_read(weights_dir, tmp_path):
    """pad sits between g0 and g1 in one chunk of three, so its task reads
    g0, pad and g1. The worker stops at pad, and g1 is not read and has
    no leaf file."""
    gcms = ("g0", "pad", "g1")
    ds = _dataset(0, gcms=gcms)
    ds["deaths"][0, 1] = np.nan
    ds["histclim_deaths"][0, 1] = np.nan
    chunks = (1, 3, 1, 2, 4)
    root = tmp_path / "stores"
    write_store(
        root / "damages_batch0.zarr",
        ds,
        chunks={"deaths": chunks, "histclim_deaths": chunks},
    )
    out = tmp_path / "out"
    raw = _raw(weights_dir, root, out, expect={**EXPECT, "gcm": list(gcms)})
    with pytest.raises(ValueError, match=r"records 1 leaf aggregated, 1 refused"):
        run_pipeline(MonteCarloPipelineConfig.model_validate(raw))
    entries = {tuple(e["leaf"][1:]): e for e in _leaves(out)["leaves"]}
    assert entries[("rcp45", "g0", "IIASA GDP")]["outcome"] == "aggregated"
    assert entries[("rcp45", "pad", "IIASA GDP")]["outcome"] == "refused"
    rest = entries[("rcp45", "g1", "IIASA GDP")]
    assert rest["outcome"] == "not read"
    assert not (out / "leaves" / rest["file"]).exists()


class TestReduce:
    """A reduce over the leaves of a refused run says it was refused, at
    which leaf and why, and never that it did not finish."""

    def test_a_refused_run_reads_as_refused(self, weights_dir, tmp_path):
        _, out, raw = _run(weights_dir, tmp_path, stage="aggregate")
        raw["output"].update(stem="reduced", leaves_stem="statistics")
        raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": 1}}
        path = out / "leaves" / "statistics.leaves.manifest.json"
        with pytest.raises(ValueError) as error:
            run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="reduce")
        message = str(error.value)
        assert message.startswith(
            f"the leaves manifest {path} records a run refused at a leaf. leaf "
            "batch0/rcp45/pad/IIASA GDP: deaths in damages_batch0.zarr is NaN in "
            "all 8 cells"
        )
        assert message.endswith(
            "Its leaves are not all there, so they are not reduced. Aggregate "
            "again once the config leaves the member out."
        )
        assert "did not finish" not in message

    def test_a_killed_run_reads_as_today(self, weights_dir, tmp_path):
        """complete false with no refused record is a run that stopped
        before its end."""
        _, out, raw = _run(weights_dir, tmp_path, stage="aggregate")
        path = out / "leaves" / "statistics.leaves.manifest.json"
        document = json.loads(path.read_text())
        document.pop("refused")
        path.write_text(json.dumps(document))
        raw["output"].update(stem="reduced", leaves_stem="statistics")
        raw["reduce"] = {"pandas": {"memory_gb": 1.0, "n_workers": 1}}
        with pytest.raises(
            ValueError, match=r"is incomplete. The run that wrote it did not finish"
        ):
            run_pipeline(MonteCarloPipelineConfig.model_validate(raw), stage="reduce")
