"""The aggregation identity of a file run is what it was before zarr
stores could be read, with the keys added since then on purpose, and a
store run's holds what decides its read. Every leaf footer and leaves
manifest holds a hash of the identity, so a key added to every run sets
every leaf written before apart from its own config. stats.time_col was
added so, and the reason is beside ADDED."""

from __future__ import annotations

import copy
from types import SimpleNamespace

from cil_regionalization.leaves import canonical_digest
from cil_regionalization.pipelines.montecarlo import (
    MonteCarloPipelineConfig,
    _aggregation_identity,
    _config_identity,
)
from tests import ROOTS

ARTIFACT = SimpleNamespace(source_version="source-v1", regions_version="regions-v1")
SHA = {"table": "0" * 64, "manifest": "1" * 64}

_STATS = {
    "sample_dims": ["kumquat", "zeppelin"],
    "model_dims": ["zeppelin"],
    "time_col": "year",
    "quantile_method": "linear",
    "summation": "fast",
    "time_reduction": "window_mean",
    "windows": [[2050, 2051], [2080, 2081]],
    "quantiles": [0.05, 0.95],
}

# the config of the integration tests' parquet tree
FIXTURE = {
    "weights": {"dir": "/nowhere/weights", "weight": "area"},
    "roots": ROOTS,
    "tree": {
        "root": "/nowhere/tree",
        "levels": ["kumquat", "zeppelin"],
        "filename": "damages.parquet",
        "expect": {"kumquat": ["k0", "k1"], "zeppelin": ["z0", "z1", "z2"]},
    },
    "data": {"kind": "extensive", "version": "source-v1", "value_col": "value"},
    "stats": _STATS,
    "output": {"dir": "/nowhere/out"},
}

# the agriculture valued config of the runner comparison
AGVAL = {
    "weights": {"dir": "/nowhere/weights", "weight": "pop"},
    "roots": ROOTS,
    "tree": {
        "root": "/nowhere/tree",
        "levels": ["batch", "rcp", "gcm", "iam", "ssp"],
        "filename": "disaggregated_damages.nc4",
        "expect": {
            "batch": ["batch0"],
            "rcp": ["rcp85"],
            "gcm": ["CCSM4", "surrogate_GFDL-ESM2G_06"],
            "iam": ["high", "low"],
            "ssp": ["SSP3"],
        },
    },
    "data": {
        "format": "netcdf",
        "region_dim": "region",
        "value_col": "wc_no_reallocation",
        "kind": "extensive",
        "version": "world-combo-201710",
        "level_coords": {
            "batch": "batch",
            "rcp": "rcp",
            "gcm": "gcm",
            "iam": "model",
            "ssp": "ssp",
        },
        "axis_values": {"variable": "gdp", "market_level": "trading_partners"},
        "dropped_labels": ["trading_group"],
    },
    "stats": {**_STATS, "sample_dims": ["batch", "gcm"], "model_dims": ["gcm"]},
    "output": {"dir": "/nowhere/out"},
}

# what the two configs hashed to from 3579b9a, before stores were read,
# to 78a02a2
BEFORE = {
    "FIXTURE": "54b71b58ceed11623bd985a1fa3284c4ac0340c7b8b5b9816d8f056a4f8bd902",
    "AGVAL": "bb5e94443f454fdd1157a09bab1a1c0447f7abca4ae2fffd4ec5958882027e9d",
}
# The keys the identity gained after 78a02a2. The aggregate reads
# stats.time_col, so it is in every run's identity, and every hash moved
# with it. data.level_coords, axis_values and dropped_labels decide which
# columns a NetCDF leaf holds, so they are in the identity of a run that
# sets them, as the agval config does.
ADDED = ("time_col", "level_coords", "axis_values", "dropped_labels")
# The keys the identity wrote on every run until 78a02a2, as None where
# the config left them unset, and now writes only where it sets them.
UNSET_LEFT_OUT = (
    "denominator_col",
    "region_dim",
    "region_labels",
    "filename",
    "subtract_filename",
)
PINNED = {
    "FIXTURE": "f93a332d88fae00de789c62df206dab875a9860d2d1ecedb3044703b7a0997d1",
    "AGVAL": "532808f08115c18fd31ab560d869ba82586ffc94e728ae6d3e07ac9f92d58455",
}


def _identity(raw: dict) -> dict:
    cfg = MonteCarloPipelineConfig.model_validate(copy.deepcopy(raw))
    return _aggregation_identity(cfg, ARTIFACT, SHA)


def _digest(raw: dict) -> str:
    return canonical_digest(_identity(raw))


def test_a_file_runs_identity_is_the_one_before_with_the_keys_added():
    """Nothing moved but ADDED, and the keys of UNSET_LEFT_OUT that were
    None. Putting those back as None gives the identity before."""
    for name, raw in (("FIXTURE", FIXTURE), ("AGVAL", AGVAL)):
        identity = _identity(raw)
        before = {k: v for k, v in identity.items() if k not in ADDED}
        before.update({k: None for k in UNSET_LEFT_OUT if k not in identity})
        assert canonical_digest(before) == BEFORE[name]
        assert canonical_digest(identity) == PINNED[name]


def _store(**data) -> dict:
    raw = copy.deepcopy(AGVAL)
    raw["tree"].pop("filename")
    raw["tree"]["store"] = "mortality_damages_{batch}.zarr"
    raw["data"] = {
        "format": "zarr",
        "region_dim": "region",
        "value_col": "monetized_deaths",
        "subtract_col": "monetized_histclim_deaths",
        "kind": "extensive",
        "version": "2019-usd",
        "level_coords": {"iam": "model"},
        **data,
    }
    return raw


def test_a_store_run_that_adds_a_variable_says_so_and_no_other_does():
    """The added variable is in the identity of the run that adds it,
    so its leaves are not those of the run that does not, and a run
    that adds none has the identity it had."""
    plain = _config_identity(MonteCarloPipelineConfig.model_validate(_store()))
    added = _config_identity(
        MonteCarloPipelineConfig.model_validate(_store(add_col="monetized_costs"))
    )
    assert "add_col" not in plain
    assert added == {**plain, "add_col": "monetized_costs"}


def test_a_store_run_holds_its_store_and_its_subtraction():
    identity = _config_identity(MonteCarloPipelineConfig.model_validate(_store()))
    assert "filename" not in identity
    assert identity["store"] == {
        "path": "mortality_damages_{batch}.zarr",
        "coords": {"rcp": "rcp", "gcm": "gcm", "iam": "model", "ssp": "ssp"},
    }
    assert identity["subtract_col"] == "monetized_histclim_deaths"


def test_what_a_level_selects_along_is_in_the_identity():
    """Two store runs that read different coordinates for one level read
    different numbers."""
    one = _digest(_store())
    other = _digest(_store(level_coords={"iam": "scenario"}))
    assert one != other
