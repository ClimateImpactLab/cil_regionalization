"""What the aggregation identity holds. It covers everything that
determines what a run's output says, a name in that output included,
and a key that only some runs set enters only when a run sets it, so
the identity of every other run does not move."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from cil_regionalization.leaves import canonical_digest
from cil_regionalization.pipelines import montecarlo
from cil_regionalization.pipelines.montecarlo import (
    _OPTIONAL_IDENTITY,
    MonteCarloPipelineConfig,
    _aggregation_identity,
    _check_identity,
)
from tests.unit.test_store_identity import AGVAL, ARTIFACT, FIXTURE, SHA, _store

# Optional keys of the identity that no reduce meets, since a reduce
# without weights is refused before its identity is checked, and region_col
# is set only in a run without weights.
UNREACHED = ("weight", "region_col")


def _cfg(raw: dict) -> MonteCarloPipelineConfig:
    return MonteCarloPipelineConfig.model_validate(copy.deepcopy(raw))


def _identity(raw: dict) -> dict:
    cfg = _cfg(raw)
    if cfg.weights is None:
        return _aggregation_identity(cfg, None, None)
    return _aggregation_identity(cfg, ARTIFACT, SHA)


def _without_weights(raw: dict, **data) -> dict:
    raw = copy.deepcopy(raw)
    raw.pop("weights")
    raw["data"].update(data)
    return raw


def test_a_run_without_weights_has_the_identity_without_the_weights_keys():
    """Its hash tells it apart from the weighted run, and no key is
    written as None to do so."""
    weighted, bare = _identity(FIXTURE), _identity(_without_weights(FIXTURE))
    assert "weight" not in bare and "artifact" not in bare
    assert {
        k: v for k, v in weighted.items() if k not in ("weight", "artifact")
    } == bare
    assert canonical_digest(weighted) != canonical_digest(bare)


def test_region_col_enters_only_when_a_run_sets_it():
    """It names the region column of a run without weights, so two runs
    that differ only in it write different statistics."""
    hierid = _identity(_without_weights(AGVAL, region_col="hierid"))
    region = _identity(_without_weights(AGVAL, region_col="region"))
    assert hierid["region_col"] == "hierid"
    assert canonical_digest(hierid) != canonical_digest(region)
    assert "region_col" not in _identity(AGVAL)


@pytest.mark.parametrize("key", ["level_coords", "axis_values", "dropped_labels"])
def test_a_declaration_of_what_a_leaf_holds_enters_when_set(key):
    """Each decides which columns a NetCDF leaf holds. Left unset, the
    coordinate, axis or label is a column of the leaf."""
    assert _identity(AGVAL)[key] == AGVAL["data"][key]
    raw = copy.deepcopy(AGVAL)
    raw["data"].pop(key)
    assert key not in _identity(raw)
    assert key not in _identity(FIXTURE)


def test_time_col_is_in_every_identity():
    """The aggregate reads it in the NetCDF read, a store's read, the
    steps and the joins' check."""
    assert _identity(FIXTURE)["time_col"] == "year"
    assert _identity(_without_weights(FIXTURE))["time_col"] == "year"


def _reduced_over(recorded: dict, raw: dict = AGVAL) -> None:
    cfg = _cfg(raw)
    _check_identity(
        cfg,
        {
            "aggregation": recorded,
            "paths": {
                "weights_dir": cfg.weights.dir,
                "weights_stem": cfg.weights.stem,
                "tree_root": cfg.tree.root,
            },
        },
    )


@pytest.mark.parametrize(
    "key, value",
    [
        ("time_col", "time"),
        ("level_coords", {"iam": "model"}),
        ("axis_values", {"variable": "gdp"}),
        ("dropped_labels", []),
    ],
)
def test_a_reduce_refuses_leaves_aggregated_under_another(key, value):
    recorded = {**_identity(AGVAL), key: value}
    with pytest.raises(ValueError, match=f"aggregated with {key} = "):
        _reduced_over(recorded)


@pytest.mark.parametrize(
    "key", ["time_col", "level_coords", "axis_values", "dropped_labels"]
)
def test_a_reduce_refuses_leaves_whose_identity_lacks_the_key(key):
    """Leaves aggregated before the key was in the identity."""
    recorded = {k: v for k, v in _identity(AGVAL).items() if k != key}
    with pytest.raises(ValueError, match=f"aggregated with {key} = None"):
        _reduced_over(recorded)


@pytest.mark.parametrize("key", ["level_coords", "axis_values", "dropped_labels"])
def test_a_reduce_whose_config_leaves_out_a_declaration_is_refused(key):
    """The leaves were aggregated with it, and the config of the reduce
    does not declare it."""
    raw = copy.deepcopy(AGVAL)
    raw["data"].pop(key)
    with pytest.raises(
        ValueError, match=f"aggregated with {key} = .* the config has None"
    ):
        _reduced_over(_identity(AGVAL), raw)


def _nones(value, at: str = "") -> list[str]:
    """The path of every None in ``value``."""
    if value is None:
        return [at]
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in _nones(v, f"{at}.{k}")]
    if isinstance(value, list):
        return [p for i, v in enumerate(value) for p in _nones(v, f"{at}[{i}]")]
    return []


def _variants() -> list[dict]:
    """Configs that between them set every key of the identity a config
    can leave unset."""
    joined = copy.deepcopy(FIXTURE)
    joined["join"] = [
        {
            "name": "price",
            "path": "/nowhere/price.parquet",
            "format": "parquet",
            "value": "price",
            "keys": {"region": "unit_id", "yr": "year"},
            "at": "source",
        }
    ]
    joined["step"] = [{"op": "multiply", "by": "price", "at": "source"}]
    ratio = copy.deepcopy(FIXTURE)
    ratio["data"].update(kind="ratio", denominator_col="gdp")
    histclim = copy.deepcopy(FIXTURE)
    histclim["tree"]["subtract_filename"] = "histclim.parquet"
    labelled = copy.deepcopy(AGVAL)
    labelled["data"]["region_labels"] = "regions"
    return [
        FIXTURE,
        AGVAL,
        joined,
        ratio,
        histclim,
        labelled,
        _store(),
        _store(add_col="monetized_costs"),
        _without_weights(AGVAL, region_col="hierid"),
    ]


def test_every_key_an_identity_can_lack_is_optional():
    """A key one run's identity has and another's lacks is one a reduce's
    check has to look for when its config lacks it. The set is taken from
    the identities, so the list is pinned both ways. The weights' hashes
    under 'artifact' are compared by hash and not by this check."""
    keys = [set(_identity(raw)) for raw in _variants()]
    lacked = set.union(*keys) - set.intersection(*keys) - {"artifact"}
    assert lacked == set(_OPTIONAL_IDENTITY)


def test_no_value_in_an_identity_is_none():
    """A key a config leaves unset is not written, at any depth, since a
    reduce's check cannot tell None from absent. It went red with
    denominator_col, region_dim, region_labels, filename,
    subtract_filename, a store's subtract_col, a join's reduce, a step's
    operands and the weights' versions written as None."""
    for raw in [*_variants(), _store(subtract_col=None), _without_weights(FIXTURE)]:
        assert _nones(_identity(raw)) == []
    unversioned = SimpleNamespace(source_version=None, regions_version=None)
    assert _nones(_aggregation_identity(_cfg(FIXTURE), unversioned, SHA)) == []


def test_a_key_set_and_the_same_key_unset_differ():
    """Absent against present separates two runs as None against a value
    did, so no two runs come to share an identity."""
    labelled = copy.deepcopy(AGVAL)
    labelled["data"]["region_labels"] = "regions"
    assert "region_labels" not in _identity(AGVAL)
    assert canonical_digest(_identity(labelled)) != canonical_digest(_identity(AGVAL))


@pytest.mark.parametrize("key", sorted(set(_OPTIONAL_IDENTITY) - set(UNREACHED)))
def test_a_reduce_refuses_leaves_that_hold_a_key_its_config_leaves_unset(key):
    """For each optional key a reduce can meet. The config's identity has
    no such key, and the check still finds the difference."""
    raw = _store() if key == "filename" else FIXTURE
    assert key not in _identity(raw)
    recorded = {**_identity(raw), key: "set"}
    with pytest.raises(
        ValueError, match=f"aggregated with {key} = 'set' and the config has None"
    ):
        _reduced_over(recorded, raw)


def test_a_reduce_without_weights_is_refused_before_its_identity_is_checked(
    monkeypatch,
):
    """This is why UNREACHED are covered by nothing else. The day a reduce
    without weights can run, this goes red, and those keys then need a
    test of the check as the others have."""
    assert set(UNREACHED) <= set(_OPTIONAL_IDENTITY)

    def checked(*args, **kwargs):
        raise AssertionError("the identity was checked")

    monkeypatch.setattr(montecarlo, "_check_identity", checked)
    for raw in (
        _without_weights(FIXTURE),
        _without_weights(AGVAL, region_col="hierid"),
    ):
        with pytest.raises(ValueError, match=r"stage 'reduce' needs \[weights\]"):
            montecarlo.run_pipeline(_cfg(raw), stage="reduce")


def test_a_reduce_accepts_leaves_of_its_own_identity():
    _reduced_over(_identity(AGVAL))
