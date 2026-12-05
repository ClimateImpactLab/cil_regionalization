"""Statistics from a set of aggregated leaves.

The pipeline asks for statistics with a `ReduceRequest`. A backend
decides how to compute them. `pandas_blocks` is the one backend.
"""

from cil_regionalization.reduce.base import (
    CombinedRun,
    LeafPart,
    LeafRequest,
    PandasReduceOptions,
    ReduceBackend,
    ReduceConfig,
    ReduceRequest,
    RegroupSpec,
    get_backend,
)

__all__ = [
    "CombinedRun",
    "LeafPart",
    "LeafRequest",
    "PandasReduceOptions",
    "ReduceBackend",
    "ReduceConfig",
    "ReduceRequest",
    "RegroupSpec",
    "get_backend",
]
