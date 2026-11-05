"""Shared finite choices for the continuous-time LIF verification pipeline."""

from enum import StrEnum
from typing import Any


class LIFBackend(StrEnum):
    NUMPY = "numpy"
    TORCH = "torch"


class Suite(StrEnum):
    MANIFEST = "manifest"
    SMOKE = "smoke"
    WIDTH = "width"
    BUDGET = "budget"
    ABLATION = "ablation"
    KAPPA = "kappa"
    PER_SAMPLE = "per_sample"
    CROSS_DATASET = "cross_dataset"
    CLEB = "cleb"
    SPARSITY = "sparsity"
    ALL = "all"


class SampleProtocol(StrEnum):
    LIF = "lif"
    PAIRED = "paired"


class LIFMethod(StrEnum):
    EXHAUSTIVE = "exhaustive"
    BNB_NO_BOUND = "bnb_no_bound"
    BNB_ORDERED = "bnb_ordered"
    BNB_UNCOUPLED = "bnb_uncoupled"
    BNB_COUPLED = "bnb_coupled"
    BNB_COUPLED_CACHE = "bnb_coupled_cache"
    BCIBP_ROOT = "bcibp_root"
    LIF_CLEB = "lif_cleb"


VERIFY_METHOD_ORDER = (
    LIFMethod.EXHAUSTIVE,
    LIFMethod.BNB_NO_BOUND,
    LIFMethod.BNB_ORDERED,
    LIFMethod.BNB_UNCOUPLED,
    LIFMethod.BNB_COUPLED,
    LIFMethod.BNB_COUPLED_CACHE,
)
VERIFY_METHODS = frozenset(VERIFY_METHOD_ORDER)

BOUND_METHODS = frozenset({
    LIFMethod.BNB_UNCOUPLED,
    LIFMethod.BNB_COUPLED,
    LIFMethod.BNB_COUPLED_CACHE,
})


class LIFVerdict(StrEnum):
    ROBUST = "robust"
    NOT_ROBUST = "not_robust"
    TIMEOUT = "timeout"
    NUMERICAL_UNKNOWN = "numerical_unknown"
    ERROR = "error"
    UNKNOWN = "unknown"
    SKIP = "skip"


VERIFY_VERDICTS = frozenset({
    LIFVerdict.ROBUST,
    LIFVerdict.NOT_ROBUST,
    LIFVerdict.TIMEOUT,
    LIFVerdict.NUMERICAL_UNKNOWN,
    LIFVerdict.ERROR,
})


def parse_result_row(row: dict[str, Any]) -> dict[str, Any]:
    """Validate choice strings once when a saved JSONL row enters the pipeline."""
    result = row.get("result")
    if not isinstance(result, dict):
        raise ValueError("result row must contain a result object")
    row["suite"] = Suite(row["suite"])
    row["method"] = LIFMethod(row["method"])
    row["sample_protocol"] = SampleProtocol(row["sample_protocol"])
    row["backend"] = LIFBackend(row["backend"])
    result["verdict"] = LIFVerdict(result["verdict"])
    return row
