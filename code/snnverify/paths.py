"""Canonical locations for this repository's data, weights, and run artifacts.

Install the repository in editable mode so moving an executable module never
changes which datasets or checkpoints it uses.
"""
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
MODEL_ROOT = PROJECT_ROOT / "models"
IF_MODEL_ROOT = MODEL_ROOT / "if"
LIF_MODEL_ROOT = MODEL_ROOT / "lif"
ETTFS_MODEL_ROOT = MODEL_ROOT / "ettfs"
LEGACY_MODEL_ROOT = MODEL_ROOT / "legacy_pth"
LOG_ROOT = PROJECT_ROOT / "results" / "log"
BENCHMARK_ROOT = PROJECT_ROOT / "results" / "bench"
EQN_CACHE_ROOT = PROJECT_ROOT / "results" / "cache" / "eqn"
LIF_MANIFEST = PACKAGE_ROOT / "experiments" / "manifests" / "lif_paper.json"
ASSET_MANIFEST = PACKAGE_ROOT / "datasets" / "assets.json"


def model_root_for(run_name: str) -> Path:
    """Return the model-family directory that owns a training run name."""
    if run_name.startswith("lif_"):
        return LIF_MODEL_ROOT
    if run_name.startswith(("ettfs_", "pilot_ettfs_")):
        return ETTFS_MODEL_ROOT
    return IF_MODEL_ROOT
