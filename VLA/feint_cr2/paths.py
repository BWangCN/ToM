"""Locations for the Cosmos-Reason2 reasoning VLA. Absolute paths; env vars override."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VLA_ROOT = REPO_ROOT / "VLA"
ALPAMAYO_COMMIT = "36aeb4c5938cbc2eb2aed33b22434773da4ab639"
BACKBONE_ID = "nvidia/Cosmos-Reason2-2B"


def _env(name, default):
    return Path(os.environ.get(name, default)).expanduser().resolve()


DATASET_ROOT = _env("FEINT_DATASET_ROOT", REPO_ROOT / "data/feint-sim-vla-extract/feint-sim-vla-v1.6.0-2026-10-24")
CACHE_ROOT = _env("FEINT_CR2_CACHE", VLA_ROOT / "cr2_data")
OUTPUTS_ROOT = _env("FEINT_OUTPUTS", VLA_ROOT / "outputs")
_local_backbone = VLA_ROOT / "checkpoints" / "Cosmos-Reason2-2B"
BACKBONE = os.environ.get("FEINT_CR2_BACKBONE") or (
    str(_local_backbone) if (_local_backbone / "config.json").exists() else BACKBONE_ID)
