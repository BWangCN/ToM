"""Where things live. Every path is absolute and can be overridden with an environment variable."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VLA_ROOT = REPO_ROOT / "VLA"


def _env(name, default):
    return Path(os.environ.get(name, default)).expanduser().resolve()


DATASET_ROOT = _env("FEINT_DATASET_ROOT", REPO_ROOT / "data/feint-sim-vla-extract/feint-sim-vla-v1.6.0-2026-10-24")
LEROBOT_DATA_ROOT = _env("FEINT_LEROBOT_DATA", VLA_ROOT / "lerobot_data")
OUTPUTS_ROOT = _env("FEINT_OUTPUTS", VLA_ROOT / "outputs")
PI05_BASE = _env("FEINT_PI05_BASE", VLA_ROOT / "checkpoints/pi05_base_a538eb27")
SIM_CODE_ZIP = DATASET_ROOT / "code/feint-sim-1.6.0-ea7ee99.zip"
