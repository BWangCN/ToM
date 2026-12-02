"""Self-play RL post-training of the attacker and defender VLAs (docs/selfplay_rl_brief.md).

New code only: it imports the existing packages under VLA/ (feint_cr2, feint_def, feint_sim) and changes none of them.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_VLA = str(REPO_ROOT / "VLA")
if _VLA not in sys.path:
    sys.path.insert(0, _VLA)
