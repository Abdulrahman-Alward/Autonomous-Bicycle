"""Import the #51 physics simulator (rwp) from its sibling folder without modifying or installing it."""
import sys
from pathlib import Path

RWP_DIR = Path(__file__).resolve().parents[2] / "reaction_wheel_prototype"

try:
    import rwp  # noqa: F401
except ImportError:
    sys.path.insert(0, str(RWP_DIR))
    import rwp  # noqa: F401
