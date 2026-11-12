"""Read the LQR weights chosen by scripts/tune_lqr.py (training seeds only)."""
import tomllib
from pathlib import Path

TUNED = Path(__file__).resolve().parent.parent / "configs" / "lqr_tuned.toml"


def tuned_lqr_weights(path=TUNED) -> dict:
    """Weights from configs/lqr_tuned.toml, or {} (default weights) if the file does not exist."""
    if not Path(path).exists():
        return {}
    with open(path, "rb") as fh:
        return dict(tomllib.load(fh)["lqr"])


FILTERED = Path(__file__).resolve().parent.parent / "configs" / "filtered_tuned.toml"


def tuned_filtered(path=FILTERED) -> dict:
    """{'lowpass': {'tau_f': ...}, 'lqg': {'process_std': ...}} from scripts/tune_filtered.py, or {}."""
    if not Path(path).exists():
        return {}
    with open(path, "rb") as fh:
        return tomllib.load(fh)
