"""Location of the separately distributed welding robot assets and helpers."""
import os
from pathlib import Path

WELDING_CELL_ROOT = Path(os.environ.get(
    "WELDING_CELL_ROOT",
    Path(__file__).resolve().parent.parent / "welding-cell-reconstruction" / "welding7",
)).expanduser().resolve()
