"""Unpack or verify the Level 1 inputs (and finished mesh) of one CT case (bootstrap/ct<N>-*).

uv run python scripts/ct_inputs.py unpack --case 250   # -> data/ct250-inputs (about 1 s)
uv run python scripts/ct_inputs.py unpack --case 250 --pack mesh
uv run python scripts/ct_inputs.py verify --case 250
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardioforger.components.ct_mesh.ct_inputs import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
