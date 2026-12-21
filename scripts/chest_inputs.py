"""Pack, unpack or verify the imaging inputs of a registered chest.

uv run python scripts/chest_inputs.py unpack --chest s0011  # -> data/chest-imaging-s0011
uv run python scripts/chest_inputs.py verify --chest s0011
uv run python scripts/chest_inputs.py pack --chest s0011    # maintainer: artifact root -> Git
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardioforger.anatomy.chest_imaging_pack import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
