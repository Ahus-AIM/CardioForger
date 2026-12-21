"""Unpack the lung vessel tree (``bootstrap/lung-vessels-s0011``).

    uv run python scripts/lung_vessels.py unpack [--seed N]   # writes data/lung-vessels-s0011

``unpack`` decodes the stored thick vessels, regrows the thin branches (about 2 s, no GPU) and
writes ``lung-vessels.npz``; see ``bootstrap/lung-vessels-s0011/README.md``.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardioforger.anatomy import lung_vessels  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    unpack = commands.add_parser("unpack", help="decode the stored tree and regrow the thin part")
    unpack.add_argument("--package", type=Path, default=ROOT / "bootstrap/lung-vessels-s0011")
    unpack.add_argument("--output", type=Path, default=ROOT / "data/lung-vessels-s0011")
    unpack.add_argument(
        "--seed", type=int, default=None, help="growth seed (default: the manifest's)"
    )
    args = parser.parse_args()
    stored = lung_vessels.load(args.package)
    overrides = {} if args.seed is None else {"seed": args.seed}
    tree = lung_vessels.grow(stored, **overrides)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "lung-vessels.npz",
        points=tree.points,
        radius=tree.radius,
        parent=tree.parent,
        cls=tree.cls,
        origin=tree.origin,
        lung_mask=tree.lung_mask,
        affine=tree.affine,
    )
    (args.output / "manifest.json").write_text(json.dumps(stored.manifest, indent=1))
    print(
        f"lung vessels: {len(stored)} stored + {len(tree) - len(stored)} grown nodes, "
        f"{tree.length_mm() / 1000:.0f} m, {tree.volume_ml():.0f} mL -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
