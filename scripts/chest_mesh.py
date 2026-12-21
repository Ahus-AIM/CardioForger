"""Unpack the chest mesh around the default heart (``bootstrap/chest-s0011``).

    uv run python scripts/chest_mesh.py unpack   # writes data/chest-s0011

``unpack`` needs the unpacked heart model (``scripts/data_package.py unpack``). It checks the
heart fingerprint and writes ``chest-mesh.npz``, ``vessel_mesh.npz``, ``placement.json`` and
``manifest.json``. ``pack`` writes a new package from a chest fit.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardioforger.anatomy import chest_mesh  # noqa: E402
from cardioforger.components.chest_fit import inputs_dir, subject  # noqa: E402
from cardioforger.core.artifacts import artifact_root  # noqa: E402
from cardioforger.core.main_model import REFERENCE_DATA_VERSION  # noqa: E402

# unpack: the heart of the chest in Git (chest_mesh.FITTED_DATA_VERSION); pack of a refit: default
DEFAULT_CASE = ROOT / "data" / chest_mesh.FITTED_DATA_VERSION / "prepared/mechanics/case.npz"
DEFAULT_PACKAGE = ROOT / "bootstrap/chest-s0011"


def _git_head():
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    unpack = commands.add_parser("unpack", help="decode the chest mesh next to the heart")
    unpack.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    unpack.add_argument("--case", type=Path, default=DEFAULT_CASE, help="mechanics case.npz")
    unpack.add_argument("--output", type=Path, default=ROOT / "data/chest-s0011")
    pack = commands.add_parser("pack", help="package the outputs of a chest_fit run")
    pack.add_argument("work", type=Path, help="chest_fit work directory")
    pack.add_argument("package", type=Path, help="output directory of the package")
    pack.add_argument("--page", default="chest-fit.html", help="viewer page name")
    pack.add_argument(
        "--case",
        type=Path,
        default=ROOT / "data" / REFERENCE_DATA_VERSION / "prepared/mechanics/case.npz",
    )
    pack.add_argument(
        "--inputs",
        type=Path,
        default=inputs_dir(),
        help="CHEST_FIT_INPUTS of the run",
    )
    args = parser.parse_args()

    if args.command == "unpack":
        if not args.case.exists():
            raise SystemExit(
                f"{args.case} does not exist: install the data version first "
                "(uv run python scripts/data_package.py unpack)"
            )
        chest = chest_mesh.unpack(args.package, args.case, args.output)
        print(
            f"chest mesh: {len(chest.chest_v_ct)} vertices, {len(chest.tri)} triangles, "
            f"{len(chest.names)} labels; vessel layers {len(chest.vessel_layers)} on "
            f"{chest.n_heart} heart nodes -> {args.output}"
        )
        return 0

    import numpy as np

    placement = json.loads((args.inputs / "placement.json").read_text())
    affine = np.load(args.inputs / "thorax-input/affine.npy")
    shape = np.load(args.inputs / "thorax-input/ct.npy", mmap_mode="r").shape
    ct_grid = {
        "note": f"cropped CADS {subject(args.inputs)['subject']} CT grid: "
        "p_ct_mm = affine @ [i, j, k, 1]",
        "affine": affine.tolist(),
        "shape": list(shape),
    }
    work = args.work.resolve()
    if work.is_relative_to(artifact_root().resolve()):
        work = Path("artifacts") / work.relative_to(artifact_root().resolve())
    provenance = {
        "code_commit": _git_head(),
        "work_dir": str(work),
        "page": args.page,
        "source": "src/cardioforger/components/chest_fit/run.sh",
    }
    manifest = chest_mesh.pack(
        args.work / f"{args.page}.mesh.npz",
        args.work / "final.npz",
        args.work / "vessel_mesh.npz",
        placement,
        args.case,
        ct_grid,
        args.package,
        provenance,
    )
    print(json.dumps({k: manifest[k] for k in ("payload", "counts", "verified")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
