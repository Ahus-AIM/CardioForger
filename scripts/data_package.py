"""Unpack the default heart model from ``bootstrap/package``.

    uv run python scripts/data_package.py unpack             # writes data/main-root12
    uv run python scripts/data_package.py pack DATA PACKAGE  # write a new package

``unpack`` rebuilds every file of the data version in about a minute, checks every sha256 and
needs no GPU. The numerical kernels are pinned before NumPy loads (core/numerics.py): the derived
files are bit-exact only under them.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    unpack = commands.add_parser("unpack", help="rebuild the data version from a package")
    unpack.add_argument("--package", type=Path, default=ROOT / "bootstrap/package")
    unpack.add_argument("--output", type=Path, help="default data/<data_version of the package>")
    unpack.add_argument(
        "--workers",
        type=int,
        default=None,
        help="parallel producer processes (default 2, or 1 below 15 GB available; peak "
        "memory 10.9, 12.9 and 16.6 GB for 1, 2 and 6)",
    )
    pack = commands.add_parser("pack", help="write a package of a canonical data version")
    pack.add_argument("data", type=Path)
    pack.add_argument("package", type=Path)
    pack.add_argument("--data-version", required=True, help="name recorded in the package")
    pack.add_argument("--workers", type=int, default=None, help="default as for unpack")
    pack.add_argument("--no-verify", action="store_true", help="skip the unpack check")
    args = parser.parse_args()
    # Before NumPy, SciPy or torch load (the cardioforger package imports them).
    spec = importlib.util.spec_from_file_location(
        "package_numerics", ROOT / "src/cardioforger/core/numerics.py"
    )
    numerics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(numerics)
    reason = numerics.supported()
    if reason:
        raise SystemExit(f"The pinned numerical kernels need an x86-64-v3 CPU: {reason}")
    numerics.pin_environment()
    sys.path.insert(0, str(ROOT / "src"))
    from cardioforger.core import data_package

    if args.command == "unpack":
        index = json.loads((args.package / data_package.INDEX).read_text())
        output = args.output or ROOT / "data" / index["data_version"]
        try:
            report = data_package.unpack(args.package, output, workers=args.workers)
        except FileExistsError as error:
            print(f"data_package.py: {error}", file=sys.stderr)
            return 2
        print(f"Identity matches the package ({report['identity']}): {output}")
        return 0
    data_package.pack(
        args.data,
        args.package,
        data_version=args.data_version,
        workers=args.workers,
        verify=not args.no_verify,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
