#!/usr/bin/env python3
"""Prepare a data version with continuous anatomical parameters (core/shape_variant.py).

    scripts/prepare_shape_variant.py --base data/main-root12 --output data/lvh --lv-wall-factor 1.5
    scripts/run_main_simulation.py --heart karlsruhe --data-dir data/lvh --output runs/lvh \\
        --scenario healthy

Every factor is continuous and 1 means unchanged; zero offsets mean unchanged. ``--spec FILE`` reads
the same parameters from JSON (flags override it). ``--check`` measures the deformation and its
checks without writing a data version.
"""

import argparse
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    spec_fields = importlib.util.spec_from_file_location(
        "numerics", ROOT / "src/cardioforger/core/numerics.py"
    )
    numerics = importlib.util.module_from_spec(spec_fields)
    spec_fields.loader.exec_module(numerics)
    if numerics.supported() is None:
        numerics.pin_environment()

    sys.path.insert(0, str(ROOT / "src"))
    from cardioforger.core import shape_variant as sv

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--base",
        type=Path,
        required=True,
        help="prepared data to vary (no default heart; the Karlsruhe reference heart is "
        "data/main-root12)",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--spec", type=Path, help="JSON with the ShapeSpec parameters")
    parser.add_argument("--device", default="cuda:0", help="device of the geometry optimization")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--check", action="store_true", help="geometry and checks only")
    for field in dataclasses.fields(sv.ShapeSpec):
        flag = "--" + field.name.replace("_", "-")
        if field.name == "apex_shift_mm":
            parser.add_argument(flag, type=float, nargs=2, default=None)
        else:
            parser.add_argument(flag, type=type(field.default), default=None)
    args = parser.parse_args()
    values = json.loads(args.spec.read_text()) if args.spec else {}
    for field in dataclasses.fields(sv.ShapeSpec):
        value = getattr(args, field.name)
        if value is not None:
            values[field.name] = value
    spec = sv.ShapeSpec.from_dict(values)
    log = lambda message: print(message, flush=True)  # noqa: E731
    if args.check:
        mesh = sv.load_mesh(args.base)
        ep = sv.EpCells.load(args.base)
        x = sv.deform(mesh, spec, device=args.device, log=log, ep=ep)
        report, failed = sv.quality_gate(mesh, x)
        report["ep_inverted_design"] = int((ep.volume_ratio(x, mesh.x) <= 0).sum())
        if report["ep_inverted_design"]:
            failed.append(f"{report['ep_inverted_design']} EP cells inverted in the design state")
        print(json.dumps({"failed": failed, **report}, indent=1, default=float))
        return 1 if failed else 0
    if args.output is None:
        parser.error("--output is required unless --check")
    sv.prepare_shape_variant(
        args.base, args.output, spec, workers=args.workers, device=args.device, log=log
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
