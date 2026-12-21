"""One command for the detailed resolved-flow replay of a CT-mesh heart run (both hearts).

``cardioforger connected-flow-replay`` with the production replay options of the default stack
(``core/configs/main_simulation_full_stack_v1.json``), the paths taken from the heart run's own
launch receipt, and the one numerical setting a CT heart needs beyond that profile:

    python -m cardioforger.components.ct_mesh.whole_model_replay HEART_RUN --output DIR

``HEART_RUN`` is the heart-stage output directory (it may be a symlink; the receipt
``<HEART_RUN>.main-run.json`` is read next to the path as given, and the source is passed
resolved, because a record opened through a symlink cannot be digested relative to its real
directory). Case, coarse-flow boundaries and leaflet directory are the ``--case``,
``--coarse-flow`` and ``--passive-valves`` of the receipt's coupled stage, so no coordinate,
port list or element is named here: the geometry comes from the case.

Setting beyond the default-heart profile: ``--boundary-iterations`` (``BOUNDARY_ITERATIONS``).
Tolerances, the CFL limit and every guard are the defaults.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from cardioforger.core.main_simulation import DEFAULT_PROFILE, _profile

BOUNDARY_ITERATIONS = 2048


def _option(argv, name):
    return argv[argv.index(name) + 1]


def coupled_stage(receipt):
    stages = [c for c in receipt["commands"] if c.get("stage") == "coupled"]
    if len(stages) != 1:
        raise ValueError("The launch receipt needs exactly one coupled stage")
    return stages[0]["argv"]


def replay_argv(
    heart_run,
    output,
    *,
    receipt=None,
    device="cuda:0",
    start_ms=0.0,
    duration_ms=None,
    boundary_iterations=BOUNDARY_ITERATIONS,
    profile=DEFAULT_PROFILE,
    extra=(),
):
    """Argument vector of the replay of ``heart_run`` (python executable first)."""
    heart_run = Path(heart_run)
    receipt = (
        Path(receipt)
        if receipt is not None
        else heart_run.with_name(heart_run.name + ".main-run.json")
    )
    argv = coupled_stage(json.loads(receipt.read_text()))
    steps = int(_option(argv, "--steps"))
    spec = _profile(profile)["replay"]
    options = dict(spec["options"])
    options.setdefault("field-format", "zarr")
    command = [
        sys.executable,
        "-m",
        "cardioforger.cli",
        "connected-flow-replay",
        "--source",
        str(heart_run.resolve()),
        "--case",
        str((Path(_option(argv, "--case")) / "case.npz").resolve()),
        "--boundary-geometry",
        str(Path(_option(argv, "--coarse-flow")).resolve()),
        "--leaflet-directory",
        str(Path(_option(argv, "--passive-valves")).resolve()),
        "--output",
        str(Path(output).resolve()),
        "--device",
        device,
        "--start-offset-ms",
        f"{start_ms:g}",
        # the record holds frames 0, 2, ..., steps ms; the replay needs a frame after its end stamp
        "--duration-ms",
        f"{(steps - 2 - start_ms if duration_ms is None else duration_ms):g}",
        "--boundary-iterations",
        str(boundary_iterations),
    ]
    for key, value in options.items():
        command.extend((f"--{key}", str(value)))
    command.extend(f"--{flag}" for flag in spec["flags"])
    command.extend(extra)
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("heart_run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, help="default: <heart_run>.main-run.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start-offset-ms", type=float, default=0.0)
    parser.add_argument("--duration-ms", type=float)
    parser.add_argument("--boundary-iterations", type=int, default=BOUNDARY_ITERATIONS)
    parser.add_argument("--dry-run", action="store_true", help="print the command and stop")
    args, extra = parser.parse_known_args(argv)
    command = replay_argv(
        args.heart_run,
        args.output,
        receipt=args.receipt,
        device=args.device,
        start_ms=args.start_offset_ms,
        duration_ms=args.duration_ms,
        boundary_iterations=args.boundary_iterations,
        extra=extra,
    )
    print(" ".join(command), flush=True)
    return 0 if args.dry_run else subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
