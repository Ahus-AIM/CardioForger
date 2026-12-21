"""Run the Karlsruhe reference heart (data/main-root12): heart stage plus detailed-flow replay.

The repository's default heart is CT case 250 (ct_mesh/whole_model.py); this launcher runs the
Karlsruhe heart only when it is named: --heart karlsruhe.
"""

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_STEPS = 800  # one beat
KARLSRUHE = "karlsruhe"


NO_HEART_MESSAGE = """{prog}: no heart named.
This launcher runs the Karlsruhe reference heart ({data}). The repository's default heart is CT
case 250; to run it:
  uv run python scripts/data_package.py unpack
  uv run python scripts/ct_inputs.py unpack --pack mesh
  uv run python -m cardioforger.components.ct_mesh.whole_model run --output DIR
To run the Karlsruhe heart with this launcher add: --heart karlsruhe
"""


def main():
    # Before any import: libgomp reads the thread counts when it loads, and the stages fork from
    # this process (core/stage_process.py). Fresh memory is very slow with huge pages on this
    # machine (replay preparation 200 s against 4 s), and children inherit the setting.
    for key, value in (
        ("OMP_NUM_THREADS", "2"),
        ("OPENBLAS_NUM_THREADS", "1"),
        ("MKL_NUM_THREADS", "2"),
    ):
        os.environ.setdefault(key, value)
    ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)  # PR_SET_THP_DISABLE; numerics unchanged
    # A shared editable environment can point at another checkout. The frontend
    # and its source manifest must describe the same worktree, regardless of cwd.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from cardioforger.core.artifacts import card_problem
    from cardioforger.core.main_simulation import (
        DEFAULT_PROFILE,
        REFERENCE_DATA_DIR,
        plan_main_simulation,
        run_main_simulation,
    )
    from cardioforger.core.scenarios import (
        DEFAULT_SCENARIO,
        default_output,
        prepare_scenario_electrical,
        prepare_scenario_shape,
        resolve_scenario,
        shape_directory,
        with_shape,
    )

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Each run needs a new output directory. Scenarios and outputs: docs/running.md.",
    )
    parser.add_argument(
        "--heart",
        choices=(KARLSRUHE,),
        help="required: karlsruhe, the reference heart (the default heart is run by the whole-model command)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="new run directory (default runs/<data>/<scenario>)",
    )
    parser.add_argument(
        "--scenario",
        default=DEFAULT_SCENARIO,
        help="scenario NAME[+NAME...] from scenarios/ (default healthy)",
    )
    parser.add_argument(
        "--shape",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="anatomical change KEY=VALUE, repeatable (docs/running.md)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REFERENCE_DATA_DIR,
        help="unpacked heart model (default data/main-root12)",
    )
    parser.add_argument(
        "--fidelity",
        choices=("full", "fast", "heart"),
        help="full (default): heart and 3D flow replay; heart: no flow replay",
    )
    parser.add_argument(
        "--spin-up-beats",
        type=int,
        default=0,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--image-beat",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--steps",
        type=int,
        help="number of 1 ms steps (default 800, one beat)",
    )
    parser.add_argument(
        "--record-detail",
        choices=("economic", "detailed"),
        help="economic (default): 2 ms steps, compact arrays; detailed: 1 ms steps, float64",
    )
    parser.add_argument(
        "--record-interval-ms",
        type=int,
        help="step interval of the economic record in ms (default 2)",
    )
    parser.add_argument("--device", default="cuda:0", help="CUDA device (default cuda:0)")
    parser.add_argument(
        "--strict-invalid-deformation",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--invalid-deformation-limit",
        type=int,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="continue from this checkpoint.pt",
    )
    advanced = parser.add_argument_group()
    advanced.add_argument(
        "--electrical-rest-fork",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    advanced.add_argument(
        "--right-valve-fork",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    advanced.add_argument("--beat-ms", type=int, default=800, help=argparse.SUPPRESS)
    advanced.add_argument("--profile", type=Path, help=argparse.SUPPRESS)
    advanced.add_argument(
        "--numerics-config",
        type=Path,
        help=argparse.SUPPRESS,
    )
    advanced.add_argument(
        "--full-profile",
        type=Path,
        help=argparse.SUPPRESS,
    )
    advanced.add_argument(
        "--spin-up-state",
        type=Path,
        help=argparse.SUPPRESS,
    )
    advanced.add_argument("--fast-profile", type=Path, help=argparse.SUPPRESS)
    advanced.add_argument("--electrical", type=Path, help=argparse.SUPPRESS)
    advanced.add_argument("--initialize-coarse-flow", action="store_true", help=argparse.SUPPRESS)
    advanced.add_argument("--ecg", type=Path, help=argparse.SUPPRESS)
    advanced.add_argument(
        "--coarse-ep",
        type=Path,
        help=argparse.SUPPRESS,
    )
    advanced.add_argument("--source-tree", type=Path, help=argparse.SUPPRESS)
    advanced.add_argument("--source-commit", help=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true", help="print the plan as JSON and exit")
    args = parser.parse_args()
    if args.heart is None:
        parser.exit(2, NO_HEART_MESSAGE.format(prog=parser.prog, data=REFERENCE_DATA_DIR))
    print(f"heart: Karlsruhe reference heart, data {args.data_dir}", file=sys.stderr, flush=True)
    try:
        scenario = with_shape(resolve_scenario(args.scenario), args.shape)
    except ValueError as error:
        parser.error(str(error))
    if args.strict_invalid_deformation and args.invalid_deformation_limit is not None:
        parser.error("--invalid-deformation-limit applies to the default logging policy")
    if args.invalid_deformation_limit is not None and args.invalid_deformation_limit < 0:
        parser.error("--invalid-deformation-limit must not be negative")
    invalid_deformation = {
        "invalid_deformation": "strict" if args.strict_invalid_deformation else "log",
        "invalid_deformation_limit": args.invalid_deformation_limit,
    }
    if not args.dry_run:
        problem = card_problem(args.device)
        if problem:
            parser.error(
                f"the simulation runs on an NVIDIA GPU: {problem}. --dry-run prints the plan "
                "without a card."
            )
    if args.output is None:
        args.output = default_output(args.data_dir, scenario)
    if scenario.shape is not None:
        if (
            args.dry_run
            and not (shape_directory(args.data_dir, scenario) / "shape-variant.json").is_file()
        ):
            print(
                json.dumps(
                    {
                        "scenario": scenario.record(),
                        "shape_data": str(shape_directory(args.data_dir, scenario)),
                        "status": "the launch prepares this shape first; no plan until then",
                    },
                    indent=2,
                )
            )
            return
        args.data_dir = prepare_scenario_shape(args.data_dir, scenario, device=args.device)
    explicit_profile = bool(
        args.profile or args.electrical or args.ecg or args.initialize_coarse_flow
    )
    # The fidelity plan reads the data manifest even for --dry-run; only the earlier
    # single-profile dry run works without the data.
    if not args.data_dir.is_dir() and not (args.dry_run and explicit_profile):
        parser.error(
            f"Prepared data not found: {args.data_dir}. Unpack the Karlsruhe data/main-root12 with "
            "uv run python scripts/data_package.py unpack (docs/running.md)."
        )
    if args.fidelity is None and not args.image_beat and explicit_profile:
        pass  # earlier single-profile heart-only launch below
    else:
        from cardioforger.core.fidelity import plan_fidelity, run_fidelity

        if explicit_profile:
            parser.error("--fidelity/--image-beat choose their own profile and inputs")
        if args.image_beat and (args.steps is not None or args.resume):
            parser.error("--image-beat runs exactly one beat after the spin-up")
        try:
            plan = plan_fidelity(
                args.data_dir,
                args.output,
                fidelity=args.fidelity or "full",
                steps=DEFAULT_STEPS if args.steps is None else args.steps,
                spin_up_beats=args.spin_up_beats,
                image_beat=args.image_beat,
                beat_ms=args.beat_ms,
                coarse_ep=args.coarse_ep,
                device=args.device,
                spin_up_state=args.spin_up_state,
                resume=args.resume,
                electrical_rest_fork=args.electrical_rest_fork,
                numerics_config=args.numerics_config,
                scenario=scenario,
                record_detail=args.record_detail,
                record_interval_ms=args.record_interval_ms,
                profiles={
                    name: path
                    for name, path in (("full", args.full_profile), ("fast", args.fast_profile))
                    if path is not None
                },
                **invalid_deformation,
            )
        except ValueError as error:
            parser.error(str(error))
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return
        if scenario.electrical is not None:
            prepare_scenario_electrical(args.data_dir, scenario)
        _run_stages(run_fidelity, plan, args)
        return
    if args.spin_up_beats:
        parser.error("--spin-up-beats is used with --image-beat")
    if args.full_profile or args.fast_profile:
        parser.error("--full-profile/--fast-profile are used with --fidelity/--image-beat")
    plan = plan_main_simulation(
        args.data_dir,
        args.output,
        steps=1600 if args.steps is None else args.steps,
        device=args.device,
        profile=args.profile or DEFAULT_PROFILE,
        electrical=args.electrical,
        resume=args.resume,
        initialize_coarse_flow=args.initialize_coarse_flow,
        ecg=args.ecg,
        coarse_ep=args.coarse_ep,
        electrical_rest_fork=args.electrical_rest_fork,
        right_valve_fork=args.right_valve_fork,
        numerics_config=args.numerics_config,
        scenario=scenario,
        record_detail=args.record_detail,
        record_interval_ms=args.record_interval_ms,
        **invalid_deformation,
    )
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    if scenario.electrical is not None:
        prepare_scenario_electrical(args.data_dir, scenario)
    _run_stages(run_main_simulation, plan, args)


def _run_stages(run, plan, args):
    """Run the plan and say where the output is."""
    print(f"Output: {args.output} (one log per stage: {args.output}/*.log)", flush=True)
    run(plan, source_tree=args.source_tree, source_commit=args.source_commit)
    print(f"Finished: {args.output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        if not hasattr(error, "stage"):
            raise
        # The stage name and the end of its log are already on stderr (core/stage_process.py).
        sys.exit(f"{error}")
