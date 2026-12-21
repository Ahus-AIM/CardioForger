"""CardioForger: GPU heart simulation and synthetic CT, MR and ultrasound of saved beats."""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

from cardioforger.core.hashing import file_sha256


def main(argv=None):
    if os.environ.get("CARDIOFORGER_LOADED_MODULES"):
        from cardioforger.core.setup_cache import record_loaded_modules

        record_loaded_modules(os.environ["CARDIOFORGER_LOADED_MODULES"])
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ecg_prepare = commands.add_parser(
        "ecg-prepare", help="ECG weights for other electrode positions"
    )
    for flag in ("electrical-prepared", "feedback-prepared", "output"):
        ecg_prepare.add_argument("--" + flag, type=Path, required=True)
    ecg_configuration = ecg_prepare.add_mutually_exclusive_group(required=True)
    ecg_configuration.add_argument("--config", type=Path)
    ecg_configuration.add_argument("--illustrative-uncalibrated", action="store_true")

    connected = commands.add_parser(
        "connected-flow-replay",
        help="3D blood flow of a saved beat",
    )
    from cardioforger.flow.connected_flow_replay import (
        add_arguments as connected_arguments,
    )

    connected_arguments(connected)

    connected_video = commands.add_parser(
        "connected-flow-video", help="video of a saved beat with its 3D flow"
    )
    from cardioforger.diagnostics.connected_flow_video import (
        add_arguments as connected_video_arguments,
    )

    connected_video_arguments(connected_video)
    imaging = commands.add_parser(
        "render-imaging", help="CT, MR and ultrasound jobs from one JSON request"
    )
    from cardioforger.imaging.runner import add_arguments as imaging_arguments

    imaging_arguments(imaging)
    generate_us = commands.add_parser("generate-us-view", help="named echo views in a chest model")
    from cardioforger.imaging.us.generate_view import add_arguments as us_view_arguments

    us_view_arguments(generate_us)
    fit_anatomy = commands.add_parser(
        "fit-anatomy", help="fast fit of the simulated heart into a chest asset (model v2)"
    )
    from cardioforger.anatomy.fit import add_arguments as fit_anatomy_arguments

    fit_anatomy_arguments(fit_anatomy)
    vessel_flow = commands.add_parser(
        "vessel-flow",
        help="post hoc prescribed blood flow of the vessels outside the heart (layered model)",
    )
    from cardioforger.anatomy.vessel_flow import (
        add_arguments as vessel_flow_arguments,
    )

    vessel_flow_arguments(vessel_flow)

    render_ct = commands.add_parser("render-ct", help="synthetic CT of a saved beat")
    from cardioforger.imaging.cli import add_arguments as render_ct_arguments

    render_ct_arguments(render_ct)
    render_mr = commands.add_parser("render-mr", help="synthetic cine MR of a saved beat")
    from cardioforger.imaging.cli import add_mr_arguments as render_mr_arguments

    render_mr_arguments(render_mr)
    render_us = commands.add_parser("render-us", help="synthetic ultrasound of a saved beat")
    from cardioforger.imaging.us.cli import add_arguments as render_us_arguments

    render_us_arguments(render_us)

    from cardioforger.core.simulate_defaults import (
        EXECUTION_DEFAULTS,
        REFERENCE_DEFAULTS,
    )

    run = commands.add_parser(
        "simulate",
        description="One simulation stage. scripts/run_main_simulation.py builds the argument "
        "list for the default heart (see --dry-run); the common options are listed here.",
        help="one simulation stage; scripts/run_main_simulation.py runs the stages of a beat",
    )
    setup = run.add_argument_group()
    experimental = run.add_argument_group()
    for flag in ("case", "electrical", "mapping", "settings", "output"):
        run.add_argument(
            "--" + flag,
            type=Path,
            required=True,
            help={
                "--case": "prepared mechanics directory",
                "--electrical": "prepared electrical directory",
                "--mapping": "prepared mechanics-to-electrical mapping directory",
                "--settings": "circulation and material settings file",
                "--output": "new run directory",
                "--feedback": "prepared feedback directory",
                "--ecg": "ECG weights directory; records the 12-lead ECG",
                "--ecg-output": "ECG output directory (default <output>/ecg)",
                "--steps": "number of mechanical steps",
                "--device": "CUDA device (default cuda:0)",
                "--checkpoint-every": "write a checkpoint every N steps",
                "--export-every": "save every Nth step",
                "--record-detail": "economic: compact arrays; detailed: float64 arrays",
                "--resume": "continue from this checkpoint.pt",
                "--numerics-config": "JSON file with solver settings",
            }.get("--" + flag, argparse.SUPPRESS),
        )
    setup.add_argument("--ecg", type=Path, help="ECG weights directory; records the 12-lead ECG")
    setup.add_argument(
        "--ecg-output", type=Path, help="ECG output directory (default <output>/ecg)"
    )
    setup.add_argument("--ecg-sample-ms", type=float, default=1, help=argparse.SUPPRESS)
    setup.add_argument(
        "--ecg-precision", choices=("float64", "float32"), default="float64", help=argparse.SUPPRESS
    )
    setup.add_argument(
        "--passive-valves",
        type=Path,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--initialize-passive-valves",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--passive-valve-backend",
        choices=("auto", "eager", "cuda_graph", "cuda_graph_guarded"),
        default="cuda_graph_guarded",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--passive-valve-graph-warmups",
        type=int,
        choices=(1, 2),
        default=2,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--allow-passive-valve-parameter-change",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--passive-valve-forcing",
        choices=("held_endpoint", "midpoint"),
        default="held_endpoint",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--passive-valve-wall-search",
        choices=("reference", "cuda"),
        default="reference",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--passive-valve-wall-pair-capacity", type=int, default=16, help=argparse.SUPPRESS
    )
    experimental.add_argument("--contact-penalty-profile", type=Path, help=argparse.SUPPRESS)
    experimental.add_argument(
        "--allow-contact-penalty-change", action="store_true", help=argparse.SUPPRESS
    )
    setup.add_argument(
        "--systemic-venous-resistance",
        type=float,
        help=argparse.SUPPRESS,
    )
    setup.add_argument(
        "--right-valve-inertia-coefficient",
        type=float,
        default=6.28,
        help=argparse.SUPPRESS,
    )
    from cardioforger.coupling.right_shell_methods import RIGHT_SHELL_INTEGRATORS

    experimental.add_argument(
        "--right-shell-integrator",
        choices=RIGHT_SHELL_INTEGRATORS,
        help=argparse.SUPPRESS,
    )
    setup.add_argument(
        "--contact-minimum-cosine",
        type=float,
        default=0.0,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--allow-hemodynamic-tuning-change", action="store_true", help=argparse.SUPPRESS
    )
    setup.add_argument("--coarse-flow", type=Path, help=argparse.SUPPRESS)
    setup.add_argument("--initialize-coarse-flow", action="store_true", help=argparse.SUPPRESS)
    experimental.add_argument(
        "--coarse-flow-degree", type=int, choices=(1, 2, 3), default=3, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--coarse-aortic-area-gain", type=float, default=32.0, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--coarse-mitral-area-gain", type=float, default=128.0, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--coarse-flow-iterations", type=int, default=10, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--aortic-lumen",
        type=float,
        nargs=2,
        metavar=("REFERENCE_MMHG", "WALL_COMPLIANCE_ML_PER_MMHG"),
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--aortic-wave",
        type=Path,
        default=None,
        metavar="GEOMETRY_NPZ",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--added-pericardial-fluid-ml",
        type=float,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--sac-compliance-ramp",
        type=float,
        nargs="+",
        metavar="START_FRACTION DURATION_S [CONTACT_START_FRACTION]",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--coarse-tricuspid-hydraulics",
        choices=("native", "structural_area"),
        default="native",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--coarse-tricuspid-area-gain", type=float, default=1.0, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--allow-coarse-tricuspid-hydraulics-change", action="store_true", help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--shell-valves",
        choices=("aortic", "mitral", "both"),
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--native-shell-bundle",
        type=Path,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-valve-modulus-factor", type=float, default=1.0, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--shell-right-valves",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-right-valves-fork",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-left-ring-refit",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-mitral-reference",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    # Measured deviation from the review's x0.1:
    # on the ring-bound (4,4) hinge x0.1 crosses at -50, x0.15 from -31 (rim-gated hinge),
    # x0.2 one frame at -55, x0.3 clean to -65 mmHg.
    experimental.add_argument(
        "--shell-tricuspid-modulus-factor", type=float, default=0.3, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--shell-pulmonary-modulus-factor", type=float, default=1.0, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--shell-aortic-root-registration",
        choices=("annular", "wall"),
        default="annular",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-valves-replace-reduced-gates",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-mitral-modulus-factor",
        type=float,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-valve-leak-mm2", type=float, default=0.3, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--shell-valve-preset",
        choices=(
            "v1",
            "v2",
            "v3",
            "v2w",
            "v2r",
            "v2r-phys",
            "v2r-phys-sc",
            "v2r-phys-sc0",
            "v2r-img",
            "v2r-img-ch",
            "v2r-img-ch3",
            "v2r-img-ch4",
            "v2r-img-ch4-root5",
            "v2r-img-ch4-root5-ec",
            "v2r-img-ch4-root5-ec-mvr0-avr0",
            "v2r-img-ch4-root5-tv-ec-v1",
            "v2r-img-ch4-root5-mvtv-ec-v2",
            "v2r-img-ch4-root5-mvtv-ec-v3",
            "v2r-img-ch4-root5-shallow",
        ),
        default="v1",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-valve-frame-every-ms",
        type=float,
        default=4.0,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-valve-candidate",
        choices=(
            "shell-phys-sc",
            "shell-img",
            "shell-img-ch4",
            "shell-img-ch4-root5",
            "shell-img-ch4-root5-ec",
            "shell-img-ch4-root5-ec-mvr0-avr0",
            "shell-img-ch4-root5-tv-ec-v1",
            "shell-img-ch4-root5-mvtv-ec-v2",
            "shell-img-ch4-root5-mvtv-ec-v3",
            "shell-img-ch4-root5-shallow",
        ),
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-valve-placement",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-aortic-geometry",
        type=Path,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-aortic-commissural-fusion",
        type=Path,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-aortic-graph-dtype",
        choices=("float32", "float64"),
        default=EXECUTION_DEFAULTS["shell-aortic-graph-dtype"],
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-aortic-steps-per-replay",
        type=int,
        default=EXECUTION_DEFAULTS["shell-aortic-steps-per-replay"],
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-aortic-wall-candidates", type=int, default=128, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--shell-valve-overlap-ep",
        action=argparse.BooleanOptionalAction,
        default=EXECUTION_DEFAULTS["shell-valve-overlap-ep"],
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--coarse-allow-converged-seed",
        action=argparse.BooleanOptionalAction,
        default=EXECUTION_DEFAULTS["coarse-allow-converged-seed"],
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-aortic-force-execution",
        choices=(
            "reference",
            "hybrid",
            "hybrid_fast",
            "hybrid_device",
            "hybrid_device_bp",
            "hybrid_fused",
            "hybrid_interval",
        ),
        default=EXECUTION_DEFAULTS["shell-aortic-force-execution"],
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-aortic-wall-execution",
        choices=("reference", "static_geometry", "static_closest", "static_closest_cached"),
        default=EXECUTION_DEFAULTS["shell-aortic-wall-execution"],
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-aortic-root-profile",
        type=Path,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-aortic-attachment-refit",
        type=Path,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-papillary-follow",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-valve-executor",
        choices=("graph", "fused", "kernels"),
        default="graph",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-area-coupling",
        choices=("lagged", "linearized", "relaxed"),
        default="lagged",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--shell-area-relaxation", type=float, default=0.5, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--shell-valve-state",
        choices=("resume", "restart"),
        default="resume",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--coarse-interface-recovery",
        choices=("reference", "cached_restart"),
        default=EXECUTION_DEFAULTS["coarse-interface-recovery"],
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--coarse-joint-newton",
        action=argparse.BooleanOptionalAction,
        default=EXECUTION_DEFAULTS["coarse-joint-newton"],
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--coarse-joint-iterations", type=int, default=16, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--coarse-joint-linear-tolerance",
        type=float,
        default=EXECUTION_DEFAULTS["coarse-joint-linear-tolerance"],
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--coarse-trial-warm-start",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--passive-valve-retry-policy",
        choices=("none", "substep"),
        default="substep",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--passive-valve-trial-recovery",
        choices=("reference", "substep"),
        default=EXECUTION_DEFAULTS["passive-valve-trial-recovery"],
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--passive-valve-initialization",
        choices=("equilibrium", "rest"),
        default="equilibrium",
        help=argparse.SUPPRESS,
    )
    setup.add_argument("--steps", type=int, default=2, help="number of mechanical steps")
    setup.add_argument("--device", default="cuda:0", help="CUDA device (default cuda:0)")
    experimental.add_argument(
        "--experimental-mechanical-dt-ms",
        type=float,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--coupling-iterations",
        type=int,
        default=EXECUTION_DEFAULTS["coupling-iterations"],
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--mechanical-tolerance",
        type=float,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--cavity-volume-tolerance-ml",
        type=float,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--electrical-tolerance",
        type=float,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--pressure-trial-warm-start", action="store_true", help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--pressure-stopping",
        choices=("fixed", "host_guarded"),
        default="fixed",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--allow-pressure-stopping-policy-change",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--pressure-globalization",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--pressure-max-increment-mmhg", type=float, default=10.0, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--pressure-max-condition", type=float, default=1e6, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--newton-globalization",
        choices=("none", "backtracking"),
        default="none",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument("--linear-iterations", type=int, default=240, help=argparse.SUPPRESS)
    experimental.add_argument("--newton-iterations", type=int, default=4, help=argparse.SUPPRESS)
    experimental.add_argument(
        "--electrical-iterations", type=int, default=32, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--activation-max-dt-ms",
        type=float,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--cuda-graphs",
        action=argparse.BooleanOptionalAction,
        default=EXECUTION_DEFAULTS["cuda-graphs"],
        help=argparse.SUPPRESS,
    )
    setup.add_argument(
        "--retry-on-failure",
        action=argparse.BooleanOptionalAction,
        default=EXECUTION_DEFAULTS["retry-on-failure"],
        help=argparse.SUPPRESS,
    )
    setup.add_argument(
        "--startup-acceptance",
        choices=("record", "require"),
        default="record",
        help=argparse.SUPPRESS,
    )
    setup.add_argument(
        "--invalid-deformation-policy",
        choices=("strict", "log"),
        default="strict",
        help=argparse.SUPPRESS,
    )
    setup.add_argument(
        "--invalid-deformation-limit",
        type=int,
        help=argparse.SUPPRESS,
    )
    setup.add_argument(
        "--allow-invalid-deformation-policy-change",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    setup.add_argument(
        "--checkpoint-every", type=int, default=10, help="write a checkpoint every N steps"
    )
    setup.add_argument(
        "--metrics-write-every",
        type=int,
        default=EXECUTION_DEFAULTS["metrics-write-every"],
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--checkpoint-hash-execution",
        choices=("synchronous", "background"),
        default=EXECUTION_DEFAULTS["checkpoint-hash-execution"],
        help=argparse.SUPPRESS,
    )
    setup.add_argument("--export-every", type=int, default=10, help="save every Nth step")
    experimental.add_argument(
        "--frame-write-execution",
        choices=("synchronous", "threaded"),
        default=EXECUTION_DEFAULTS["frame-write-execution"],
        help=argparse.SUPPRESS,
    )
    setup.add_argument(
        "--record-detail",
        choices=("economic", "detailed"),
        default="detailed",
        help="economic: compact arrays; detailed: float64 arrays",
    )
    setup.add_argument(
        "--no-beat-record",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    setup.add_argument(
        "--record-chunk-steps",
        type=int,
        default=100,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--profile-nvtx",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--profile-capture-after-steps",
        type=int,
        help=argparse.SUPPRESS,
    )
    setup.add_argument(
        "--voltage-frames-every-ms",
        type=float,
        help=argparse.SUPPRESS,
    )
    setup.add_argument("--voltage-frame-nodes", type=Path, help=argparse.SUPPRESS)
    experimental.add_argument(
        "--resting-skip",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--resting-skip-band-mv", type=float, default=2.0, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--resting-skip-window-ms", type=float, default=300.0, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--resting-skip-replan-steps", type=int, default=10, help=argparse.SUPPRESS
    )
    experimental.add_argument(
        "--purkinje-iterations",
        type=int,
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--electrical-iteration-trace",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--electrical-region-trace",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    setup.add_argument(
        "--export-circulation",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    setup.add_argument("--resume", type=Path, help="continue from this checkpoint.pt")
    setup.add_argument(
        "--resume-sha256",
        help=argparse.SUPPRESS,
    )
    experimental.add_argument(
        "--electrical-rest-fork",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    setup.add_argument("--feedback", type=Path, help="prepared feedback directory")
    experimental.add_argument("--no-contact", action="store_true", help=argparse.SUPPRESS)
    run.add_argument(
        "--passive-valve-gradient-backend",
        choices=("reference", "reuse"),
        default=EXECUTION_DEFAULTS["passive-valve-gradient-backend"],
        help=argparse.SUPPRESS,
    )
    run.set_defaults(ghk_mode="upstream")
    run.add_argument(
        "--electrical-input-execution",
        choices=("reference", "interval_cached"),
        default="reference",
        help=argparse.SUPPRESS,
    )
    run.add_argument(
        "--ionic-execution",
        choices=(
            "generic",
            "specialized",
            "specialized_scheduled",
            "mixed_rates",
            "experimental_algebra",
            "experimental_algebra_pow8_fma",
            "experimental_voltage_rates",
            "experimental_voltage_rates_masked",
            "experimental_rational",
            "experimental_rational_fast",
            "selective_fp32",
        ),
        default=EXECUTION_DEFAULTS["ionic-execution"],
        help=(argparse.SUPPRESS),
    )
    run.add_argument(
        "--electrical-fp32-refresh",
        choices=("every_solve", "operator_revision"),
        default=EXECUTION_DEFAULTS["electrical-fp32-refresh"],
        help=argparse.SUPPRESS,
    )
    run.add_argument(
        "--allow-electrical-diffusion-policy-change",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    run.add_argument(
        "--allow-activation-sequence-change",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    for target in (run,):
        # simulate takes the production policy.
        defaults = EXECUTION_DEFAULTS if target is run else REFERENCE_DEFAULTS

        def switch(name, target=target, defaults=defaults, **options):
            if target is run:
                target.add_argument(
                    name,
                    action=argparse.BooleanOptionalAction,
                    default=defaults[name[2:]],
                    **{
                        **options,
                        "help": {
                            "--case": "prepared mechanics directory",
                            "--electrical": "prepared electrical directory",
                            "--mapping": "prepared mechanics-to-electrical mapping directory",
                            "--settings": "circulation and material settings file",
                            "--output": "new run directory",
                            "--feedback": "prepared feedback directory",
                            "--ecg": "ECG weights directory; records the 12-lead ECG",
                            "--ecg-output": "ECG output directory (default <output>/ecg)",
                            "--steps": "number of mechanical steps",
                            "--device": "CUDA device (default cuda:0)",
                            "--checkpoint-every": "write a checkpoint every N steps",
                            "--export-every": "save every Nth step",
                            "--record-detail": "economic: compact arrays; detailed: float64 arrays",
                            "--resume": "continue from this checkpoint.pt",
                            "--numerics-config": "JSON file with solver settings",
                        }.get(name, argparse.SUPPRESS),
                    },
                )
            else:
                target.add_argument(
                    name,
                    action="store_true",
                    **{
                        **options,
                        "help": {
                            "--case": "prepared mechanics directory",
                            "--electrical": "prepared electrical directory",
                            "--mapping": "prepared mechanics-to-electrical mapping directory",
                            "--settings": "circulation and material settings file",
                            "--output": "new run directory",
                            "--feedback": "prepared feedback directory",
                            "--ecg": "ECG weights directory; records the 12-lead ECG",
                            "--ecg-output": "ECG output directory (default <output>/ecg)",
                            "--steps": "number of mechanical steps",
                            "--device": "CUDA device (default cuda:0)",
                            "--checkpoint-every": "write a checkpoint every N steps",
                            "--export-every": "save every Nth step",
                            "--record-detail": "economic: compact arrays; detailed: float64 arrays",
                            "--resume": "continue from this checkpoint.pt",
                            "--numerics-config": "JSON file with solver settings",
                        }.get(name, argparse.SUPPRESS),
                    },
                )

        target.add_argument(
            "--electrical-timestep-us",
            type=int,
            choices=(5, 10, 20),
            default=10,
            help=argparse.SUPPRESS,
        )
        target.add_argument("--electrical-cell-fixtures", type=Path, help=argparse.SUPPRESS)
        target.add_argument(
            "--electrical-endpoint-clock", action="store_true", help=argparse.SUPPRESS
        )
        target.add_argument(
            "--allow-electrical-timestep-change", action="store_true", help=argparse.SUPPRESS
        )
        target.add_argument(
            "--newmark-mode",
            choices=("upstream", "damped"),
            default="upstream",
            help=argparse.SUPPRESS,
        )
        target.add_argument(
            "--allow-newmark-policy-change",
            action="store_true",
            help=argparse.SUPPRESS,
        )
        target.add_argument(
            "--fiber-stretch-backend",
            choices=("torch", "fused"),
            default=defaults["fiber-stretch-backend"],
            help=argparse.SUPPRESS,
        )
        target.add_argument(
            "--retry-policy",
            choices=("conservative", "pressure_first", "pressure_first_reuse"),
            default="conservative",
            help=argparse.SUPPRESS,
        )
        switch(
            "--force-only-residuals",
            help="skip constitutive tangent work for residual-only evaluations",
        )
        switch(
            "--newton-exit-when-converged",
            help="with --skip-converged-linear-solves: stop the Newton loop at the first "
            "skipped (converged) solve instead of repeating it (one host read per iteration)",
        )
        target.add_argument(
            "--newton-initial-guess",
            choices=("predictor", "accepted"),
            default="predictor",
            help=argparse.SUPPRESS,
        )
        target.add_argument(
            "--electrical-solver",
            choices=(
                "fixed",
                "conditional",
                "conditional_fused",
                "conditional_fused_scalar",
                "conditional_fused_scalar_extrapolated",
            )
            + (("conditional_fp32_audited",) if target is run else ()),
            default=defaults["electrical-solver"],
            help=argparse.SUPPRESS,
        )
        target.add_argument(
            "--purkinje-solver",
            choices=("fixed", "conditional_fused_scalar")
            + (("conditional_fp32_audited",) if target is run else ()),
            default=defaults["purkinje-solver"],
            help=argparse.SUPPRESS,
        )
        target.add_argument(
            "--linear-operator",
            choices=("element", "assembled", "assembled_full"),
            default=defaults["linear-operator"],
            help=argparse.SUPPRESS,
        )
        target.add_argument("--pod-basis", type=Path, help=argparse.SUPPRESS)
        target.set_defaults(sr_release_mode="conservative")
        target.add_argument(
            "--linear-termination",
            choices=("fixed", "conditional"),
            default=defaults["linear-termination"],
            help=argparse.SUPPRESS,
        )
        target.add_argument(
            "--mechanical-vector-backend",
            choices=("torch", "fused", "fused_reduce"),
            default=defaults["mechanical-vector-backend"],
            help=argparse.SUPPRESS,
        )
        target.add_argument(
            "--preconditioner",
            choices=("element", "boundary_aware", "spatial8", "amg"),
            default=defaults["preconditioner"],
            help=argparse.SUPPRESS,
        )
        target.add_argument(
            "--preconditioner-reuse",
            type=int,
            default=defaults["preconditioner-reuse"],
            help=argparse.SUPPRESS,
        )
        target.add_argument(
            "--amg-sweeps",
            type=int,
            default=2,
            help=argparse.SUPPRESS,
        )
        target.add_argument("--recycle-directions", type=int, default=0, help=argparse.SUPPRESS)
        switch("--inexact-newton")
        switch("--skip-converged-linear-solves")
        target.add_argument("--forcing-min", type=float, default=1e-3, help=argparse.SUPPRESS)
        target.add_argument("--forcing-max", type=float, default=0.1, help=argparse.SUPPRESS)
        target.add_argument("--forcing-gamma", type=float, default=0.9, help=argparse.SUPPRESS)
        target.add_argument("--forcing-power", type=float, default=1.5, help=argparse.SUPPRESS)
    run.add_argument(
        "--allow-numerical-policy-change",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    for target in (run, connected, connected_video):
        target.add_argument(
            "--numerics-config",
            type=Path,
            help="JSON file with solver settings",
        )
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(arguments)
    if args.command == "simulate":
        from cardioforger.core.simulate_defaults import (
            resolve_solver_dependent_defaults,
        )

        resolve_solver_dependent_defaults(args)
    numerical_parsers = {
        "simulate": run,
        "connected-flow-replay": connected,
        "connected-flow-video": connected_video,
    }
    if args.command in numerical_parsers:
        from cardioforger.core.numerical_policy import apply_cli_policy

        selected_parser = numerical_parsers[args.command]
        explicit_dests = set()
        for token in arguments:
            flag = token.partition("=")[0]
            action = selected_parser._option_string_actions.get(flag)
            if action is None and flag.startswith("--"):
                matches = {
                    candidate
                    for name, candidate in selected_parser._option_string_actions.items()
                    if name.startswith(flag)
                }
                action = next(iter(matches)) if len(matches) == 1 else None
            if action is not None:
                explicit_dests.add(action.dest)
        try:
            apply_cli_policy(args, explicit_dests=explicit_dests)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    if args.command == "connected-flow-replay":
        from cardioforger.flow.connected_flow_replay import run as run_connected_flow

        return run_connected_flow(args)
    if args.command == "connected-flow-video":
        from cardioforger.diagnostics.connected_flow_video import (
            run as run_connected_video,
        )

        print(json.dumps(run_connected_video(args), indent=2))
        return 0
    if args.command == "simulate":
        from cardioforger.coupling.pressure_stopping import (
            PressureStoppingOptions,
            validate_pressure_stopping,
        )

        try:
            validate_pressure_stopping(
                PressureStoppingOptions(args.pressure_stopping),
                globalization=args.pressure_globalization,
                corrections=args.coupling_iterations,
            )
        except (TypeError, ValueError) as error:
            parser.error(str(error))
        if args.initialize_passive_valves and (args.passive_valves is None or args.resume is None):
            parser.error("initialize-passive-valves requires passive-valves and resume")
        if args.no_beat_record and (
            args.voltage_frames_every_ms is not None or args.ecg is not None
        ):
            parser.error("--no-beat-record cannot be combined with voltage or ECG output")
        from cardioforger.coupling.invalid_deformation import (
            InvalidDeformationPolicy,
        )

        try:
            InvalidDeformationPolicy.from_options(
                args.invalid_deformation_policy, args.invalid_deformation_limit
            )
        except ValueError as error:
            parser.error(str(error))
        if getattr(args, "electrical_rest_fork", False) and args.resume is None:
            parser.error("electrical-rest-fork requires resume")
    if args.command == "generate-us-view":
        from cardioforger.imaging.us.generate_view import generate

        return generate(args)
    if args.command == "fit-anatomy":
        from cardioforger.anatomy.fit import main as fit_anatomy_main

        return fit_anatomy_main(args)
    if args.command == "vessel-flow":
        from cardioforger.anatomy.vessel_flow import main as vessel_flow_main

        return vessel_flow_main(args)
    if args.command == "render-imaging":
        from cardioforger.imaging.runner import main as imaging_main

        return imaging_main(args)
    if args.command in ("render-ct", "render-mr", "render-us"):
        from cardioforger.imaging import cli_defaults
        from cardioforger.imaging.runner import run_namespace

        kind = args.command.removeprefix("render-")
        cli_defaults.resolve(kind, args)
        code = run_namespace(kind, args)
        cli_defaults.report(args)
        return code
    if args.command.startswith("ecg-"):
        from cardioforger.ecg.cli import handle

        return handle(args)
    activation_dt_ms = getattr(args, "activation_max_dt_ms", None)
    if activation_dt_ms is not None and (
        not math.isfinite(activation_dt_ms) or activation_dt_ms <= 0
    ):
        parser.error("activation-max-dt-ms must be finite and positive")
    if (
        min(
            args.steps,
            args.checkpoint_every,
            args.coupling_iterations,
            args.export_every,
            args.linear_iterations,
            args.newton_iterations,
            args.electrical_iterations,
            getattr(args, "metrics_write_every", 1),
        )
        < 1
    ):
        parser.error("steps and all iteration/export intervals must be positive")
    return simulate(args)


def _resolve_actual_simulation_numerics(args, heart):
    """Record constructed numerical options without replacing prepared defaults."""
    from cardioforger.core.numerical_policy import with_actual_numerical_values

    if getattr(heart, "numerical_policy", None) is None:
        return
    electrical = heart.electrical
    values = {"iterations": electrical.cg_iterations, "relative": electrical.rtol}
    conduction = getattr(electrical, "conduction", None)
    if conduction is not None:
        values.update(
            purkinje_iterations=conduction.cg_iterations,
            purkinje_relative=conduction.rtol,
        )
    with_actual_numerical_values(heart, "electrical", values)
    valves = getattr(heart, "passive_valves", None)
    if valves is not None and valves.models:
        fields = ("newton_iterations", "relative_tolerance", "absolute_tolerance_nm")
        values = {name: getattr(valves.models[0].options, name) for name in fields}
        values = {
            name: value
            for name, value in values.items()
            if all(getattr(model.options, name) == value for model in valves.models)
        }
        with_actual_numerical_values(heart, "passive_valves", values)
    args.numerical_policy = heart.numerical_policy
    args.numerical_policy_snapshot = heart.numerical_policy.to_dict()


def _metrics_text(report, encoded_rows):
    """``json.dumps(report, indent=2)``, encoding each new step row once.

    Accepted rows never change, and the document is rewritten every few steps for the whole beat.
    ``encoded_rows`` is the caller's growing list of already encoded rows.
    """
    rows = report["steps"]
    for row in rows[len(encoded_rows) :]:
        encoded_rows.append("    " + json.dumps(row, indent=2).replace("\n", "\n    "))
    text = json.dumps({**report, "steps": []}, indent=2)
    if not rows:
        return text
    marker = '\n  "steps": []'
    if text.count(marker) != 1:
        return json.dumps(report, indent=2)
    steps = '\n  "steps": [\n' + ",\n".join(encoded_rows) + "\n  ]"
    return text.replace(marker, steps)


def report_history(output, heart, state, *, resume):
    """Preflight saved history before any frames or run artifacts are replaced."""
    from cardioforger.core.checkpoint import configuration_identity

    output = Path(output)
    metrics = output / "metrics.json"
    if not metrics.exists():
        if any(output.glob("frame-*.npz")) or (output / "checkpoint.pt").exists():
            raise ValueError("Output has simulation artifacts without metrics; use a new directory")
        return []
    if not resume:
        raise ValueError("Output already has simulation history; resume it or use a new directory")
    previous = json.loads(metrics.read_text())
    if previous.get("run_id") != heart.run_id:
        raise ValueError("Output history belongs to a different run; use a new directory")
    previous_configuration = previous.get("configuration")
    if (
        isinstance(previous_configuration, dict)
        and "acceptance_tolerances" not in previous_configuration
    ):
        raise ValueError("Output history is missing explicit acceptance_tolerances metadata")
    if previous_configuration != configuration_identity(heart):
        raise ValueError("Output history has different settings, physics or source inputs")
    if previous.get("displacement_reference_time_s") != heart.displacement_reference_time_s:
        raise ValueError("Output history has a different displacement reference")
    rows = previous.get("steps", [])
    times = [row["time_s"] for row in rows]
    if (
        not times
        or any(later <= earlier for earlier, later in pairwise(times))
        or times[-1] != state.time_s
    ):
        raise ValueError(
            "Output history does not end at the resumed checkpoint; use a new directory "
            "to preserve the existing trajectory"
        )
    return rows


# Pairings of shell preset and substep executor (one flag each).
SHELL_VALVE_CANDIDATES = {
    "shell-phys-sc": {"shell_valve_preset": "v2r-phys-sc", "shell_valve_executor": "kernels"},
    "shell-img": {"shell_valve_preset": "v2r-img", "shell_valve_executor": "kernels"},
    "shell-img-ch4": {"shell_valve_preset": "v2r-img-ch4", "shell_valve_executor": "kernels"},
    "shell-img-ch4-root5": {
        "shell_valve_preset": "v2r-img-ch4-root5",
        "shell_valve_executor": "kernels",
    },
    "shell-img-ch4-root5-ec": {
        "shell_valve_preset": "v2r-img-ch4-root5-ec",
        "shell_valve_executor": "kernels",
    },
    "shell-img-ch4-root5-ec-mvr0-avr0": {
        "shell_valve_preset": "v2r-img-ch4-root5-ec-mvr0-avr0",
        "shell_valve_executor": "kernels",
    },
    "shell-img-ch4-root5-tv-ec-v1": {
        "shell_valve_preset": "v2r-img-ch4-root5-tv-ec-v1",
        "shell_valve_executor": "kernels",
    },
    "shell-img-ch4-root5-mvtv-ec-v2": {
        "shell_valve_preset": "v2r-img-ch4-root5-mvtv-ec-v2",
        "shell_valve_executor": "kernels",
    },
    "shell-img-ch4-root5-mvtv-ec-v3": {
        "shell_valve_preset": "v2r-img-ch4-root5-mvtv-ec-v3",
        "shell_valve_executor": "kernels",
    },
    "shell-img-ch4-root5-shallow": {
        "shell_valve_preset": "v2r-img-ch4-root5-shallow",
        "shell_valve_executor": "kernels",
    },
}


def apply_shell_valve_candidate(args):
    """Expand ``--shell-valve-candidate`` into its preset and executor (explicit pairing)."""
    name = getattr(args, "shell_valve_candidate", None)
    if name is None:
        return args
    for key, value in SHELL_VALVE_CANDIDATES[name].items():
        setattr(args, key, value)
    return args


def _resting_skip_option(args):
    if not getattr(args, "resting_skip", False):
        return {}
    from cardioforger.electrical.resting_skip import RestingSkipOptions

    return {
        "resting_skip": RestingSkipOptions(
            args.resting_skip_band_mv,
            args.resting_skip_window_ms,
            args.resting_skip_replan_steps,
        )
    }


def simulate(args):
    from cardioforger.core.huge_pages import (
        disable_transparent_huge_pages,
    )

    disable_transparent_huge_pages()
    from contextlib import ExitStack

    # Owns the shell overlap and the electrical pipeline of the run.
    with ExitStack() as resources:
        return _simulate_with_frame_scope(args, execution_resources=resources)


def _simulate_with_frame_scope(args, execution_resources=None):
    resource_options = (
        {} if execution_resources is None else {"execution_resources": execution_resources}
    )
    execution = getattr(args, "frame_write_execution", "synchronous")
    if execution == "synchronous":
        return _simulate_with_frame_writer(args, **resource_options)
    if execution != "threaded":
        raise ValueError("Unknown frame write execution")
    from cardioforger.diagnostics.export_writer import FrameWriter

    with FrameWriter() as writer:
        return _simulate_with_frame_writer(args, writer, **resource_options)


def _simulate_with_frame_writer(args, frame_writer=None, execution_resources=None):
    """Run the simulation; the unified beat record (if any) is always closed or aborted."""
    holder = []
    try:
        result = _simulate_frame_options(args, frame_writer, execution_resources, holder)
    except BaseException as error:
        for beat in holder:
            beat.abort(error)
        raise
    for beat in holder:
        beat.close()
    return result


def _simulate_frame_options(args, frame_writer, execution_resources, beat_holder):
    frame_options = {} if frame_writer is None else {"frame_writer": frame_writer}
    frame_options["beat_holder"] = beat_holder
    if execution_resources is not None:
        frame_options["execution_resources"] = execution_resources
    apply_shell_valve_candidate(args)
    execution = getattr(args, "checkpoint_hash_execution", "synchronous")
    if execution == "synchronous":
        if getattr(args, "voltage_frames_every_ms", None) is not None:
            from cardioforger.diagnostics.voltage_frames import preserve_accepted_frames

            with preserve_accepted_frames() as recorders:
                return _simulate(args, voltage_recorders=recorders, **frame_options)
        return _simulate(args, **frame_options)
    if execution != "background":
        raise ValueError("Unknown checkpoint hash execution")
    from cardioforger.core.checkpoint_hash import background_checkpoint_digest

    with background_checkpoint_digest(getattr(args, "resume", None)) as digest:
        if getattr(args, "voltage_frames_every_ms", None) is not None:
            from cardioforger.diagnostics.voltage_frames import preserve_accepted_frames

            with preserve_accepted_frames() as recorders:
                return _simulate(
                    args, checkpoint_digest=digest, voltage_recorders=recorders, **frame_options
                )
        return _simulate(args, checkpoint_digest=digest, **frame_options)


def _flush_failed_step_ecg(recorder, output, error, *, checkpoint_sha256=None):
    """Publish the adapter's rolled-back, accepted buffer without masking its error."""
    try:
        recorder.flush(output, checkpoint_sha256=checkpoint_sha256)
    except Exception as flush_error:
        error.add_note(f"Failed to preserve accepted ECG samples: {flush_error!r}")
        return repr(flush_error)
    return None


class StartupNotAcceptedError(RuntimeError):
    """A contact start-up solve ended above the mechanical acceptance or with J <= 0."""


def require_accepted_startup(heart):
    """Refuse a launch whose start-up solves are not all accepted (relative residual at most
    the mechanical acceptance and min J > 0); the message carries every solve's numbers."""
    rows = getattr(heart, "startup_diagnostics", None)
    if rows is None:
        return
    limit = heart.acceptance_tolerances.mechanical_relative
    values = rows.detach().cpu().tolist()
    failed = [
        i + 1
        for i, (relative, jacobian) in enumerate(values)
        if not (math.isfinite(relative) and relative <= limit and jacobian > 0)
    ]
    if failed:
        numbers = ", ".join(f"{i + 1}: {r:.3e} / J {j:.3f}" for i, (r, j) in enumerate(values))
        raise StartupNotAcceptedError(
            f"start-up solves {failed} not accepted (relative residual <= {limit:g}, J > 0); "
            f"launch refused. Solves (relative residual / min J): {numbers}"
        )


def _write_passive_valve_initialization(output, heart):
    """The passive-valve initialization report (stage residuals, iteration counts, margins) goes
    next to the run on success and on refusal, so a refusal carries its numbers."""
    record = getattr(getattr(heart, "passive_valves", None), "initialization_record", None)
    if record is not None:
        Path(output).mkdir(parents=True, exist_ok=True)
        (Path(output) / "passive-valve-initialization.json").write_text(
            json.dumps(record, indent=1, allow_nan=True) + "\n"
        )


def _simulate(
    args,
    *,
    checkpoint_digest=None,
    voltage_recorders=None,
    frame_writer=None,
    execution_resources=None,
    beat_holder=None,
):
    frame_options = {} if frame_writer is None else {"writer": frame_writer}
    import torch

    from cardioforger.core.case import load_case
    from cardioforger.core.checkpoint import (
        configuration_identity,
        initialize_reporting,
        load_checkpoint,
        save_checkpoint,
    )
    from cardioforger.core.numerical_policy import numerical_value
    from cardioforger.coupling.coupled import CoupledHeart
    from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances
    from cardioforger.coupling.invalid_deformation import (
        LOG_FILE,
        InvalidDeformationLog,
        InvalidDeformationPolicy,
    )
    from cardioforger.coupling.mapping import load_ep_mapping
    from cardioforger.coupling.pressure_globalization import PressureGlobalizationOptions
    from cardioforger.coupling.pressure_stopping import (
        PressureStoppingOptions,
        validate_pressure_stopping,
    )
    from cardioforger.electrical.electrophysiology import Electrophysiology
    from cardioforger.mechanics.newmark_options import NewmarkOptions
    from cardioforger.solvers.linear_options import LinearSolveOptions
    from cardioforger.solvers.linear_reporting import report_work, snapshot_work

    stopping_options = PressureStoppingOptions(getattr(args, "pressure_stopping", "fixed"))
    newmark_options = NewmarkOptions(getattr(args, "newmark_mode", "upstream"))
    validate_pressure_stopping(
        stopping_options,
        globalization=getattr(args, "pressure_globalization", False),
        corrections=args.coupling_iterations,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("This simulation requires a CUDA GPU")
    from cardioforger.diagnostics import gpu_profile

    capture_after = getattr(args, "profile_capture_after_steps", None)
    if capture_after is not None and not 0 <= capture_after < args.steps:
        raise ValueError("--profile-capture-after-steps must lie in [0, steps)")
    gpu_profile.set_enabled(getattr(args, "profile_nvtx", False) or capture_after is not None)
    started = time.perf_counter()
    torch.cuda.set_device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    requested_dt_ms = getattr(args, "experimental_mechanical_dt_ms", None)
    mechanical_dt = 0.001 if requested_dt_ms is None else requested_dt_ms / 1000
    acceptance_arguments = {
        name: value
        for name, value in (
            ("mechanical_relative", getattr(args, "mechanical_tolerance", None)),
            ("cavity_volume_ml", getattr(args, "cavity_volume_tolerance_ml", None)),
            ("electrical_relative", getattr(args, "electrical_tolerance", None)),
        )
        if value is not None
    }
    from cardioforger.electrical.electrical_timestep import electrical_study_options

    case = load_case(args.case, args.device)
    pericardial_fluid = getattr(args, "added_pericardial_fluid_ml", None)
    pericardial_sac = getattr(case, "metadata", {}).get("pericardial_sac")
    if pericardial_fluid is not None or pericardial_sac is not None:
        if getattr(args, "coarse_flow", None) is None:
            raise ValueError(
                "--added-pericardial-fluid-ml requires the coupled --coarse-flow solve"
            )
        if args.no_contact or getattr(args, "contact_penalty_profile", None) is not None:
            raise ValueError("Prepared sac owns its signed contact and contact penalty")
    sac_compliance_ramp = None
    ramp_values = getattr(args, "sac_compliance_ramp", None)
    if ramp_values is not None:
        if pericardial_sac is None:
            raise ValueError("--sac-compliance-ramp requires a prepared deformable sac case")
        if len(ramp_values) not in (2, 3):
            raise ValueError("--sac-compliance-ramp takes START_FRACTION DURATION_S [CONTACT]")
        sac_compliance_ramp = dict(
            zip(
                ("start_fraction", "duration_s", "contact_start_fraction"),
                ramp_values,
                strict=False,
            )
        )
    invalid_policy = InvalidDeformationPolicy.from_options(
        getattr(args, "invalid_deformation_policy", "strict"),
        getattr(args, "invalid_deformation_limit", None),
    )
    heart = CoupledHeart(
        case,
        Electrophysiology.from_prepared(
            args.electrical,
            args.device,
            cg_iterations=args.electrical_iterations,
            **(
                {"numerical_policy": args.numerical_policy}
                if getattr(args, "numerical_policy", None) is not None
                else {}
            ),
            **electrical_study_options(args),
            **(
                {"input_execution": args.electrical_input_execution}
                if getattr(args, "electrical_input_execution", "reference") != "reference"
                else {}
            ),
            **(
                {"ionic_execution": args.ionic_execution}
                if getattr(args, "ionic_execution", "generic") != "generic"
                else {}
            ),
            **(
                {"diffusion_solver": args.electrical_solver}
                if getattr(args, "electrical_solver", "fixed") != "fixed"
                else {}
            ),
            **(
                {"purkinje_solver": args.purkinje_solver}
                if getattr(args, "purkinje_solver", "fixed") != "fixed"
                else {}
            ),
            **(
                {"diffusion_refresh": args.electrical_fp32_refresh}
                if getattr(args, "electrical_fp32_refresh", "every_solve") != "every_solve"
                else {}
            ),
            **_resting_skip_option(args),
            **(
                {"purkinje_iterations": args.purkinje_iterations}
                if getattr(args, "purkinje_iterations", None) is not None
                else {}
            ),
            **(
                {"sr_release_mode": args.sr_release_mode}
                if getattr(args, "sr_release_mode", None)
                else {}
            ),
            **(
                {"ghk_mode": args.ghk_mode}
                if getattr(args, "ghk_mode", "upstream") != "upstream"
                else {}
            ),
        ),
        load_ep_mapping(args.mapping, args.device),
        args.settings,
        **(
            {"numerical_policy": args.numerical_policy}
            if getattr(args, "numerical_policy", None) is not None
            else {}
        ),
        contact=not args.no_contact,
        added_pericardial_fluid_ml=getattr(args, "added_pericardial_fluid_ml", None),
        **({"sac_compliance_ramp": sac_compliance_ramp} if sac_compliance_ramp is not None else {}),
        contact_force_mode="balanced",
        contact_minimum_cosine=getattr(args, "contact_minimum_cosine", 0.0),
        systemic_venous_resistance=getattr(args, "systemic_venous_resistance", None),
        right_valve_inertia_coefficient=getattr(args, "right_valve_inertia_coefficient", 6.28),
        **(
            {"right_shell_integrator": args.right_shell_integrator}
            if getattr(args, "right_shell_integrator", None) is not None
            else {}
        ),
        coupling_iterations=args.coupling_iterations,
        mechanical_dt_seconds=mechanical_dt,
        experimental_timestep=requested_dt_ms is not None,
        pressure_trial_warm_start=getattr(args, "pressure_trial_warm_start", False),
        fiber_stretch_backend=getattr(args, "fiber_stretch_backend", "torch"),
        retry_policy=getattr(args, "retry_policy", "conservative"),
        pressure_stopping=stopping_options,
        acceptance_tolerances=AcceptanceTolerances(**acceptance_arguments),
        invalid_deformation_policy=invalid_policy,
        pressure_globalization=PressureGlobalizationOptions(
            enabled=getattr(args, "pressure_globalization", False),
            max_increment_mmhg=getattr(args, "pressure_max_increment_mmhg", 10.0),
            max_condition=getattr(args, "pressure_max_condition", 1e6),
            shrink_factor=numerical_value(args, "coupling", "pressure_shrink_factor", 0.5),
            sufficient_decrease=numerical_value(
                args, "coupling", "pressure_sufficient_decrease", 1e-4
            ),
        ),
        max_activation_dt_s=(
            None
            if getattr(args, "activation_max_dt_ms", None) is None
            else args.activation_max_dt_ms / 1000
        ),
    )
    heart.mechanics.newmark_options = newmark_options
    heart.mechanics.linear_iterations = args.linear_iterations
    heart.mechanics.newton_iterations = args.newton_iterations
    heart.mechanics.use_cuda_graph = args.cuda_graphs
    from cardioforger.solvers.newton_options import NewtonSolveOptions

    heart.mechanics.newton_solve_options = NewtonSolveOptions(
        initial_guess=getattr(args, "newton_initial_guess", "predictor"),
        globalization=getattr(args, "newton_globalization", "none"),
        sufficient_decrease=numerical_value(args, "mechanics", "sufficient_decrease", 1e-4),
        force_only_residuals=getattr(args, "force_only_residuals", False),
        exit_when_converged=getattr(args, "newton_exit_when_converged", False),
    )
    if getattr(args, "pod_basis", None) is not None:
        from cardioforger.solvers.reduced_order import PODInitialGuess

        heart.mechanics.pod_predictor = PODInitialGuess.load(args.pod_basis, device=args.device)
    heart.mechanics.linear_solve_options = LinearSolveOptions(
        termination=getattr(args, "linear_termination", "fixed"),
        operator_backend=getattr(args, "linear_operator", "element"),
        **(
            {"vector_backend": args.mechanical_vector_backend}
            if getattr(args, "mechanical_vector_backend", "torch") != "torch"
            else {}
        ),
        preconditioner=getattr(args, "preconditioner", "element"),
        preconditioner_reuse=getattr(args, "preconditioner_reuse", 1),
        amg_sweeps=getattr(args, "amg_sweeps", 2),
        recycle_directions=getattr(args, "recycle_directions", 0),
        inexact_newton=getattr(args, "inexact_newton", False),
        skip_converged_linear_solves=getattr(args, "skip_converged_linear_solves", False),
        forcing_min=getattr(args, "forcing_min", 1e-3),
        forcing_max=getattr(args, "forcing_max", 0.1),
        forcing_gamma=getattr(args, "forcing_gamma", 0.9),
        forcing_power=getattr(args, "forcing_power", 1.5),
    )
    if args.feedback:
        heart.enable_feedback(args.feedback)
    if getattr(args, "contact_penalty_profile", None) is not None:
        heart.enable_contact_penalty(args.contact_penalty_profile)
    if getattr(args, "passive_valves", None) is not None:
        heart.enable_passive_valves(
            args.passive_valves,
            backend=getattr(args, "passive_valve_backend", "auto"),
            **(
                {"graph_warmups": args.passive_valve_graph_warmups}
                if getattr(args, "passive_valve_graph_warmups", 2) != 2
                else {}
            ),
            retry_policy=getattr(args, "passive_valve_retry_policy", "substep"),
            **(
                {"trial_recovery": args.passive_valve_trial_recovery}
                if getattr(args, "passive_valve_trial_recovery", "reference") != "reference"
                else {}
            ),
            **(
                {"gradient_backend": args.passive_valve_gradient_backend}
                if getattr(args, "passive_valve_gradient_backend", "reference") != "reference"
                else {}
            ),
            **(
                {"forcing_sampling": args.passive_valve_forcing}
                if getattr(args, "passive_valve_forcing", "held_endpoint") != "held_endpoint"
                else {}
            ),
            **(
                {"wall_search_backend": args.passive_valve_wall_search}
                if getattr(args, "passive_valve_wall_search", "reference") != "reference"
                else {}
            ),
            **(
                {"wall_pair_capacity": args.passive_valve_wall_pair_capacity}
                if getattr(args, "passive_valve_wall_pair_capacity", 16) != 16
                else {}
            ),
        )
        heart.passive_valve_initialization = getattr(
            args, "passive_valve_initialization", "equilibrium"
        )
    if getattr(args, "native_shell_bundle", None) is not None and (
        getattr(args, "coarse_flow", None) is None or getattr(args, "shell_valves", None) is None
    ):
        raise ValueError("--native-shell-bundle requires --coarse-flow and --shell-valves")
    if (
        getattr(args, "coarse_tricuspid_hydraulics", "native") != "native"
        and getattr(args, "coarse_flow", None) is None
    ):
        raise ValueError("Structural tricuspid hydraulics requires --coarse-flow")
    right_valves = right_valve_directory(args)
    if getattr(args, "right_shell_integrator", None) is not None and right_valves is None:
        raise ValueError("--right-shell-integrator requires shell-driven right valves")
    ring_left = bool(getattr(args, "shell_left_ring_refit", False))
    if ring_left:
        if right_valves is None:
            raise ValueError(
                "--shell-left-ring-refit needs the ring directory as --shell-right-valves"
            )
        args.shell_aortic_geometry = None
        args.shell_valve_placement = None
        args.shell_aortic_root_registration = "ring"
    if right_valves is not None:
        if (
            getattr(args, "coarse_flow", None) is None
            or getattr(args, "shell_valves", None) != "both"
            or (getattr(args, "shell_aortic_geometry", None) is None and not ring_left)
            or getattr(args, "native_shell_bundle", None) is not None
            or getattr(args, "passive_valves", None) is None
        ):
            raise ValueError(
                "--shell-right-valves needs --coarse-flow, --passive-valves and the "
                "fixed-frame --shell-valves both with the rounded AV (--shell-aortic-geometry)"
            )
        if getattr(args, "coarse_tricuspid_hydraulics", "native") != "native":
            raise ValueError("Right shells replace the structural tricuspid hydraulics")
        # the shells replace the reduced tricuspid; it is held, not solved.
        heart.passive_valves.hold_valves(("tricuspid",))
    elif getattr(args, "shell_right_valves_fork", False):
        raise ValueError("--shell-right-valves-fork needs --shell-right-valves")
    aortic_lumen = getattr(args, "aortic_lumen", None)
    if aortic_lumen is not None and getattr(args, "coarse_flow", None) is None:
        raise ValueError("--aortic-lumen requires --coarse-flow")
    if getattr(args, "aortic_wave", None) is not None and aortic_lumen is None:
        raise ValueError("--aortic-wave requires --aortic-lumen")
    if getattr(args, "coarse_flow", None) is not None:
        from cardioforger.coupling.coarse_coupling import CoarseFlowOptions

        if not args.resume and pericardial_sac is None:
            raise ValueError("Coarse flow requires an accepted checkpoint via --resume")
        heart.enable_coarse_flow(
            args.coarse_flow,
            options=CoarseFlowOptions(
                degree=args.coarse_flow_degree,
                aortic_area_gain=args.coarse_aortic_area_gain,
                mitral_area_gain=args.coarse_mitral_area_gain,
                iterations=args.coarse_flow_iterations,
                aortic_lumen_calibration=None if aortic_lumen is None else tuple(aortic_lumen),
                aortic_wave_geometry=(
                    None
                    if getattr(args, "aortic_wave", None) is None
                    else str(args.aortic_wave.resolve())
                ),
                tricuspid_hydraulics=getattr(args, "coarse_tricuspid_hydraulics", "native"),
                tricuspid_area_gain=getattr(args, "coarse_tricuspid_area_gain", 1.0),
                **(
                    {
                        "right_valve_hydraulics": "shell",
                        "right_valve_area_ceilings_m2": right_valve_ceilings(
                            right_valves, args.case
                        ),
                    }
                    if right_valves is not None
                    else {}
                ),
            ),
            **(
                {"interface_recovery": args.coarse_interface_recovery}
                if getattr(args, "coarse_interface_recovery", "reference") != "reference"
                else {}
            ),
        )
        if (
            getattr(args, "coarse_joint_newton", False)
            or getattr(args, "coarse_trial_warm_start", False)
            or getattr(args, "coarse_allow_converged_seed", False)
        ):
            from cardioforger.coupling.coarse_coupling import (
                CoarseCouplingAcceleration,
            )

            heart.coarse_flow.acceleration = CoarseCouplingAcceleration(
                joint_newton=args.coarse_joint_newton,
                joint_iterations=args.coarse_joint_iterations,
                joint_linear_tolerance=args.coarse_joint_linear_tolerance,
                joint_mechanical_relative=numerical_value(
                    heart, "coupling", "joint_mechanical_relative", 1e-5
                ),
                joint_interface_fraction=numerical_value(
                    heart, "coupling", "joint_interface_fraction", 0.5
                ),
                joint_secant_relative=numerical_value(
                    heart, "coupling", "joint_secant_relative", 1e-4
                ),
                trial_warm_start=args.coarse_trial_warm_start,
                allow_converged_seed=getattr(args, "coarse_allow_converged_seed", False),
            )
        if getattr(args, "shell_valves_replace_reduced_gates", False):
            heart.coarse_flow.override_replaced_diagnostic = True
        heart.coarse_flow.set_area_coupling(
            getattr(args, "shell_area_coupling", "lagged"),
            getattr(args, "shell_area_relaxation", 0.5),
        )
        if (
            getattr(args, "shell_valves", None) is not None
            and getattr(args, "native_shell_bundle", None) is None
        ):
            from cardioforger.components.shell_heart_valves import ShellHeartValves

            aortic_refit = None
            if getattr(args, "shell_aortic_attachment_refit", None) is not None:
                from cardioforger.valves.shell_annular_refit import load_annular_refit

                aortic_refit = load_annular_refit(
                    args.shell_aortic_attachment_refit,
                    valve_path=Path(args.passive_valves) / "aortic.npz",
                )
            chosen = ("aortic", "mitral") if args.shell_valves == "both" else (args.shell_valves,)
            heart.coarse_flow.area_override = ShellHeartValves(
                args.device,
                valves=chosen,
                modulus_factor=args.shell_valve_modulus_factor,
                modulus_factors={
                    **(
                        {"mitral": args.shell_mitral_modulus_factor}
                        if args.shell_mitral_modulus_factor is not None
                        else {}
                    ),
                    **(
                        {
                            "tricuspid": args.shell_tricuspid_modulus_factor,
                            "pulmonary": args.shell_pulmonary_modulus_factor,
                        }
                        if right_valves is not None
                        else {}
                    ),
                }
                or None,
                right_valves_directory=right_valves,
                left_ring_refit=ring_left,
                ring_mitral=not getattr(args, "shell_mitral_reference", False),
                leak_m2=args.shell_valve_leak_mm2 * 1e-6,
                preset=getattr(args, "shell_valve_preset", "v1"),
                executor=getattr(args, "shell_valve_executor", "graph"),
                frame_every_s=getattr(args, "shell_valve_frame_every_ms", 4.0) * 1e-3,
                aortic_geometry=getattr(args, "shell_aortic_geometry", None),
                aortic_prepared_definition=(
                    Path(args.passive_valves) / "aortic.npz"
                    if getattr(args, "shell_aortic_geometry", None) is not None
                    else None
                ),
                aortic_graph_dtype=getattr(args, "shell_aortic_graph_dtype", "float64"),
                aortic_steps_per_replay=getattr(args, "shell_aortic_steps_per_replay", 1),
                aortic_wall_candidates=getattr(args, "shell_aortic_wall_candidates", 128),
                aortic_wall_execution=getattr(args, "shell_aortic_wall_execution", "reference"),
                aortic_force_execution=getattr(args, "shell_aortic_force_execution", "reference"),
                aortic_attachment_refit=aortic_refit,
                aortic_root_profile=getattr(args, "shell_aortic_root_profile", None),
                papillary_follow=(
                    json.loads(Path(args.shell_papillary_follow).read_text())
                    if getattr(args, "shell_papillary_follow", None) is not None
                    else None
                ),
                placement=(
                    json.loads(Path(args.shell_valve_placement).read_text())
                    if getattr(args, "shell_valve_placement", None) is not None
                    else None
                ),
            )
    _resolve_actual_simulation_numerics(args, heart)
    if args.resume:
        state = load_checkpoint(
            args.resume,
            heart,
            **(
                {"allow_numerical_policy_change": True}
                if getattr(args, "allow_numerical_policy_change", False)
                else {}
            ),
            allow_mechanical_timestep_change=requested_dt_ms is not None,
            allow_activation_timestep_change=getattr(args, "activation_max_dt_ms", None)
            is not None,
            allow_acceptance_tolerance_change=bool(acceptance_arguments),
            allow_invalid_deformation_policy_change=getattr(
                args, "allow_invalid_deformation_policy_change", False
            ),
            **(
                {"allow_electrical_diffusion_policy_change": True}
                if getattr(args, "allow_electrical_diffusion_policy_change", False)
                else {}
            ),
            allow_activation_sequence_change=getattr(
                args, "allow_activation_sequence_change", False
            ),
            allow_pressure_stopping_policy_change=getattr(
                args, "allow_pressure_stopping_policy_change", False
            ),
            allow_newmark_policy_change=getattr(args, "allow_newmark_policy_change", False),
            allow_passive_valve_initialization=getattr(args, "initialize_passive_valves", False),
            **(
                {"allow_passive_valve_parameter_change": True}
                if getattr(args, "allow_passive_valve_parameter_change", False)
                else {}
            ),
            passive_valve_initialization=getattr(
                args, "passive_valve_initialization", "equilibrium"
            ),
            allow_contact_penalty_change=getattr(args, "allow_contact_penalty_change", False),
            allow_hemodynamic_tuning_change=getattr(args, "allow_hemodynamic_tuning_change", False),
            allow_coarse_flow_initialization=getattr(args, "initialize_coarse_flow", False),
            **(
                {"allow_coarse_tricuspid_hydraulics_change": True}
                if getattr(args, "allow_coarse_tricuspid_hydraulics_change", False)
                else {}
            ),
            **(
                {"allow_electrical_timestep_change": True}
                if getattr(args, "allow_electrical_timestep_change", False)
                else {}
            ),
            **({"checkpoint_digest": checkpoint_digest} if checkpoint_digest is not None else {}),
            expected_sha256=getattr(args, "resume_sha256", None),
            **(
                {"electrical_rest_fork": True}
                if getattr(args, "electrical_rest_fork", False)
                else {}
            ),
            **(
                {"allow_right_valve_shell_fork": True}
                if getattr(args, "shell_right_valves_fork", False)
                else {}
            ),
            **(
                {"allow_right_shell_integrator_change": True}
                if getattr(args, "right_shell_integrator", None) is not None
                else {}
            ),
        )
        override = getattr(getattr(heart, "coarse_flow", None), "area_override", None)
        sidecar = shell_valve_state_path(args.resume)
        if (
            override is not None
            and sidecar.exists()
            and getattr(args, "shell_valve_state", "resume") == "resume"
        ):
            shell_state = torch.load(sidecar, weights_only=True)
            fusion = getattr(args, "shell_aortic_commissural_fusion", None)
            saved_fusion = (
                shell_state.get("physical_configuration", {})
                .get("rounded_aortic", {})
                .get("commissural_fusion")
            )
            if fusion is not None and saved_fusion is not None:
                override.configure_aortic_commissural_fusion(fusion, activate=False)
            right_fork = right_valves is not None and (
                "tricuspid" not in shell_state["valves"]
                or (
                    ring_left
                    and "left_ring_refit" not in (shell_state.get("physical_configuration") or {})
                )
            )
            if right_fork and not getattr(args, "shell_right_valves_fork", False):
                raise ValueError(
                    "The checkpoint shell history has no right shells; add them with the "
                    "explicit --shell-right-valves-fork"
                )
            fork = override.load_state_dict(
                shell_state, float(state.time_s), **({"right_fork": True} if right_fork else {})
            )
            if right_fork:
                (args.output / "right-valve-shell-fork.json").write_text(
                    json.dumps(
                        {
                            **fork,
                            "source_checkpoint": str(Path(args.resume).resolve()),
                            "source_shell_state": str(sidecar.resolve()),
                            "right_valves_directory": str(right_valves),
                            "heart_fork": getattr(heart, "timestep_fork_provenance", None),
                        },
                        indent=2,
                        allow_nan=False,
                        default=str,
                    )
                    + "\n"
                )
            if fusion is not None and saved_fusion is None:
                from uuid import uuid4

                loaded_run_id = heart.run_id
                audit = override.configure_aortic_commissural_fusion(fusion, activate=True)
                audit["loaded_run_id"] = loaded_run_id
                audit["source_run_id"] = getattr(heart, "electrical_rest_fork_provenance", {}).get(
                    "source_run_id", loaded_run_id
                )
                heart.run_id = uuid4().hex
                audit["target_run_id"] = heart.run_id
                heart.jacobian = None
                heart.coarse_flow.jacobian = None
                audit["source_checkpoint"] = str(args.resume.resolve())
                audit["source_shell_state"] = str(sidecar.resolve())
                (args.output / "aortic-commissural-fusion-fork.json").write_text(
                    json.dumps(audit, indent=2, allow_nan=False) + "\n"
                )
            print(json.dumps({"shell_valve_state": str(sidecar)}), flush=True)
        elif getattr(args, "shell_aortic_commissural_fusion", None) is not None:
            raise ValueError("Commissural fusion requires strict original shell sidecar resume")
    else:
        heart.startup_retry_on_failure = bool(getattr(args, "retry_on_failure", False))
        try:
            state = heart.initial_state()
        finally:
            _write_passive_valve_initialization(args.output, heart)
        if getattr(args, "startup_acceptance", "record") == "require":
            require_accepted_startup(heart)
    if getattr(args, "shell_aortic_commissural_fusion", None) is not None and (
        not args.resume or getattr(args, "native_shell_bundle", None) is not None
    ):
        raise ValueError("Commissural fusion requires a rounded-shell checkpoint resume")
    if getattr(args, "native_shell_bundle", None) is not None:
        initialize_native_shell_valves(args, heart, state)
    initialize_reporting(heart, state)
    rows = report_history(args.output, heart, state, resume=args.resume is not None)
    invalid_log = None
    if invalid_policy.logging:
        invalid_log = InvalidDeformationLog(
            args.output,
            invalid_policy,
            resume_clock_s=state.time_s if args.resume else None,
            carry_from=(
                Path(args.resume).parent / LOG_FILE
                if args.resume and not getattr(args, "electrical_rest_fork", False)
                else None
            ),
        )
    voltage_frames = None
    beat = voltage_tap = None
    from cardioforger.core.beat_record import VoltageTap, open_writer_for_run

    record_beat = not getattr(args, "no_beat_record", False)
    if record_beat:
        beat = open_writer_for_run(
            args,
            heart,
            state,
            frame_arrays(heart, state, getattr(args, "export_circulation", False)),
            mechanical_dt_s=mechanical_dt,
            voltage_every_ms=getattr(args, "voltage_frames_every_ms", None),
            ecg_output=getattr(args, "ecg_output", None) if getattr(args, "ecg", None) else None,
        )
        beat_holder.append(beat)
        if invalid_log is not None:
            beat.manifest["invalid_deformation"] = invalid_log.summary()
        if beat.fold_voltage:
            voltage_tap = VoltageTap()
    if getattr(args, "voltage_frames_every_ms", None) is not None:
        from cardioforger.diagnostics.voltage_frames import configure_coupled_frames

        voltage_frames = configure_coupled_frames(args, heart, state, mechanical_dt)
        if voltage_tap is not None:
            voltage_frames.route_to(voltage_tap, keep_files=False)
        voltage_frames.index["coupled_sampling"]["configuration"] = configuration_identity(heart)
        voltage_recorders.append(voltage_frames)
        voltage_frames.observe(heart.electrical.voltage, state.time_s)
        voltage_frames.flush()
    elif getattr(args, "voltage_frame_nodes", None) is not None:
        raise ValueError("Voltage frame nodes require --voltage-frames-every-ms")
    ecg_recorder = None
    if getattr(args, "ecg", None) is not None:
        from cardioforger.ecg.cli import configure_recorder

        ecg_recorder, ecg_output = configure_recorder(heart, args)
    if getattr(args, "electrical_iteration_trace", False):
        heart.electrical.enable_iteration_trace()
    electrical_regions = None
    if getattr(args, "electrical_region_trace", False):
        from cardioforger.diagnostics.electrical_regions import ElectricalRegions

        electrical_regions = ElectricalRegions(heart.electrical, args.case / "case.npz")
    shell_override = getattr(getattr(heart, "coarse_flow", None), "area_override", None)
    if hasattr(shell_override, "prepare_execution"):
        # Device-resident shell executors compile and capture here, outside the timed steps.
        prepared = shell_override.prepare_execution(mechanical_dt)
        if prepared:
            print(json.dumps({"shell_interval_graphs_prepared": prepared}), flush=True)
    from cardioforger.coupling.shell_overlap import LaggedShellOverlap

    overlap = getattr(args, "shell_valve_overlap_ep", False)
    if overlap is None:
        overlap = execution_resources is not None and LaggedShellOverlap.applies(heart)
    if overlap:
        if execution_resources is None:
            raise ValueError("Shell overlap requires the runner's managed execution scope")
        execution_resources.enter_context(LaggedShellOverlap(heart))
        print(json.dumps({"shell_valve_overlap_ep": True}), flush=True)
    from cardioforger.coupling import ep_pipeline

    if ep_pipeline.applies(heart):
        # EP(n+1) beside the mechanics of step n, committed only after validation.
        if execution_resources is None:
            raise ValueError("The electrical pipeline requires the runner's execution scope")
        pipeline = execution_resources.enter_context(ep_pipeline.ElectricalPipeline(heart))
        print(json.dumps({"ep_pipeline": pipeline.metadata()}), flush=True)
    torch.cuda.synchronize()
    setup_seconds = time.perf_counter() - started
    initial = heart.displacement_reference_position
    segment_start_time_s = state.time_s
    solver_budgets = {
        "newton": args.newton_iterations,
        "bicgstab": args.linear_iterations,
        "electrical_pcg": args.electrical_iterations,
        "pressure_coupling": args.coupling_iterations,
        "cuda_graphs": args.cuda_graphs,
        "linear_solve_options": asdict(heart.mechanics.linear_solve_options),
    }
    if heart.retry_policy != "conservative":
        solver_budgets["retry_policy"] = heart.retry_policy
    if heart.mechanics.newton_solve_options != NewtonSolveOptions():
        solver_budgets["newton_solve_options"] = asdict(heart.mechanics.newton_solve_options)
    if heart.pressure_globalization.enabled:
        solver_budgets["pressure_globalization"] = asdict(heart.pressure_globalization)
    if heart.pressure_stopping.enabled:
        solver_budgets["pressure_stopping"] = heart.pressure_stopping.metadata()
    if getattr(heart.electrical, "diffusion_solver", "fixed") != "fixed":
        solver_budgets["electrical_solver"] = heart.electrical.diffusion_solver
    conduction = getattr(heart.electrical, "conduction", None)
    if getattr(conduction, "diffusion_solver", "fixed") != "fixed":
        solver_budgets["purkinje_solver"] = conduction.diffusion_solver
    if getattr(args, "ionic_execution", "generic") != "generic":
        solver_budgets["ionic_execution"] = [
            population.execution_metadata for _, population in heart.electrical.populations
        ]
    if getattr(args, "electrical_input_execution", "reference") != "reference":
        solver_budgets["electrical_input_execution"] = args.electrical_input_execution
    if hasattr(heart, "ionic_precision_history"):
        solver_budgets["ionic_precision_history"] = heart.ionic_precision_history
    if beat is not None:
        export_frame(
            args.output,
            heart,
            state,
            getattr(args, "export_circulation", False),
            record=(beat, voltage_tap, True),
            **frame_options,
        )

    def write_metrics():
        """Write the complete metrics document for all accepted rows so far."""
        valves = getattr(heart, "passive_valves", None)
        report = {
            "gpu": torch.cuda.get_device_name(args.device),
            "setup_seconds": setup_seconds,
            "checkpoint_hash_execution": getattr(args, "checkpoint_hash_execution", "synchronous"),
            "mechanical_nodes": len(heart.case.nodes),
            "mechanical_tetrahedra": len(heart.case.cells),
            "electrical_nodes": heart.electrical.count,
            "contact": heart.contact is not None,
            "mechanical_feedback": heart.feedback is not None,
            "steps": rows,
            "source": heart.case.metadata,
            "run_id": heart.run_id,
            "configuration": configuration_identity(heart),
            **(
                {"startup_repeats": heart.startup_retries}
                if getattr(heart, "startup_retries", None)
                else {}
            ),
            "physics_mode": "corrected",
            "displacement_reference_time_s": heart.displacement_reference_time_s,
            "segment_start_time_s": segment_start_time_s,
            "clinical_realism_validated": False,
            "solver_budgets": solver_budgets,
            "half_step_retry": heart.half_step_report(),
            "numerical_policy": getattr(args, "numerical_policy_snapshot", None),
            "mechanical_dt_seconds": mechanical_dt,
            "timestep_fork_provenance": getattr(heart, "timestep_fork_provenance", None),
        }
        if hasattr(heart, "electrical_rest_fork_provenance"):
            report["electrical_rest_fork_provenance"] = heart.electrical_rest_fork_provenance
        if hasattr(heart, "invalid_deformation_fork_provenance"):
            report["invalid_deformation_fork_provenance"] = (
                heart.invalid_deformation_fork_provenance
            )
        if invalid_log is not None:
            report["invalid_deformation"] = invalid_log.summary()
        if hasattr(heart, "native_shell_initialization"):
            report["native_shell_initialization"] = heart.native_shell_initialization
        if valves is not None:
            report["passive_valve_graph_warmups"] = getattr(valves, "graph_warmups", 2)
        temporary = args.output / "metrics.partial.json"
        temporary.write_text(_metrics_text(report, encoded_rows))
        temporary.replace(args.output / "metrics.json")

    encoded_rows = []
    metrics_written = [len(rows)]
    from cardioforger.core import host_reads

    deferred_output = None
    if beat is not None and beat.world_shells is None:
        # The host-only record append of an accepted step runs during the next step,
        # once its EP work is queued (CoupledHeart.deferred_host_work).
        deferred_output = host_reads.DeferredOutput(args.device)
        heart.deferred_host_work = deferred_output.run
    for i in range(args.steps):
        if capture_after is not None and i == capture_after:
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
        step_range = gpu_profile.region(f"step {i}")
        step_range.__enter__()
        work_before = snapshot_work(heart.mechanics)
        step_start_s = state.time_s
        begin = time.perf_counter()
        try:
            with gpu_profile.region("heart.step"):
                if ecg_recorder is None:
                    state = (
                        heart.step(state, retry_on_failure=True)
                        if args.retry_on_failure
                        else heart.step(state)
                    )
                else:
                    from cardioforger.ecg.recorder import record_accepted_step

                    state = record_accepted_step(
                        heart, state, ecg_recorder, retry_on_failure=args.retry_on_failure
                    )
        except Exception as error:
            invalid_stop = getattr(heart, "last_step_invalid_deformation_stop", None)
            if invalid_log is not None and invalid_stop is not None:
                invalid_log.record_stop(invalid_stop)
                if beat is not None:
                    beat.manifest["invalid_deformation"] = invalid_log.summary()
                write_metrics()
                metrics_written[0] = len(rows)
            if getattr(heart, "coarse_flow", None) is None:
                if getattr(heart, "half_step_events", None):
                    write_metrics()  # the failed half-step retry is part of the record
                if ecg_recorder is not None:
                    _flush_failed_step_ecg(ecg_recorder, ecg_output, error)
                raise
            # Public step rollback has restored the accepted EP/fluid histories.
            # Preserve that state before exiting so a difficult valve transition
            # does not discard accepted work since the regular checkpoint.
            failure = {
                "error_type": type(error).__name__,
                "error": str(error),
                "last_accepted_time_s": state.time_s,
                "accepted_steps_this_segment": i,
            }
            if getattr(heart, "last_step_interface_failures", None):
                failure["solver_interface_failures"] = heart.last_step_interface_failures
            if getattr(heart, "half_step_events", None):
                failure["half_step_retry"] = heart.half_step_report()
            if invalid_log is not None:
                failure["invalid_deformation"] = invalid_log.summary()
            valves = getattr(heart, "passive_valves", None)
            if valves is not None:
                failure["passive_valve_graph_warmups"] = getattr(valves, "graph_warmups", 2)
            if getattr(valves, "trial_recovery", "reference") != "reference":
                failure["passive_valve_trial_recovery"] = valves.trial_recovery_report()
            flow = getattr(heart, "coarse_flow", None)
            if flow is not None and hasattr(flow, "last_rejected_report"):
                failure["coarse_flow"] = {
                    key: value.detach().cpu().tolist() if isinstance(value, torch.Tensor) else value
                    for key, value in flow.last_rejected_report.items()
                }
            checkpoint_sha256 = None
            try:
                if deferred_output is not None:
                    deferred_output.flush()
                if frame_writer is not None:
                    frame_writer.drain()
                if beat is not None:
                    beat.checkpoint()
                save_checkpoint(args.output / "checkpoint-last-accepted.pt", heart, state)
                save_shell_valve_state(args.output / "checkpoint-last-accepted.pt", heart, state)
                if ecg_recorder is not None:
                    import hashlib

                    checkpoint_sha256 = hashlib.sha256(
                        (args.output / "checkpoint-last-accepted.pt").read_bytes()
                    ).hexdigest()
            except Exception as checkpoint_error:
                failure["checkpoint_error"] = repr(checkpoint_error)
            if ecg_recorder is not None:
                ecg_error = _flush_failed_step_ecg(
                    ecg_recorder, ecg_output, error, checkpoint_sha256=checkpoint_sha256
                )
                if ecg_error is not None:
                    failure["ecg_error"] = ecg_error
            (args.output / "failure.json").write_text(json.dumps(failure, indent=2))
            if metrics_written[0] != len(rows):
                write_metrics()
            raise
        if deferred_output is not None:
            # Normally already run inside the step; raises a deferred output error here.
            with gpu_profile.region("io.deferred"):
                deferred_output.flush()
        invalid_cells = None if invalid_log is None else heart.last_step_invalid_deformation_cells
        if invalid_cells:
            invalid_log.record(step_start_s, invalid_cells)
            if beat is not None:
                beat.manifest["invalid_deformation"] = invalid_log.summary()
        if voltage_frames is not None:
            voltage_frames.observe(
                heart.electrical.voltage, state.time_s, endpoint=i == args.steps - 1
            )
        with gpu_profile.region("step.synchronize"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        report_range = gpu_profile.region("io.report")
        report_range.__enter__()
        diagnostics = heart.last_diagnostics.detach().cpu().tolist()
        row = {
            "time_s": state.time_s,
            "mechanical_dt_seconds": mechanical_dt,
            "wall_seconds": elapsed,
            "mechanical_relative_residual": diagnostics[0],
            "minimum_jacobian": diagnostics[1],
            "volume_mismatch_ml": diagnostics[2],
            "postdamping_volume_mismatch_ml": float(heart.postdamping_volume_mismatch.cpu()),
            "next_pressure_damping_factor": state.damping_factor,
            "electrical_relative_residual": diagnostics[3],
            "maximum_tension_pa": diagnostics[4],
            "maximum_displacement_mm": float(
                torch.linalg.vector_norm(state.mechanics.position - initial, dim=1).max().cpu()
            )
            * 1000,
            "pressure_mmhg_lv_ra_rv_la": state.pressure_mmhg.detach().cpu().tolist(),
            "solver_budgets": getattr(heart, "last_step_solver_budgets", solver_budgets),
            "solver_retry_count": getattr(heart, "last_step_retry_count", 0),
            "linear_work": report_work(heart.mechanics, work_before),
        }
        if invalid_log is not None:
            row["invalid_deformation_cells"] = len(invalid_cells or ())
        av_node = getattr(getattr(heart.electrical, "conduction", None), "av_node", None)
        if av_node is not None:
            row["av_node"] = av_node.report()
        if getattr(args, "electrical_iteration_trace", False):
            row["electrical_cg"] = heart.electrical.take_iteration_trace()
        if electrical_regions is not None:
            row["electrical_regions"] = electrical_regions.observe(heart.electrical)
        if row["solver_retry_count"]:
            row["solver_attempt_diagnostics"] = heart.last_step_attempt_diagnostics
            row["solver_attempt_budgets"] = heart.last_step_attempt_solver_budgets
            row["solver_attempt_strategies"] = heart.last_step_attempt_strategies
        if getattr(heart, "last_step_interface_failures", None):
            row["solver_interface_failures"] = heart.last_step_interface_failures
        if getattr(heart, "last_step_half_step", None):
            row["half_step_retry"] = {**heart.last_step_half_step, "step_index": i}
        if getattr(heart, "ep_pipeline", None) is not None:
            row["ep_pipeline"] = heart.ep_pipeline.report()
        valves = getattr(heart, "passive_valves", None)
        contact_profile = getattr(getattr(heart, "contact", None), "penalty_profile", None)
        if contact_profile is not None:
            row["contact_penalty_ramp_gain"] = contact_profile.gain.detach().cpu().item()
        if getattr(heart, "coarse_flow", None) is not None:
            row["coarse_flow"] = heart.coarse_flow.report()
        if valves is not None:
            from cardioforger.valves.valve_system import VALVE_NAMES

            # One transfer per dtype instead of one synchronizing read per entry.
            row["passive_valves"] = {
                name: host_reads.batched_tree(diagnostics)
                for name, diagnostics in zip(VALVE_NAMES, valves.last_diagnostics, strict=True)
            }
            row["passive_valve_graph_warmups"] = getattr(valves, "graph_warmups", 2)
            if getattr(valves, "gradient_backend", "reference") != "reference":
                row["passive_valve_gradient_backend"] = valves.gradient_backend
            if getattr(valves, "trial_recovery", "reference") != "reference":
                row["passive_valve_trial_recovery"] = valves.trial_recovery_report()
            if valves.backend == "cuda_graph_guarded":
                row["passive_valve_solver"] = {
                    "backend": valves.backend,
                    "short_newton_budget": 2,
                    "full_newton_budgets": [
                        model.options.newton_iterations for model in valves.models
                    ],
                    "cumulative_pressure_trials": dict(valves.guard_statistics),
                    "fallback_start": "original accepted leaflet history, never the short trial",
                }
        if heart.pressure_stopping.enabled:
            row["pressure_stopping"] = heart.last_pressure_stopping
            row["pressure_stopping_attempts"] = heart.last_step_attempt_pressure_stopping
        rows.append(row)
        print(json.dumps(row), flush=True)
        report_range.__exit__(None, None, None)
        if beat is not None and ((i + 1) % args.export_every == 0 or i == args.steps - 1):
            with gpu_profile.region("io.export"):
                override = getattr(getattr(heart, "coarse_flow", None), "area_override", None)
                _record_accepted_shell_frame(override, float(state.time_s))
                export_frame(
                    args.output,
                    heart,
                    state,
                    getattr(args, "export_circulation", False),
                    record=(beat, voltage_tap, False),
                    deferred=deferred_output,
                    **frame_options,
                )
        if (i + 1) % args.checkpoint_every == 0 or i == args.steps - 1:
            with gpu_profile.region("io.checkpoint"):
                if deferred_output is not None:
                    deferred_output.flush()
                if frame_writer is not None:
                    frame_writer.drain()
                if beat is not None:
                    beat.checkpoint()
                save_checkpoint(args.output / "checkpoint.pt", heart, state)
                save_shell_valve_state(args.output / "checkpoint.pt", heart, state)
                if voltage_frames is not None:
                    voltage_frames.flush()
                if ecg_recorder is not None:
                    import hashlib

                    ecg_recorder.flush(
                        ecg_output,
                        checkpoint_sha256=file_sha256(args.output / "checkpoint.pt"),
                    )
        metrics_every = getattr(args, "metrics_write_every", 1)
        if (
            (i + 1) % metrics_every == 0
            or (i + 1) % args.checkpoint_every == 0
            or i == args.steps - 1
        ):
            with gpu_profile.region("io.metrics"):
                write_metrics()
            metrics_written[0] = len(rows)
        step_range.__exit__(None, None, None)
        if capture_after is not None and i == args.steps - 1:
            torch.cuda.synchronize()
            torch.cuda.profiler.stop()
    if deferred_output is not None:
        heart.deferred_host_work = None
        deferred_output.flush()
    override = getattr(getattr(heart, "coarse_flow", None), "area_override", None)
    if override is not None and not callable(getattr(override, "world_record_static", None)):
        override.finalize(args.output / "shell-valves")
    return 0


def initialize_native_shell_valves(args, heart, state):
    """Attach native geometry only after the main checkpoint is restored."""
    import torch

    from cardioforger.components.native_shell_heart import NativeShellHeartValves

    flow = getattr(heart, "coarse_flow", None)
    if flow is None or not args.resume or getattr(args, "shell_valves", None) is None:
        raise ValueError("Native shells require --resume, --coarse-flow and --shell-valves")
    native_state = None
    if getattr(args, "shell_valve_state", "resume") == "resume":
        sidecar = shell_valve_state_path(args.resume)
        if not sidecar.exists():
            raise ValueError(
                "Native shell resume requires a format-3 sidecar; use an explicit "
                "--shell-valve-state restart with a prepared insertion-reference bundle"
            )
        native_state = torch.load(sidecar, weights_only=True)
        if native_state.get("format") != 3:
            raise ValueError(
                "Native shell resume requires format 3; local shell states require an explicit fork"
            )
    chosen = ("aortic", "mitral") if args.shell_valves == "both" else (args.shell_valves,)
    override = NativeShellHeartValves(
        args.device,
        bundle_path=args.native_shell_bundle,
        source_positions_m=state.mechanics.position,
        initial_time_s=float(state.time_s),
        valves=chosen,
        modulus_factor=args.shell_valve_modulus_factor,
        modulus_factors=(
            {"mitral": args.shell_mitral_modulus_factor}
            if args.shell_mitral_modulus_factor is not None
            else None
        ),
        leak_m2=args.shell_valve_leak_mm2 * 1e-6,
        preset=getattr(args, "shell_valve_preset", "v1"),
        native_state=native_state,
        automatic_frames=False,
    )
    flow.area_override = override
    heart.native_shell_initialization = {
        "bundle_path": str(args.native_shell_bundle),
        "physical_configuration": override.physical_configuration,
        "source_initialization": override.initialization_provenance,
        "mode": "resume" if native_state is not None else "new-reference-history",
        "accepted_time_s": float(state.time_s),
    }
    print(
        json.dumps(
            {
                "native_shell_bundle": str(args.native_shell_bundle),
                "native_shell_state": "resume" if native_state is not None else "restart",
                "native_initialization": "saved accepted history"
                if native_state is not None
                else "new prepared-reference history; zero velocity and zero applied pressure",
                "native_geometry_time_s": float(state.time_s),
            }
        ),
        flush=True,
    )


def shell_valve_state_path(checkpoint):
    """Sidecar of a checkpoint holding the experimental shell-valve state."""
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(checkpoint.stem + ".shell-valves.pt")


def right_valve_directory(args):
    """Prepared right-valve shell directory of ``--shell-right-valves`` (None for 'none')."""
    value = getattr(args, "shell_right_valves", None)
    if value is None or str(value) == "none":
        return None
    return Path(value)


def right_valve_ceilings(directory, case_directory):
    """Prepared TV/PV orifice-disk areas (hydraulic ceilings); checks the mechanics case."""
    from cardioforger.core.right_valves_prepare import load_right_valves

    arrays, _ = load_right_valves(directory, case_path=Path(case_directory) / "case.npz")
    return tuple(float(arrays[name]["disk_area_m2"]) for name in ("tricuspid", "pulmonary"))


def save_shell_valve_state(checkpoint, heart, state):
    """Save the shell leaflets beside the checkpoint (not part of its identity)."""
    import torch

    flow = getattr(heart, "coarse_flow", None)
    override = getattr(flow, "area_override", None)
    if override is None or not hasattr(override, "state_dict"):
        return
    path = shell_valve_state_path(checkpoint)
    temporary = path.with_name(path.name + ".partial")
    report = flow.last_report or {}
    accepted_pressure = report.get(
        "leaflet_pressure_pa_mv_tv_av_pv", report.get("leaflet_pressure_pa_mv_tv_av")
    )
    torch.save(
        override.state_dict(float(state.time_s), accepted_pressure_pa_mv_tv_av=accepted_pressure),
        temporary,
    )
    temporary.replace(path)


def frame_arrays(heart, state, circulation=False):
    """Host arrays of one accepted state: the content of an older ``frame-*.npz``."""
    tension = state.activation.values[:, 9] * heart.activation.tmax * heart.activation.active
    arrays = {
        "position": state.mechanics.position,
        "velocity": state.mechanics.velocity,
        "acceleration": state.mechanics.acceleration,
        "stretch": heart.stretch(state.mechanics.position),
        "tension_pa": tension,
    }
    valves = getattr(heart, "passive_valves", None)
    if valves is not None:
        arrays.update(valves.export_arrays(state.passive_valves, state.mechanics.position))
        arrays["pressure_mmhg_lv_ra_rv_la"] = state.pressure_mmhg
        arrays["circulation"] = state.circulation
    elif circulation:
        arrays["pressure_mmhg_lv_ra_rv_la"] = state.pressure_mmhg
        arrays["circulation"] = state.circulation
    if getattr(heart, "coarse_flow", None) is not None:
        arrays.update(heart.coarse_flow.export_arrays(state))
    return {key: value.detach().cpu().numpy() for key, value in arrays.items()}


def _record_accepted_shell_frame(override, time_s):
    # WORLD unified output owns its frames; it has no older shell sidecar.
    if getattr(override, "accepted_support_motion", False) and not callable(
        getattr(override, "world_record_static", None)
    ):
        override.record_accepted_frame(time_s)


def export_frame(
    output, heart, state, circulation=False, *, writer=None, record=None, deferred=None
):
    """Intentional output boundary, outside every device solver iteration.

    ``record`` is ``(BeatRecordWriter, voltage_source, initial)``. With a
    ``deferred`` holder the host-only append of the copied arrays runs later.
    """
    if record is None:
        raise ValueError("Simulation output requires a unified beat writer")
    arrays = frame_arrays(heart, state, circulation)
    if record is not None:
        beat, voltage_source, initial = record
        override = getattr(getattr(heart, "coarse_flow", None), "area_override", None)
        if beat.world_shells is not None:
            from cardioforger.core.world_shell_record import recording_view

            snapshot = recording_view(
                override.export_snapshot(),
                beat.world_shells,
                time_s=float(state.time_s),
                initial=initial,
            )
        else:
            snapshot = (
                override.export_snapshot(float(state.time_s))
                if override is not None and hasattr(override, "export_snapshot")
                else None
            )
        voltage = None if voltage_source is None else voltage_source.take(float(state.time_s))
        if deferred is not None and beat.world_shells is None and not initial:
            time_s = float(state.time_s)
            deferred.submit(
                lambda: beat.append(time_s, arrays, shell=snapshot, voltage=voltage, initial=False)
            )
            return
        beat.append(float(state.time_s), arrays, shell=snapshot, voltage=voltage, initial=initial)


if __name__ == "__main__":
    raise SystemExit(main())
