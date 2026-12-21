"""Built-in execution and numerical-policy defaults of ``cardioforger simulate``.

``EXECUTION_DEFAULTS`` is the production policy (solver optimization of 17-): ``simulate`` uses it
without any option. ``REFERENCE_DEFAULTS`` holds the value each option had as its built-in default
before that date. Launch profiles of schema 1, the seed stage and ``bootstrap.run_simulation`` were
written against those values; ``pin_reference_defaults`` states them explicitly so that their
resolved configuration is unchanged. Model parameters, inputs and output cadence are not listed
here: they stay arguments.
"""

# Option name -> built-in value. True/False are on/off options (``--name`` / ``--no-name``).
EXECUTION_DEFAULTS = {
    "electrical-solver": "conditional_fp32_audited",
    "purkinje-solver": "conditional_fp32_audited",
    "electrical-fp32-refresh": "operator_revision",
    "ionic-execution": "selective_fp32",
    "mechanical-vector-backend": "fused_reduce",
    "linear-operator": "assembled_full",
    "linear-termination": "conditional",
    "preconditioner": "amg",
    "preconditioner-reuse": 8,
    "fiber-stretch-backend": "fused",
    "coupling-iterations": 4,
    "coarse-interface-recovery": "cached_restart",
    "coarse-joint-linear-tolerance": 1e-3,
    "passive-valve-gradient-backend": "reuse",
    "passive-valve-trial-recovery": "substep",
    "shell-aortic-graph-dtype": "float32",
    "shell-aortic-steps-per-replay": 25,
    "shell-aortic-wall-execution": "static_closest_cached",
    "shell-aortic-force-execution": "hybrid_device_bp",
    "frame-write-execution": "threaded",
    "checkpoint-hash-execution": "background",
    "metrics-write-every": 10,
    "cuda-graphs": True,
    "skip-converged-linear-solves": True,
    "inexact-newton": True,
    "newton-exit-when-converged": True,
    "force-only-residuals": True,
    "coarse-joint-newton": True,
    "coarse-allow-converged-seed": True,
    "retry-on-failure": True,
    # None: overlap the lagged shell advance with the EP interval whenever the attached
    # shells support it (coupling.shell_overlap.LaggedShellOverlap.applies).
    "shell-valve-overlap-ep": None,
}

REFERENCE_DEFAULTS = {
    "electrical-solver": "fixed",
    "purkinje-solver": "fixed",
    "electrical-fp32-refresh": "every_solve",
    "ionic-execution": "specialized_scheduled",
    "mechanical-vector-backend": "torch",
    "linear-operator": "element",
    "linear-termination": "fixed",
    "preconditioner": "element",
    "preconditioner-reuse": 1,
    "fiber-stretch-backend": "torch",
    "coupling-iterations": 8,
    "coarse-interface-recovery": "reference",
    "coarse-joint-linear-tolerance": 1e-4,
    "passive-valve-gradient-backend": "reference",
    "passive-valve-trial-recovery": "reference",
    "shell-aortic-graph-dtype": "float64",
    "shell-aortic-steps-per-replay": 1,
    "shell-aortic-wall-execution": "reference",
    "shell-aortic-force-execution": "reference",
    "frame-write-execution": "synchronous",
    "checkpoint-hash-execution": "synchronous",
    "metrics-write-every": 1,
    "cuda-graphs": False,
    "skip-converged-linear-solves": False,
    "inexact-newton": False,
    "newton-exit-when-converged": False,
    "force-only-residuals": False,
    "coarse-joint-newton": False,
    "coarse-allow-converged-seed": False,
    "retry-on-failure": False,
    "shell-valve-overlap-ep": False,
}

# The audited FP32 diffusion solvers carry their own tolerance and cable budget; any other solver
# keeps the unset options (2e-10 and the cable module's cap of 20).
AUDITED_SOLVER = "conditional_fp32_audited"
AUDITED_ELECTRICAL_TOLERANCE = 1e-6
AUDITED_PURKINJE_ITERATIONS = 32


def resolve_solver_dependent_defaults(args):
    """Fill the unset tolerance and cable budget of the audited FP32 solvers in place."""
    if (
        getattr(args, "electrical_tolerance", None) is None
        and getattr(args, "electrical_solver", None) == AUDITED_SOLVER
    ):
        args.electrical_tolerance = AUDITED_ELECTRICAL_TOLERANCE
    if (
        getattr(args, "purkinje_iterations", None) is None
        and getattr(args, "purkinje_solver", None) == AUDITED_SOLVER
    ):
        args.purkinje_iterations = AUDITED_PURKINJE_ITERATIONS
    return args


def pin_reference_defaults(command):
    """Append every reference value that ``command`` does not state itself; returns it."""
    for key, value in REFERENCE_DEFAULTS.items():
        if "--" + key in command or "--no-" + key in command:
            continue
        if value is False:
            command.append("--no-" + key)
        elif value is True:
            command.append("--" + key)
        else:
            command.extend(("--" + key, str(value)))
    return command
