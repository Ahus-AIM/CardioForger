"""Command handlers of the ECG package and the recorder setup of a simulation."""

import hashlib
import json

from cardioforger.ecg.config import ECGConfig
from cardioforger.ecg.prepare import prepare_real
from cardioforger.ecg.projector import ECGProjector
from cardioforger.ecg.recorder import ECGRecorder


def handle(args):
    if args.command == "ecg-prepare":
        config = (
            None
            if args.config is None
            else ECGConfig.from_dict(json.loads(args.config.read_text()))
        )
        metadata = prepare_real(
            args.electrical_prepared, args.feedback_prepared, args.output, config=config
        )
        print(
            json.dumps(
                {
                    "prepared": str(args.output),
                    "shape": metadata["shape"],
                    "backend": metadata["backend"],
                }
            )
        )
        return 0
    raise ValueError(f"Unknown ECG command: {args.command}")


def _acceptance_description(heart):
    """Describe the actual policy; keep original default manifest text identical."""
    from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances

    policy = getattr(heart, "acceptance_tolerances", AcceptanceTolerances())
    if policy == AcceptanceTolerances():
        return (
            "Public coupled step: finite diagnostics; mechanical residual <=1e-7, "
            "minJ >0, pressure-volume error <=1e-7 ml, EP residual <=2e-10; "
            "named ionic/Land admissibility counts zero. Recording never changes acceptance."
        )
    return (
        "Public coupled step: finite diagnostics; numerical thresholds "
        + json.dumps(policy.metadata(), sort_keys=True)
        + "; minJ >0; named ionic/Land admissibility counts zero and feedback flags zero "
        "when enabled. cavity_volume_ml bounds converged pressure-root closure; "
        "postdamping mismatch is reported separately. Recording never changes acceptance."
    )


def configure_recorder(heart, args):
    projector = ECGProjector(args.ecg, device=args.device, precision=args.ecg_precision)
    projector.validate_source(heart.electrical)
    output = args.ecg_output or args.output / "ecg"
    from cardioforger.core.checkpoint import configuration_identity

    identity = {
        "run_id": heart.run_id,
        "configuration": configuration_identity(heart),
        "case_source_sha256": heart.case.metadata["source_sha256"],
    }
    options = {
        "source_identity": identity,
        "start_time_s": heart.electrical.time_seconds,
        "native_dt_s": heart.electrical.dt_seconds,
        "sample_period_s": args.ecg_sample_ms * 0.001,
        "sampling_origin_s": heart.electrical.time_origin_seconds,
        "clock_mode": heart.electrical.clock_mode,
        "time_origin_s": heart.electrical.time_origin_seconds,
        "acceptance_policy": _acceptance_description(heart),
    }
    if (output / "manifest.json").exists():
        if not args.resume:
            raise ValueError("ECG output exists; an explicit matching resume is required")
        recorder = ECGRecorder.resume(
            projector,
            output,
            **options,
            checkpoint_sha256=hashlib.sha256(args.resume.read_bytes()).hexdigest(),
        )
    else:
        recorder = ECGRecorder(projector, **options)
    return recorder, output
