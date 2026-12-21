"""Native scanner unit-response calibration for coherent PSF generation."""

import gc
import hashlib
import json
import math
import os
import time
import uuid
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from cardioforger.core.artifacts import artifact_root

from .beamform import create_beamformer
from .engine import USEngine
from .lung_clutter import scanner_receive
from .pressure_boundary import PressureBoundarySources
from .protocol import load_protocol
from .realism_propagation import PropagationOperator


def calibrate(protocol_path, output):
    """Native unit-point responses; cached scanner state, not cached heart echoes."""
    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    original = load_protocol(protocol_path)
    step_r, step_a = 0.00005, math.radians(0.1)
    tail = original.reverberation.echoes * original.reverberation.delay_s
    half_r = max(32, math.ceil((tail * original.speed_of_sound_m_s / 2 + 0.001) / step_r))
    half_a = 48
    # The unit-response patch holds fewer lines than a wide acquisition has focused transmits.
    # Validation is passed with one transmit, then the true count is restored: every transmit is
    # still beamformed below, and those without support on the local patch are skipped exactly.
    p = replace(
        original,
        transmits=1,
        samples_axial=2 * half_r + 1,
        lines=2 * half_a + 1,
        depth_gain="geometric",
    )
    object.__setattr__(p, "transmits", original.transmits)
    radial = torch.arange(-half_r, half_r + 1, device="cuda:0") * step_r
    angular = torch.arange(-half_a, half_a + 1, device="cuda:0") * step_a
    depths = (0.04, 0.10, 0.16, 0.22)
    edge = original.sector_angle_deg / 2 - 5
    angles = np.deg2rad([-edge, 0.0, edge])
    kernels = []
    reports = []
    for kind in ("diffuse", "myocardial", "pressure"):
        depth_rows = []
        for depth in depths:
            angle_rows = []
            for angle in angles:
                r, a = torch.meshgrid(depth + radial, float(angle) + angular, indexing="ij")
                pixels = torch.stack((r * a.sin(), torch.zeros_like(r), r * a.cos()), -1)

                def factory(protocol, element_x, scheme, _pixels, samples, local_pixels=pixels):
                    return create_beamformer(
                        protocol, element_x, scheme, local_pixels.reshape(-1, 3), samples
                    )

                engine = USEngine(
                    p,
                    "cuda:0",
                    beamformer_factory=factory,
                    minimum_record_duration_s=16384 / p.sampling_rate_hz,
                )
                q = torch.tensor(
                    [[depth * math.sin(angle), 0, depth * math.cos(angle)]],
                    device="cuda:0",
                    dtype=torch.float32,
                )
                amplitude = q.new_tensor([0 if kind == "pressure" else 1])
                mask = torch.tensor([kind == "myocardial"], device=q.device)
                pressure = (
                    PressureBoundarySources(0, -q / q.norm(dim=1, keepdim=True))
                    if kind == "pressure"
                    else None
                )
                operator = PropagationOperator(engine, calibration=True)
                frame = operator.prepare_frame(
                    q, amplitude, myocardial_mask=mask, pressure_boundary=pressure
                )
                polar = None
                with torch.no_grad():
                    for tx in range(p.transmits):
                        if not engine.beamformer.plan[tx]:
                            continue  # exact zero support on this local calibration patch
                        value = engine.beamform(tx, frame.simulate_transmit(tx))
                        polar = value if polar is None else polar + value
                # Remove only the common carrier/global phase. Kernels retain
                # native relative complex structure, gain, harmonics and tails.
                phase = torch.angle(polar[half_r, half_a])
                carrier = 4 * math.pi * p.receive_frequency_hz / p.speed_of_sound_m_s * radial
                baseband = polar * torch.exp(-1j * (phase + carrier[:, None]))
                angle_rows.append(baseband.cpu().numpy().astype(np.complex64))
                reports.append(
                    dict(
                        kind=kind,
                        radial_m=depth,
                        angle_rad=float(angle),
                        centre_abs=float(polar[half_r, half_a].abs()),
                        phase_removed_rad=float(phase),
                    )
                )
                print("Calibrated", kind, depth, float(angle), flush=True)
                del frame, operator, engine, polar, baseband
                # Calibration engines contain a documented reference cycle.
                gc.collect()
            depth_rows.append(angle_rows)
        kernels.append(depth_rows)
    np.savez(
        output / "point-kernels.npz",
        kernels=np.asarray(kernels),
        depths_m=np.asarray(depths),
        angles_rad=angles,
        axial_step_m=step_r,
        angular_step_rad=step_a,
    )
    torch.cuda.synchronize()
    metadata = dict(
        kind="model_diagnostic_native_point_response_calibration",
        status="complete",
        protocol=original.to_dict(),
        calibration_s=time.perf_counter() - start,
        reports=reports,
        limits=[
            "Scanner-only unit responses, no cardiac RF/IQ image is cached.",
            "Global phase aligned to the chief ray; relative complex PSF retained.",
            "Finite local support, spatial interpolation and pressure projection need review.",
            "Receiver noise is added separately through the native RF receiver.",
        ],
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


SCANNER_KEYS = (
    "array",
    "transmit",
    "medium",
    "receive",
    "receive_f_number",
    "sector_angle_deg",
    "aberration",
    "reverberation",
    "numerical",
    "scattering",
)


def scanner_signature(protocol):
    values = protocol.to_dict()
    return signature(values)


def signature(values):
    result = {key: values.get(key) for key in SCANNER_KEYS}
    result["receive"] = scanner_receive(result.get("receive") or {}) or None
    return result


def ensure_bank(protocol, explicit=None):
    """Reuse only compatible scanner point responses, never cardiac image data.

    Serialize builders for the same scanner. Failed builds remain beside the cache
    with their input protocol; a partially written bank is never selected.
    """
    import fcntl

    from cardioforger.core.hashing import file_sha256

    if explicit is not None:
        directory = Path(explicit).resolve()
    else:
        identity = {
            "scanner": scanner_signature(protocol),
            "calibration_source": file_sha256(Path(__file__)),
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        parent = artifact_root() / "cardiac/us-psf-cache-v1"
        parent.mkdir(parents=True, exist_ok=True)
        directory = parent / key
        with (parent / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not directory.exists():
                temporary = parent / f"{key}.building-{uuid.uuid4().hex}"
                spec = parent / f"{temporary.name}-protocol.json"
                spec.write_text(json.dumps(protocol.to_dict(), indent=2) + "\n")
                calibrate(spec, temporary)
                metadata_path = temporary / "metadata.json"
                metadata = json.loads(metadata_path.read_text())
                metadata["point_kernels_sha256"] = file_sha256(temporary / "point-kernels.npz")
                metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
                os.rename(temporary, directory)
                spec.unlink()
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata.get("status") != "complete":
        raise ValueError("Scanner point-response calibration is incomplete")
    original = metadata["protocol"]
    if signature(original) != scanner_signature(protocol):
        raise ValueError("Scanner point-response bank differs from the requested acquisition")
    digest = file_sha256(directory / "point-kernels.npz")
    if metadata.get("point_kernels_sha256", digest) != digest:
        raise ValueError("Scanner point-response kernels changed after calibration")
    return directory, digest
