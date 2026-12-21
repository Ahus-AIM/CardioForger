"""Canonical source preparation with explicitly approximate coherent PSF formation.

Only scanner point responses are cached. Every output frame updates source motion,
interfaces, blood, tissue ownership and material-path attenuation from saved states.
"""

import time
from dataclasses import replace

import numpy as np
import torch

from . import noise
from .coherent_psf import CoherentPSF
from .psf_calibration import ensure_bank


def validate_protocol(protocol):
    r = protocol.realism
    if (
        protocol.harmonic != 2
        or r.physical_transmit != 1
        or r.receive_shadow != 1
        or r.myocardial_delay != 0
        or r.temporal_mode != "frame_snapshot"
    ):
        raise ValueError(
            "coherent_psf requires harmonic2, physical_transmit=1, receive_shadow=1, "
            "myocardial_delay=0 and frame_snapshot B-mode; use native for other acquisitions"
        )
    if protocol.exposure_reference is None:
        raise ValueError("coherent_psf requires an explicit shared exposure reference")
    if protocol.depth_m > 0.22:
        raise ValueError("The current point-response bank supports depth up to 22 cm")


def frame_window(frames, start, end):
    """Retain the saved endpoints bracketing the whole acquisition packet."""
    times = np.array([frame.time_s for frame in frames])
    low = max(0, int(np.searchsorted(times, start, side="right")) - 1)
    high = min(len(frames), int(np.searchsorted(times, end, side="left")) + 1)
    if times[0] > start + 1e-9 or times[-1] < end - 1e-9 or high - low < 2:
        raise ValueError("Saved source frames do not bracket the requested US packet")
    return frames[low:high], low


def snapshot_starts(protocol, frame_times, count):
    """Requested display cadence with explicitly recorded saved-state quantization."""
    requested = protocol.start_time_s + protocol.frame_interval_s * np.arange(count)
    if protocol.snapshot_clock == "requested":
        return requested, requested.copy()
    saved = np.asarray(frame_times, dtype=float)
    right = np.minimum(np.searchsorted(saved, requested), len(saved) - 1)
    left = np.maximum(right - 1, 0)
    chosen = np.where(abs(saved[left] - requested) <= abs(saved[right] - requested), left, right)
    actual = saved[chosen]
    if np.any(np.diff(actual) <= 0):
        raise ValueError("Saved motion cannot supply distinct frames at the requested cadence")
    if requested[0] < saved[0] - 1e-9 or requested[-1] > saved[-1] + 1e-9:
        raise ValueError("Saved motion does not cover the requested snapshot clock")
    return actual, requested


@torch.no_grad()
def render(renderer, prepared, frames):
    from .record_support import ensure_scene_record
    from .renderer import USResult, anatomical_material_binding

    p = prepared.protocol
    validate_protocol(p)
    layer = (
        next((x for x in prepared.imaging_scene.layers if hasattr(x, "anatomy_identity")), None)
        if prepared.imaging_scene is not None
        else None
    )
    if layer is None or layer.attenuation_policy != "material_paths":
        raise ValueError("coherent_psf requires the prepared anatomy and material_paths policy")
    setup = time.perf_counter()
    ensure_scene_record(prepared, frames)
    bank, digest = ensure_bank(p, p.psf_bank)
    psf = CoherentPSF(bank, p, device=prepared.device)
    engine = prepared.engine
    floor = None if p.noise_floor_db is None else noise.polar_sigma(engine, p.noise_floor_db)
    post = (
        None
        if p.noise_floor_post_gain_db is None
        else noise.polar_post_gain_sigma(engine, p.noise_floor_post_gain_db)
    )
    sigma = (
        None
        if p.receive_noise_db is None or floor is not None
        else noise.channel_sigma(engine, p.receive_noise_db)
    )
    torch.cuda.synchronize(prepared.device)
    setup_s = time.perf_counter() - setup
    count = p.frames if renderer.max_frames is None else min(p.frames, renderer.max_frames)
    starts, requested_starts = snapshot_starts(p, [f.time_s for f in frames], count)
    transmits = starts[:, None] + p.pulse_repetition_interval_s * np.arange(p.transmits)[None]
    images, envelopes, indices, records = [], [], [], []
    # One blood transport/census history across the sequence, even though source
    # preparation is called once per frame. Never reuse it across acquisitions.
    prepared.scene["_fast_blood_sequence"] = {}
    try:
        for k, phase in enumerate(starts):
            window, offset = frame_window(
                frames, phase, transmits[k, -1] + p.pulse_repetition_interval_s
            )
            prepared.protocol = replace(p, start_time_s=float(phase), frames=1)
            torch.cuda.synchronize(prepared.device)
            begin = time.perf_counter()
            source = renderer.render(prepared, window, sources_only=True)
            torch.cuda.synchronize(prepared.device)
            source_s = time.perf_counter() - begin
            native_noise = None
            generator = noise.frame_generator(renderer.seed, k, prepared.device)
            if floor is not None:
                native_noise = noise.polar(engine, generator, floor)
            if post is not None:  # second, independent draw from the same frame generator
                term = noise.polar(engine, generator, post)
                native_noise = term if native_noise is None else native_noise + term
            if floor is None and sigma is not None:
                for tx in range(p.transmits):
                    value = engine.beamform(tx, sigma * engine.receive_noise(generator))
                    native_noise = value if native_noise is None else native_noise + value
            _, envelope, image, formation = psf.render(
                source, noise_iq=native_noise, gain_db=p.gain_db
            )
            torch.cuda.synchronize(prepared.device)
            records.append(
                {
                    "time_s": float(phase),
                    "source_preparation_s": source_s,
                    "new_geometry_total_s": time.perf_counter() - begin,
                    "source_rows": len(source.q),
                    "source_appearance": (
                        prepared.scene["realism_runtime"].metadata()
                        if prepared.scene.get("realism_runtime") is not None
                        else None
                    ),
                    "formation": formation,
                }
            )
            images.append(image)
            envelopes.append(envelope)
            i = offset + int(np.argmin([abs(f.time_s - phase) for f in window]))
            indices.append(np.full(p.transmits, i, dtype=np.int64))
            del source
    finally:
        prepared.protocol = p
        prepared.scene.pop("_fast_blood_sequence", None)
    properties, assignment = prepared.materials.properties, prepared.materials.assignment
    metadata = {
        "modality": "ultrasound",
        "renderer": "USRenderer",
        "image_formation": {
            "method": "coherent_psf",
            "approximate": True,
            "qualification": "experimental; visual equivalence to native is not established",
            "known_difference": "Deep myocardium can be brighter than the native calculation",
            "cached_cardiac_images": False,
            "point_response_bank": str(bank),
            "point_kernels_sha256": digest,
            "receiver_noise": (
                noise.describe_polar(engine, p.noise_floor_db, p.noise_floor_post_gain_db)
                if floor is not None
                else None
                if sigma is None
                else noise.describe(engine, p.receive_noise_db)
            ),
            "frames": records,
        },
        "execution": {"canonical_source_preparation": True, "device": str(prepared.device)},
        "protocol": p.to_dict(),
        "config_hashes": {
            "role_assignment_sha256": assignment.sha256,
            "acoustic_materials_sha256": prepared.base_materials_sha256 or properties.sha256,
            "acoustic_materials_effective_sha256": properties.sha256,
            "protocol_sha256": p.sha256,
            "protocol_identity": p.identity(),
        },
        "anatomical_material_binding": anatomical_material_binding(prepared),
        "mesh_identity": prepared.parts.mesh_identity,
        "probe": {"pose": prepared.scene["probe"].to_dict()},
        "frames": {
            "supplied": len(frames),
            "bmode_frames_rendered": count,
            "source_geometry_times_s": np.broadcast_to(starts[:, None], transmits.shape).tolist(),
            "used": [{"time_s": f.time_s, "source_sha256": f.source_identity} for f in frames],
            "source_time_policy": "frame_snapshot",
            "snapshot_clock": p.snapshot_clock,
            "requested_frame_times_s": requested_starts.tolist(),
            "maximum_clock_quantisation_s": float(np.max(abs(starts - requested_starts))),
        },
        "scatterers": {
            "seed": renderer.seed,
            "blood_per_mm3": p.blood_scatterers_per_mm3,
            "tissue_per_mm3": p.scatterers_per_mm3,
            "scene": prepared.imaging_scene.metadata(),
        },
        "timing_s": {
            "total_s": sum(x["new_geometry_total_s"] for x in records),
            "initial_formation_setup_s": setup_s,
            "scope": "total is fresh moving-source generation, excluding initial preparation; "
            "the imaging runner job wall time includes complete setup and export",
        },
    }
    return USResult(
        bmode=torch.stack(images),
        envelope=torch.stack(envelopes),
        frame_times_s=starts,
        transmit_times_s=transmits,
        frame_index=np.stack(indices),
        exposure_reference=torch.as_tensor(p.exposure_reference, device=prepared.device),
        probe=prepared.scene["probe"],
        cartesian_extent_m=engine.cartesian_extent_m,
        metadata_dict=metadata,
    )
