"""Late-arrival numerical support for image readouts, preserving raw RF APIs.

Only scatterers are restricted. Every upstream occluder and material field stays
in its original provider. The analytic pulse has tails, so this is a numerical
policy with canonical fallback, not a statement of compact physical support.
"""

import copy

import torch

from .beamform import DelayAndSum
from .pressure_boundary import PressureBoundarySources
from .propagation import DelayScreen


def _state(tensor):
    if tensor is None:
        return None
    if tensor.is_inference():
        return None
    return tensor, tensor._version


def mark_generated_response(engine):
    """Remember the generated response; arbitrary edited spectra stay canonical."""
    if not hasattr(engine, "class_pulse"):
        engine._readout_generated_response = None
        return
    engine._readout_generated_response = (
        _state(engine.class_pulse),
        _state(getattr(engine, "myocardial_transfer", None)),
    )


def _response_unchanged(engine):
    recorded = getattr(engine, "_readout_generated_response", None)
    if recorded is None:
        return False
    for old, current in zip(
        recorded, (engine.class_pulse, getattr(engine, "myocardial_transfer", None)), strict=True
    ):
        if current is None:
            if old is not None:
                return False
        elif (
            old is None
            or current is not old[0]
            or current.is_inference()
            or current._version != old[1]
        ):
            return False
    return True


def restrict_readout_frame(frame, *, guard_s=None):
    """Return a selected frame and diagnostics, or the unchanged canonical frame.

    Call only after structural source validation and before eager FMC formation.
    Fitted, arbitrary-response, calibration, raw-channel and unsupported receiver
    uses retain canonical evaluation. Inference spectra without version tracking
    are conservatively unsupported.
    """
    op, e = frame.operator, frame.engine
    info = {"execution": "reference", "input_sources": len(frame.q)}

    def reference(reason):
        info["reason"] = reason
        return frame, info

    if (
        torch.is_grad_enabled()
        or not frame.q.is_cuda
        or getattr(e, "fmc_geometry_execution", "reference") != "auto"
        or op.fixed_geometry is not None
        or op.calibration
        or op.gradient_support == "full"
    ):
        return reference("canonical context or requested derivatives")
    if not isinstance(op.physical, (int, float)) or op.physical != 1:
        return reference("requires the physical aperture endpoint")
    if not isinstance(op.material, (int, float)) or op.material != 0:
        return reference("material delay has no certified absolute bound")
    if e.protocol.harmonic != 1 or not _response_unchanged(e):
        return reference("unsupported harmonic or edited/versionless response")
    receiver = e.beamformer
    if type(receiver) is not DelayAndSum:
        return reference("custom receiver has no declared acquisition support")
    if getattr(e, "tensor_fmc_constants", None) is not None or hasattr(e, "tensor_reverberation"):
        return reference("fitted/custom spectral or echo controls")
    tensors = (frame.q, frame.A, frame.source_A, frame.W, frame.source_W, e.element_x)
    if any(
        t is not None
        and (t.requires_grad or torch.autograd.forward_ad.unpack_dual(t).tangent is not None)
        for t in tensors
    ):
        return reference("fitted source or aperture")
    if frame.payload is not None and not isinstance(frame.payload, PressureBoundarySources):
        return reference("custom pressure payload")
    if e.delay_screen is not None and type(e.delay_screen) is not DelayScreen:
        return reference("custom delay screen has no absolute bound")
    if not len(frame.q):
        return reference("empty source cloud")
    p = e.protocol
    screen_bound = 0 if e.delay_screen is None else 6 * e.delay_screen.config.delay_rms_s
    # This preserves the established wavelet guard; narrow pulses need more
    # temporal support. Causal echoes cannot make a late scatterer arrive early.
    tail = 12 / p.center_frequency_hz * max(1.0, 0.65 / p.receive_fractional_bandwidth)
    tail += 1e-6
    if guard_s is not None:
        if guard_s < tail + screen_bound:
            raise ValueError("Readout guard cannot shorten the configured numerical tail guard")
        tail = guard_s - screen_bound
    last, minimum_drive, maximum_drive = 0, float("inf"), -float("inf")
    for tx, plans in enumerate(receiver.plan):
        delay, apod = e.scheme.delays_and_apodization(tx)
        active = apod != 0
        if not bool(active.any()):
            continue
        minimum_drive = min(minimum_drive, float(delay[active].min()))
        maximum_drive = max(maximum_drive, float(delay[active].max()))
        for _, index, _fraction, weight in plans:
            last = max(last, int(torch.where(weight.abs() != 0, index + 1, 0).max()))
    if last <= 0 or minimum_drive == float("inf"):
        return reference("empty acquisition aperture")
    deadline = last / p.sampling_rate_hz + tail + screen_bound
    xlo, xhi = float(e.element_x.min()), float(e.element_x.max())
    q = frame.q
    x, y, z = (q[:, k].double() for k in range(3))
    transverse = y.square() + z.square()
    rmin = ((x - x.clamp(xlo, xhi)).square() + transverse).sqrt()
    rmax = (torch.maximum((x - xlo).abs(), (x - xhi).abs()).square() + transverse).sqrt()
    earliest = 2 * rmin / p.speed_of_sound_m_s + minimum_drive
    latest = 2 * rmax / p.speed_of_sound_m_s + maximum_drive + screen_bound
    echo_guard = p.reverberation.echoes * p.reverberation.delay_s
    record_end = e.samples / p.sampling_rate_hz
    # Keep possible circular-boundary contributions and invalid inputs so old
    # record bounds and validation failures are never hidden by restriction.
    keep = (earliest <= deadline) | (latest + echo_guard >= record_end - tail)
    keep |= ~torch.isfinite(q).all(1)
    for value in (frame.A, frame.source_A, frame.W, frame.source_W):
        if value is not None:
            finite = torch.isfinite(value)
            keep |= ~(finite if value.ndim == 1 else finite.all(1))
    ids = keep.nonzero().flatten()
    if not len(ids) or len(ids) == len(q):
        return reference("no useful nonempty readout restriction")
    result = copy.copy(frame)
    for name in ("q", "A", "mask", "source_A", "W", "source_W"):
        value = getattr(frame, name)
        setattr(result, name, None if value is None else value[ids])
    if frame.payload is not None:
        start = int((ids < frame.payload.source_start).sum())
        result.payload = PressureBoundarySources(start, result.W[start:])
    result.FMC = None
    result.formation = {}
    result._readout_source_indices = ids
    info.update(
        execution="late-arrival readout support",
        kept_sources=len(ids),
        last_adc_sample=last,
        tail_guard_s=tail,
        screen_bound_s=screen_bound,
        preserves="full source history, occluders and original class grid",
    )
    return result, info
