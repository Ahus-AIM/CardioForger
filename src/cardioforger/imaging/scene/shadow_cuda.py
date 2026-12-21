"""Launch the unchanged straight-ray thorax attenuation model without sample arrays."""

import math
from pathlib import Path

import numpy as np
import torch

_MODULES = {}
_KINDS = {"box": 0, "cylinder": 1, "capsule": 2, "ellipsoid": 3}


def _module(index):
    import cupy

    if index not in _MODULES:
        source = Path(__file__).with_name("shadow_kernels.cu").read_text()
        _MODULES[index] = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
    return _MODULES[index]


def _packet(layer, time_s, frequency_hz, alphas, baseline):
    frame, motion, model, field = layer.frame, layer.respiration, layer.model, layer.exclusion
    a = motion.amplitude(time_s) if motion.enabled else 0.0
    angle = motion.rotation_rad * a
    c, s = math.cos(angle), math.sin(angle)
    rotation = (1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c)
    geometry = (
        *frame.origin,
        *[v for row in frame.axes for v in row],
        *rotation,
        *motion.pivot_m,
        *[v * a for v in motion.translation_m],
        *model.torso.centre,
        *[h - model.torso.radius for h in model.torso.half],
        model.torso.radius,
        model.cavity_depth_m,
        *field.origin,
        field.spacing_m,
        field.reach_m + field.spacing_m,
        field.margin_m + field.slack_m,
    )
    rows = []
    for name, body in model.occluders():
        if body.kind not in _KINDS:
            raise ValueError(f"fused shadowing does not support {body.kind}")
        if body.kind in ("cylinder", "capsule") and body.axis not in (0, 1, 2):
            raise ValueError("fused shadow body axis must be 0, 1 or 2")
        sampled = name in ("scene:lung_right", "scene:lung_left", "scene:liver")
        if sampled and body.kind != "ellipsoid":
            raise ValueError("sampled organ shadowing needs ellipsoids")
        if body.kind == "box":
            params = body.half
        elif body.kind == "ellipsoid":
            params = body.radii
        else:
            params = (body.radius, body.half_length, 0.0)
        rows.append(
            (
                _KINDS[body.kind],
                int(sampled),
                *body.centre,
                *params,
                getattr(body, "axis", 0),
                2 * max(alphas[name] - baseline, 0.0) * (frequency_hz / 1e6),
            )
        )
    if len(geometry) != 41:
        raise ValueError("invalid fused shadow geometry packet")
    if field.distance.dtype != torch.float32 or not field.distance.is_contiguous():
        raise ValueError("fused shadow exclusion field must be contiguous float32")
    reuse = getattr(layer, "shadow_packet_reuse", False)
    if not isinstance(reuse, bool):
        raise ValueError("shadow_packet_reuse must be boolean")
    key = (
        geometry,
        tuple(rows),
        id(field.distance),
        field.distance._version,
        str(layer.device),
        str(field.distance.device),
        field.distance.data_ptr(),
        reuse,
    )
    old_key, packet = layer._shadow_cuda_cache
    damaged = (
        reuse and packet is not None and any(packet[index]._version != 0 for index in (0, 1, 3, 4))
    )
    if key != old_key or damaged:
        # Body coordinates and their outward intervals are independent of the
        # respiratory pose. Reuse only their exact packed values on the same
        # device; attenuation/frequency changes remain part of the row key.
        # A fresh pose/field packet is still formed at every actual clock.
        reuse_bodies = (
            reuse
            and packet is not None
            and old_key[1] == key[1]
            and old_key[4:6] == key[4:6]
            and packet[1]._version == 0
            and packet[4]._version == 0
        )
        layer._shadow_cuda_cache = (None, None)
        import cupy

        g = torch.tensor(geometry, dtype=torch.float64, device=layer.device)
        bodies = (
            packet[1]
            if reuse_bodies
            else torch.tensor(rows, dtype=torch.float64, device=layer.device)
        )
        gi = torch.empty((42, 2), dtype=torch.float32, device=layer.device)
        bi = (
            packet[4]
            if reuse_bodies
            else torch.empty((len(rows), 13, 2), dtype=torch.float32, device=layer.device)
        )
        index = g.device.index
        if index is None:
            index = torch.cuda.current_device()
        with (
            torch.cuda.device(index),
            cupy.cuda.Device(index),
            cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
        ):
            arrays = tuple(cupy.from_dlpack(v) for v in (g, bodies, gi, bi))
            _module(index).get_function("prepare_shadow_intervals")(
                (1,),
                (128,),
                (
                    arrays[0],
                    arrays[1],
                    np.int32(0 if reuse_bodies else len(rows)),
                    arrays[2],
                    arrays[3],
                ),
            )
        packet = (g, bodies, field.distance, gi, bi)
        layer._shadow_cuda_cache = (key, packet)
    return packet


def _shadowing_forward(
    layer,
    points,
    origin,
    time_s,
    frequency_hz,
    alphas,
    baseline,
    samples,
    dtype,
    *,
    geometry_backend=None,
    sample_backend=None,
    diagnostics=False,
):
    """Same factors with interval filters or the original ``fp64`` CUDA kernel.

    Diagnostics return per-ray [active bodies, zero chords certified, lattice
    queries, original DP lattice fallbacks]. They do not change the model.
    """
    import cupy

    mode = geometry_backend or getattr(layer, "shadow_geometry_backend", "auto")
    if mode not in ("auto", "interval", "fp64"):
        raise ValueError("shadow geometry backend must be auto, interval or fp64")
    adaptive = mode != "fp64"
    sample_mode = sample_backend or getattr(layer, "shadow_sample_backend", "auto")
    if sample_mode not in ("auto", "direct"):
        raise ValueError("shadow sample backend must be auto or direct")
    shared_samples = (
        adaptive
        and sample_mode == "auto"
        and isinstance(samples, (int, np.integer))
        and 1 <= samples <= 128
    )
    if diagnostics and not adaptive:
        raise ValueError("shadow diagnostics require interval geometry")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("shadow output dtype must be float32 or float64")
    points = points.to(device=layer.device, dtype=torch.float64).contiguous()
    origin = (
        torch.as_tensor(origin, dtype=torch.float64, device=layer.device).reshape(3).contiguous()
    )
    # Explicit no_grad callers may still pass tensors carrying requires_grad.
    # DLPack exports values, while the opt-in wrapper owns the derivative.
    if points.requires_grad:
        points = points.detach()
    if origin.requires_grad:
        origin = origin.detach()
    out = torch.empty(len(points), dtype=dtype, device=layer.device)
    counters = (
        torch.empty((len(points), 4), dtype=torch.int32, device=points.device)
        if diagnostics
        else None
    )
    if not len(points):
        return (out, counters) if diagnostics else out
    geometry, bodies, field, gi, bi = _packet(layer, time_s, frequency_hz, alphas, baseline)
    index = points.device.index
    if index is None:
        index = torch.cuda.current_device()
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        arrays = tuple(cupy.from_dlpack(x) for x in (points, origin, geometry, bodies, field, out))
        suffix = "f32" if dtype == torch.float32 else "f64"
        name = "thorax_shadow_" + ("shared_" if shared_samples else "interval_" if adaptive else "")
        name += ("diagnostic_" if diagnostics else "") + suffix
        args = (
            arrays[0],
            np.int64(len(points)),
            arrays[1],
            arrays[2],
            arrays[3],
            np.int32(len(bodies)),
            arrays[4],
            *[np.int32(v) for v in field.shape],
            np.int32(samples),
        )
        if adaptive:
            args += (
                cupy.from_dlpack(gi),
                cupy.from_dlpack(bi),
                arrays[5],
                cupy.from_dlpack(counters) if diagnostics else np.uint64(0),
            )
        else:
            args += (arrays[5],)
        _module(index).get_function(name)(
            (min((len(points) + 127) // 128, 4096),),
            (128,),
            args,
            shared_mem=8 * samples if shared_samples else 0,
        )
    return (out, counters) if diagnostics else out


def shadowing(
    layer,
    points,
    origin,
    time_s,
    frequency_hz,
    alphas,
    baseline,
    samples,
    dtype,
    *,
    geometry_backend=None,
    sample_backend=None,
    diagnostics=False,
):
    """Unchanged fused factors; optional first derivatives in points and origin.

    Backward replays the Torch CUDA reference in bounded chunks, holding discrete
    body/sample/exclusion membership fixed. Tangencies, clipped-interval ties,
    sample membership changes and exclusion-grid boundaries are not smooth.
    Exact segment quadric tangencies fail explicitly. Other boundaries retain
    the reference's selected one-sided branch. No second derivatives, body-pose,
    exclusion-field, time, frequency or material-parameter gradients are supplied.
    """
    options = dict(
        geometry_backend=geometry_backend, sample_backend=sample_backend, diagnostics=diagnostics
    )
    if torch.is_grad_enabled():
        values = {
            "time_s": time_s,
            "frequency_hz": frequency_hz,
            "baseline": baseline,
            "samples": samples,
            **{f"alpha[{name}]": value for name, value in alphas.items()},
        }
        for name, value in values.items():
            if torch.is_tensor(value) and value.requires_grad:
                raise NotImplementedError(f"thorax shadow {name} gradients are unsupported")
        if layer.exclusion.distance.requires_grad:
            raise NotImplementedError("thorax exclusion-field gradients are unsupported")
        point_grad = torch.is_tensor(points) and points.requires_grad
        origin_grad = torch.is_tensor(origin) and origin.requires_grad
        if point_grad or origin_grad:
            from .shadow_autograd import shadowing_with_grad

            return shadowing_with_grad(
                layer,
                points,
                origin,
                time_s,
                frequency_hz,
                alphas,
                baseline,
                samples,
                dtype,
                options,
            )
    return _shadowing_forward(
        layer, points, origin, time_s, frequency_hz, alphas, baseline, samples, dtype, **options
    )
