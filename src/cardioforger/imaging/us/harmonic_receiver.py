"""CUDA receiver for the two quadratures of one physical harmonic transmit."""

import math

import numpy as np
import torch
from torch.autograd.function import once_differentiable

from .harmonic_propagation import source_path_chunks
from .propagation import reverberate
from .realism_propagation import _cuda_module, _kb_correction, _kb_lut, _require_bank_memory
from .spectral_material import _compact_arguments

_CHUNK_INPUTS = 13
_DEPOSIT_GROUP_CHUNKS = 8
_SPECTRUM_ADJOINT_ELEMENTS = 8
_GRADIENT_ARGUMENTS = (0, 1, 4, 5, 6, 7, 8, 9, 10, 11)


class _HarmonicDepositAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bank, constants, attenuation, *chunks):
        ctx.constants = constants
        ctx.save_for_backward(attenuation, *chunks)
        return bank

    @staticmethod
    @once_differentiable
    def backward(ctx, cotangent):
        import cupy

        cotangent = cotangent.contiguous()
        index = cotangent.device.index or 0
        kernel = _cuda_module(index).get_function("form_harmonic_receiver_backward")
        result = [cotangent if ctx.needs_input_grad[0] else None, None, None]
        attenuation, *saved = ctx.saved_tensors
        attenuation_gradient = (
            attenuation.new_zeros(2, dtype=torch.float64) if (ctx.needs_input_grad[2]) else None
        )
        with (
            torch.cuda.device(index),
            cupy.cuda.Device(index),
            cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
        ):
            export = cupy.from_dlpack
            bank_gradient = export(cotangent.detach())
            empty = export(cotangent.new_empty(0))
            attenuation_data = export(attenuation.detach())
            attenuation_output = (
                empty if attenuation_gradient is None else export(attenuation_gradient)
            )
            elements = ctx.constants[0]
            for start in range(0, len(saved), _CHUNK_INPUTS):
                chunk = saved[start : start + _CHUNK_INPUTS]
                gradients = [None] * _CHUNK_INPUTS
                gradient_mask = 0 if attenuation_gradient is None else 1024
                outputs = []
                for bit, arg in enumerate(_GRADIENT_ARGUMENTS):
                    if ctx.needs_input_grad[3 + start + arg]:
                        # Summed chief gradients keep FP64 atomics even when
                        # individual screen-delay gradients are written in FP32.
                        dtype = torch.float64 if arg == 8 else chunk[arg].dtype
                        gradients[arg] = torch.zeros_like(chunk[arg], dtype=dtype)
                        gradient_mask |= 1 << bit
                    value = gradients[arg]
                    outputs.append(empty if value is None else export(value))
                if gradient_mask:
                    count = len(chunk[0])
                    kernel(
                        ((count * int(elements) + 255) // 256,),
                        (256,),
                        (
                            *(export(t.detach()) for t in chunk),
                            bank_gradient,
                            *outputs,
                            np.uint32(gradient_mask),
                            np.int32(count),
                            *ctx.constants,
                            attenuation_data,
                            attenuation_output,
                        ),
                    )
                result.extend(
                    None if gradient is None else gradient.to(source.dtype)
                    for source, gradient in zip(chunk, gradients, strict=True)
                )
        if attenuation_gradient is not None:
            result[2] = attenuation_gradient.to(attenuation.dtype)
        return tuple(result)


def _echo_transfer(config, rate, harmonic, frequency):
    """Frequency response of the same integer shifts as finite causal reverberation."""
    strength = config.strength * (config.harmonic_ratio if harmonic > 1 else 1.0)
    step = round(config.delay_s * rate)
    active = isinstance(strength, torch.Tensor) or strength != 0
    if active and step < 1:
        raise ValueError("reverberation delay must span at least one channel sample")
    response = torch.ones_like(frequency, dtype=torch.complex128)
    if active:
        phase = -2j * math.pi * frequency * (step / rate)
        for echo in range(1, config.echoes + 1):
            gain = strength * (1 - config.decay) * config.decay ** (echo - 1)
            response = response + gain * torch.exp(echo * phase)
    return response, step * config.echoes if active else 0


def _mix_receiver_banks(bank, cp, transfer, correction):
    n = cp.shape[-1]
    spectrum = torch.fft.fft(bank, dim=-1)[..., :n]
    return ((spectrum[0] + spectrum[1] * transfer.to(spectrum.dtype)) * cp[:, None]).sum(
        0
    ) * correction


def _receiver_spectrum(bank, cp, transfer, weighting, echoes):
    pieces = []
    for start in range(0, bank.shape[-1], 16):
        tile = bank[..., start : start + 16].transpose(-2, -1).contiguous()
        if echoes is not None:
            tile = reverberate(tile, *echoes)
        pieces.append(_mix_receiver_banks(tile, cp, transfer, weighting))
    return torch.cat(pieces)


class _HarmonicSpectrumAdjoint(torch.autograd.Function):
    """Transpose the linear receive filter without full-bank slice gradients."""

    @staticmethod
    def forward(ctx, bank, cp, transfer, weighting, echoes):
        filter_gradients = any(ctx.needs_input_grad[1:4])
        ctx.save_for_backward(cp, transfer, weighting, bank if filter_gradients else None)
        ctx.bank_shape, ctx.bank_dtype = bank.shape, bank.dtype
        ctx.echoes = echoes
        return _receiver_spectrum(bank, cp, transfer, weighting, echoes)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        cp, transfer, weighting, bank = ctx.saved_tensors
        dtype = ctx.bank_dtype
        samples, elements = ctx.bank_shape[-2:]
        bank_gradient = gradient.new_empty(ctx.bank_shape, dtype=dtype)
        pulse_gradient = torch.zeros_like(cp) if ctx.needs_input_grad[1] else None
        transfer_gradient = torch.zeros_like(transfer) if ctx.needs_input_grad[2] else None
        weight_gradient = torch.zeros_like(weighting) if ctx.needs_input_grad[3] else None
        transfer_value = transfer.to(dtype)
        band_dtype = torch.promote_types(dtype, cp.dtype)
        for start in range(0, elements, _SPECTRUM_ADJOINT_ELEMENTS):
            rows = slice(start, start + _SPECTRUM_ADJOINT_ELEMENTS)
            output_gradient = gradient[rows]
            band = (output_gradient * weighting.conj()).to(band_dtype)
            first = (band[None] * cp[:, None].conj()).to(dtype)
            spectrum = torch.stack((first, first * transfer_value.conj()))
            tile = torch.fft.ifft(spectrum, n=samples, dim=-1, norm="forward")
            del spectrum
            if ctx.echoes is not None:
                config, rate, harmonic = ctx.echoes
                step = round(config.delay_s * rate)
                strength = config.strength * (config.harmonic_ratio if harmonic > 1 else 1.0)
                if strength:
                    echoed = tile
                    tile = echoed.clone()
                    for echo in range(1, config.echoes + 1):
                        offset = echo * step
                        if offset >= samples:
                            break
                        gain = strength * (1 - config.decay) * config.decay ** (echo - 1)
                        tile[..., :-offset] += gain * echoed[..., offset:]
                    del echoed
            bank_gradient[..., rows].copy_(tile.transpose(-2, -1))
            del tile
            if bank is not None:
                primal = bank[..., rows].transpose(-2, -1).contiguous()
                if ctx.echoes is not None:
                    primal = reverberate(primal, *ctx.echoes)
                fft = torch.fft.fft(primal, dim=-1)[..., : cp.shape[-1]]
                del primal
                filtered = fft[0] + fft[1] * transfer_value
                if pulse_gradient is not None:
                    update = (band[None] * filtered.conj()).sum(1)
                    pulse_gradient += update if cp.is_complex() else update.real
                if transfer_gradient is not None:
                    update = (first * fft[1].conj()).sum((0, 1))
                    transfer_gradient += update if transfer.is_complex() else update.real
                if weight_gradient is not None:
                    signal = (filtered * cp[:, None]).sum(0)
                    update = (output_gradient * signal.conj()).sum(0)
                    weight_gradient += update if weighting.is_complex() else update.real
                    del signal
                del fft, filtered
        return bank_gradient, pulse_gradient, transfer_gradient, weight_gradient, None


def form_harmonic_receiver(
    frame,
    q,
    amplitude,
    mask,
    coefficient,
    path,
    lens,
    receive_paths,
    radius,
    *,
    shared_path_tiles=None,
):
    """Deposit scalar or directed pressure into the canonical KB6 class banks."""
    import cupy

    engine, operator = frame.engine, frame.operator
    p = engine.protocol
    device = q.device
    pressure = amplitude.ndim == 2
    frequency, correction = _kb_correction(engine)
    spectral = _compact_arguments(engine, frequency, correction, device, pressure=pressure)
    if spectral is None:
        return None
    cp, transfer, correction, config, rate, harmonic, _, _ = spectral
    if torch.is_grad_enabled():
        cp = engine.class_pulse
        myocardial_transfer = getattr(engine, "myocardial_transfer", None)
        if not pressure and myocardial_transfer is not None:
            transfer = myocardial_transfer[: len(frequency)]
    response, echo_tail = _echo_transfer(config, rate, harmonic, frequency)
    normals = amplitude / amplitude.norm(dim=1, keepdim=True).clamp_min(1e-30) if pressure else q
    weights = torch.stack(coefficient, dim=1).to(torch.complex64).contiguous()
    path, lens = path.float(), lens.float()
    elements = p.elements
    samples = 2 * engine.samples
    classes = engine.classes
    stored_classes = classes
    if radius is not None:
        upper_range = radius + float(path.amax())
        if math.isfinite(upper_range):
            # Radius bounds each physical receiver distance by the triangle
            # inequality. Allow float32 rounding through class interpolation.
            position = (classes - 1) * (upper_range / engine.max_path_m)
            rounding = 32 * torch.finfo(torch.float32).eps * classes
            stored_classes = min(classes, max(2, math.floor(position + rounding) + 2))
    # Adjacent CUDA lanes deposit neighboring receive elements. Transpose
    # only the small tiles consumed by the spectral transform afterward.
    shape = (2, stored_classes, samples, elements)
    _require_bank_memory(math.prod(shape) * 8, device)
    bank = torch.zeros(shape, device=device, dtype=torch.complex64)
    errors = torch.zeros(4, device=device, dtype=torch.int32)
    lut = _kb_lut(device)
    index = device.index or 0
    kernel = _cuda_module(index).get_function("form_harmonic_receiver")
    has_ranges = receive_paths is not None and receive_paths[3] is not None
    compact_delay = bool(shared_path_tiles) and shared_path_tiles[0][0].dtype == torch.float32
    if has_ranges:
        # Both legs retain FP64 arrival arithmetic. The receive leg is already
        # in oversampled sample coordinates and shared by every transmit.
        transmit_time = (path.double() / p.speed_of_sound_m_s + receive_paths[1]) * (
            2 * p.sampling_rate_hz
        ) + 6
    attenuation = getattr(engine, "tensor_harmonic_attenuation", None)
    live_attenuation = attenuation is not None
    if not live_attenuation:
        attenuation = q.new_empty(0)
    constants = (
        np.int32(elements),
        np.int32(samples),
        np.int32(classes),
        np.int32(stored_classes),
        np.int32(len(lut)),
        np.int32(pressure),
        np.int32(min(echo_tail, samples)),
        np.int32(has_ranges),
        np.float64(p.speed_of_sound_m_s),
        np.float64(p.sampling_rate_hz),
        np.float32(p.receive_frequency_hz * p.element_width_m / p.speed_of_sound_m_s),
        np.float32(0 if live_attenuation else engine.alpha_np_m),
        np.float32(0 if live_attenuation else engine.alpha_slope_np_m_hz * engine.sigma),
        np.float32(engine.max_path_m),
        np.float64(2 * math.pi * p.receive_frequency_hz / p.speed_of_sound_m_s),
        np.int32(compact_delay),
        np.int32(live_attenuation),
    )
    capture_adjoint = torch.is_grad_enabled()
    adjoint_inputs = []
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        export = cupy.from_dlpack
        common = tuple(
            export(v.detach() if v.requires_grad else v)
            for v in (engine.element_x, lut, bank, errors)
        )
        attenuation_data = export(attenuation.detach())
        chunk = frame.chunk if receive_paths is None else (1 << 30) // elements
        for rows, path_tile in source_path_chunks(len(q), chunk, shared_path_tiles):
            part = q[rows]
            if path_tile is not None:
                delay, chief, receive, _transmit, _incidence = path_tile
                ranges = delay
            elif receive_paths is None:
                delay, chief = operator._paths(part)
                receive, _transmit = (
                    frame._point_shadows(part)
                    if frame.point_cache is not None
                    else frame._compute_shadows(part)
                )
                ranges = delay
            else:
                delay, chief, receive = (field[rows] for field in receive_paths[:3])
                ranges = receive_paths[3][rows] if has_ranges else delay
                if has_ranges:
                    chief = transmit_time[rows]
            tensors = (
                part,
                amplitude[rows],
                mask[rows],
                normals[rows],
                weights[rows],
                lens[rows],
                path[rows],
                delay,
                chief,
                receive,
                ranges,
            )
            tensors = tuple(v.contiguous() for v in tensors)
            if capture_adjoint and (
                attenuation.requires_grad
                or engine.element_x.requires_grad
                or any(v.requires_grad for v in tensors)
            ):
                # Without cached ranges, the pointer is only a placeholder.
                # Do not allocate a second, always-zero delay cotangent for it.
                saved = tensors if has_ranges else (*tensors[:10], tensors[10].detach())
                adjoint_inputs.extend((*saved, engine.element_x, lut))
            arrays = tuple(export(v.detach()) for v in tensors)
            kernel(
                ((len(part) * elements + 255) // 256,),
                (256,),
                (*arrays, *common, np.int32(len(part)), *constants, attenuation_data),
            )
    out_of_record, nonfinite, echo_overflow, class_overflow = errors.tolist()
    flags = [out_of_record, nonfinite]
    if flags != [0, 0]:
        error = RuntimeError(f"PhysicalFMC bounds/nonfinite failures:{flags}; harmonic receiver")
        error.scanner_diagnostics = {
            "flags": flags,
            "out_of_record_arrivals": flags[0],
            "nonfinite_failures": flags[1],
            "kind": "harmonic pressure" if pressure else "harmonic scalar",
            "samples": engine.samples,
            "rate_hz": p.sampling_rate_hz,
        }
        raise error
    if class_overflow:
        del common, bank
        return form_harmonic_receiver(
            frame,
            q,
            amplitude,
            mask,
            coefficient,
            path,
            lens,
            receive_paths,
            None,
            shared_path_tiles=shared_path_tiles,
        )
    if adjoint_inputs:
        # All groups read the same bank cotangent. Give autograd a bounded
        # set of source gradients at a time while traversing the identity chain.
        group_size = _DEPOSIT_GROUP_CHUNKS * _CHUNK_INPUTS
        for start in range(0, len(adjoint_inputs), group_size):
            bank = _HarmonicDepositAdjoint.apply(
                bank, constants, attenuation, *adjoint_inputs[start : start + group_size]
            )
    # Since every nonzero impulse and its echoes fit the record, circular
    # convolution in the transform equals the finite causal echo train.
    finite_echoes = bool(echo_overflow)
    weighting = correction if finite_echoes else correction * response.to(correction.dtype)
    cp = cp[:stored_classes]
    echoes = (config, rate, harmonic) if finite_echoes else None
    trainable_echo = any(
        isinstance(value, torch.Tensor) and value.requires_grad
        for value in (config.strength, config.decay, config.harmonic_ratio)
    )
    if bank.requires_grad and not (finite_echoes and trainable_echo):
        return _HarmonicSpectrumAdjoint.apply(bank, cp, transfer, weighting, echoes)
    return _receiver_spectrum(bank, cp, transfer, weighting, echoes)
