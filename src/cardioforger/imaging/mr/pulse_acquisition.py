"""Gated Cartesian pulse-program acquisition through the existing MR result contract."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from .cine_history_acquisition import CineHistoryAcquisition
from .cine_spin_history import equilibrium
from .pulse_execution import evolve, execute_shot
from .pulse_sequence import scalar
from .tensor_acquisition import AcquisitionResult, combine_roemer, mix_receiver_noise, sample_slab


def source_line_times(protocol):
    """One source phase per image; rows share its phase center across gated shots."""
    phases = (np.arange(protocol.phases) + 0.5) * protocol.phase_duration_s
    return np.broadcast_to(
        protocol.start_time_s + phases[:, None], (protocol.phases, protocol.matrix[0])
    ).copy()


@dataclass(frozen=True)
class PulseSchedule:
    scanner_times_s: np.ndarray
    source_times_s: np.ndarray
    shot_starts_s: np.ndarray
    variant_names: tuple
    period_s: float

    def line_table(self):
        return self.scanner_times_s[0], self.source_times_s[0]

    def metadata(self):
        return {
            "mode": "gated_pulse_program_periodic_single_beat",
            "variant_names": list(self.variant_names),
            "cycle_duration_s": self.period_s,
            "source_repetition_assumption": "identical supplied geometry/flow window repeated",
            "rf_clock": "explicit RF/preparation events; minimum TR plus cardiac gating waits",
            "actual_shot_start_times_s": self.shot_starts_s.tolist(),
            "scanner_duration_s": float(self.scanner_times_s.max()),
            "source_interpolation": "linear saved fields with declared periodic source replay",
        }


def build_schedule(protocol):
    program = protocol.pulse_sequence
    period = protocol.phases * protocol.phase_duration_s
    shape = (len(program.variants), protocol.phases, protocol.matrix[0])
    echoes, starts = np.zeros(shape), np.zeros(shape)
    source = np.broadcast_to(source_line_times(protocol), shape).copy()
    previous_start, previous_end = -protocol.tr_ms * 0.001, 0.0
    for variant_index, variant in enumerate(program.variants):
        duration, adc = program.timing(variant)
        if duration > protocol.tr_ms * 0.001 + 1e-9:
            raise ValueError("Pulse shot duration exceeds the minimum protocol TR")
        for phase in range(protocol.phases):
            for row in range(protocol.matrix[0]):
                target = source[variant_index, phase, row] - protocol.start_time_s
                earliest = max(previous_end, previous_start + protocol.tr_ms * 0.001)
                cycles = max(0, math.ceil((earliest + adc - target - 1e-12) / period))
                echo = target + cycles * period
                start = echo - adc
                starts[variant_index, phase, row] = start
                echoes[variant_index, phase, row] = echo
                previous_start, previous_end = start, start + duration
    return PulseSchedule(echoes, source, starts, tuple(v.name for v in program.variants), period)


def acquire_pulse_sequence(
    bank,
    protocol,
    *,
    geometry,
    slab_coordinates,
    axes_world,
    sensitivities=None,
    noise=None,
    sigma=0.0,
    noise_factor=None,
    keep_lines=None,
    global_excitation=None,
    pulse_controls=None,
    checkpoint_history=True,
):
    bank.validate()
    program = protocol.pulse_sequence
    schedule = build_schedule(protocol)
    device, dtype = bank.sources.pd.device, bank.sources.pd.dtype
    ny, nx = protocol.matrix
    axes = torch.as_tensor(axes_world, device=device, dtype=dtype)
    outside = equilibrium(bank.sources.pd.shape[1:], device=device, dtype=dtype)
    state = outside.clone()
    if global_excitation is None:
        global_excitation = torch.ones_like(bank.sources.pd[0])
    if sensitivities is None:
        sensitivities = torch.ones((1, ny, nx), device=device, dtype=torch.complex64)
    if sensitivities.ndim != 3 or sensitivities.shape[-2:] != (ny, nx):
        raise ValueError("Pulse sensitivities must be (C,ny,nx)")
    if keep_lines is not None and (keep_lines.dtype != torch.bool or keep_lines.shape != (ny,)):
        raise ValueError("Pulse keep_lines must be an acquisition-order boolean ny vector")
    clock = torch.zeros((), device=device, dtype=torch.float64)
    nominal_clock, shot_index = 0.0, 0
    rows = (np.arange(ny) - ny // 2) % ny
    variant_data = []
    live = {} if pulse_controls is None else pulse_controls
    for variant_index, variant in enumerate(program.variants):
        base = {**dict(program.parameters), **dict(variant.parameters)}
        effective = {**base, **live}
        # Keep ADC at the prescribed cardiac phase when fitting preparation delays.
        adc_offset = clock * 0
        total = clock * 0
        for event in program.events:
            values = dict(event.values)
            if event.kind == "evolve":
                total = total + scalar(values["duration_s"], effective, "duration_s")
            elif event.kind == "adc":
                adc_offset = total
        duration, _adc = program.timing(variant)
        data = []
        for phase in range(protocol.phases):
            lines = []
            for row in range(ny):
                echo = schedule.scanner_times_s[variant_index, phase, row]
                start = echo - adc_offset
                nominal_start = schedule.shot_starts_s[variant_index, phase, row]
                gap = start - clock
                nominal_gap = max(0.0, nominal_start - nominal_clock)

                def recover(m, reservoir, begin, length, prepared_gap=nominal_gap):
                    value, boundary, _ = evolve(
                        m,
                        reservoir,
                        bank=bank,
                        start_s=begin,
                        duration_s=length,
                        nominal_duration_s=prepared_gap,
                        gradient=m.new_zeros(3),
                        moment=m.new_zeros(3),
                        geometry=geometry,
                        max_step_s=program.max_step_s,
                    )
                    return value, boundary

                if checkpoint_history and torch.is_grad_enabled():
                    state, outside = checkpoint(
                        recover, state, outside, clock, gap, use_reentrant=False
                    )
                else:
                    state, outside = recover(state, outside, clock, gap)
                state, outside, signal = execute_shot(
                    state,
                    outside,
                    bank=bank,
                    program=program,
                    variant=variant,
                    start_s=start,
                    geometry=geometry,
                    axes_world=axes,
                    global_excitation=global_excitation,
                    controls=live,
                    shot_index=shot_index,
                    checkpoint_history=checkpoint_history,
                )
                image = sample_slab(signal, slab_coordinates)
                spectra = torch.fft.fft2(image[None] * sensitivities, norm="ortho")
                lines.append(spectra[:, rows[row], :])
                clock, nominal_clock = start + total, nominal_start + duration
                shot_index += 1
            # Convert linear centered acquisition order to unshifted FFT rows.
            data.append(torch.stack(lines, 1)[:, np.argsort(rows)])
        variant_data.append(torch.stack(data, 1))
    spectra = torch.stack(variant_data)
    if noise is not None:
        if noise.shape != spectra.shape or noise.requires_grad:
            raise ValueError("Pulse noise must have fixed variant/channel/phase/row/column shape")
        spectra = spectra + sigma * (
            noise if noise_factor is None else mix_receiver_noise(noise, noise_factor)
        )
    elif noise_factor is not None:
        raise ValueError("Receiver mixing requires fixed noise")
    if keep_lines is not None:
        spectra = spectra * keep_lines[torch.as_tensor(np.argsort(rows), device=device)][:, None]
    images = torch.fft.ifft2(spectra, norm="ortho")
    combined = combine_roemer(images, sensitivities)
    magnitude = combined.abs()
    phase_difference, velocity = None, None
    if program.velocity_encoding is not None:
        encoding = dict(program.velocity_encoding)
        names = schedule.variant_names
        ref = names.index(encoding["reference"])
        listed = isinstance(encoding["encoded"], tuple)  # several axes: leading encoding axis
        enc = [names.index(n) for n in (encoding["encoded"] if listed else (encoding["encoded"],))]
        phase_difference = torch.angle(combined[enc] * combined[ref].conj())
        if not listed:
            phase_difference = phase_difference[0]
        velocity = phase_difference * (encoding["venc_m_s"] / torch.pi)
    acquisition = AcquisitionResult(spectra, combined, magnitude[0], phase_difference, velocity)
    arrays = {
        "variant_magnitude": magnitude,
        "variant_complex": combined,
        "variant_scanner_line_times_s": torch.as_tensor(schedule.scanner_times_s, device=device),
        "variant_source_line_times_s": torch.as_tensor(schedule.source_times_s, device=device),
    }
    if velocity is not None:
        arrays.update(velocity_m_s=velocity, phase_difference_rad=phase_difference)
    metadata = {
        **schedule.metadata(),
        "pulse_sequence": program.to_dict(),
        "spin_history": "explicit_RF_preparation_RK2_Bloch_transport",
        "source_boundary": "clamped-material reservoir with nonselective RF/relaxation history",
        "gradient_waveform": (
            "additional rectangular gradients; Cartesian encoding uses echo-centre FFT"
        ),
        "readout_evaluation": "echo-centre spatial FFT; finite ADC motion unresolved",
        "spoiling": "explicit ideal complete transverse spoiling; longitudinal state never reset",
        "boundary_limit": "no unobserved anatomy or whole-body recirculation is inferred",
        "variant_axis": "explicit preparation/encoding axis, separate from cardiac phases",
    }
    return CineHistoryAcquisition(acquisition, schedule, state, metadata, arrays)
