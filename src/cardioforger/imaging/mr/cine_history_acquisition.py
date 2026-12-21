"""Differentiable segmented Cartesian cine with continuous moving-spin history.

Source interpolation explicitly repeats one supplied beat. This is an acquisition
model with ideal rectangular gradients and echo-center spatial readout; it does
not introduce beat variability or resolve motion during ADC sample collection.
"""

from dataclasses import dataclass
from dataclasses import field as dataclass_field
from itertools import pairwise

import numpy as np
import torch

from .cine_fourier_row import FourierRowReadout
from .cine_schedule import SegmentedCineSchedule, build_segmented_cine_schedule
from .cine_spin_history import SpinSource, equilibrium, run_history
from .gradient_phase import balanced_cartesian_gradient_events
from .kspace import reconstruct_zero_filled
from .tensor_acquisition import (
    AcquisitionResult,
    combine_rss,
    mix_receiver_noise,
    sample_slab,
)


@dataclass(frozen=True)
class PreparedSpinBank:
    """Time-major dense differentiable fields, with an explicit periodic seam.

    All scalar fields are (T,X,Y,Z), velocity (T,3,X,Y,Z). ``times_s`` includes
    both beat endpoints. Endpoints may differ: interpolation never silently
    averages that seam. Supplied provenance must describe this approximation.
    """

    times_s: torch.Tensor
    sources: SpinSource
    period_s: float
    source_start_s: float
    velocity_gradient_support: torch.Tensor | None = None

    def prepare(self, rf_times_s, event_edges_s, te_s, time_map=None):
        """Prepare one call's brackets and bounded inference interpolation scratch.

        ``time_map`` (scanner time -> source time, numpy) replaces the periodic replay.
        """
        from .cine_source_schedule import PreparedSourceSchedule

        return PreparedSourceSchedule.from_bank(
            self, rf_times_s, event_edges_s, te_s, time_map=time_map
        )

    def validate(self):
        times = self.times_s
        if times.ndim != 1 or len(times) < 2 or not bool((times[1:] > times[:-1]).all()):
            raise ValueError("source bank needs at least two increasing saved times")
        if self.period_s <= 0:
            raise ValueError("explicit positive periodic beat duration required")
        endpoints = times.new_tensor([self.source_start_s, self.source_start_s + self.period_s])
        if not bool(torch.isclose(times[[0, -1]], endpoints, atol=1e-7, rtol=1e-6).all()):
            raise ValueError("source bank must include both declared periodic endpoints")
        shape = self.sources.pd.shape
        if len(shape) != 4 or shape[0] != len(times):
            raise ValueError("source scalar fields must be (T,X,Y,Z)")
        for field in (
            self.sources.t1_ms,
            self.sources.t2_ms,
            self.sources.frequency_hz,
            self.sources.excitation_scale,
        ):
            if field.shape != shape or field.device != times.device:
                raise ValueError("source scalar fields must share shape and device")
        if self.sources.velocity_m_s.shape != (shape[0], 3, *shape[1:]):
            raise ValueError("source velocity must be (T,3,X,Y,Z)")

    def at(self, scanner_time_s):
        """Periodic linear interpolation; interval identities are piecewise fixed."""
        query = torch.remainder(scanner_time_s, self.period_s) + self.source_start_s
        index = (torch.searchsorted(self.times_s, query, right=True) - 1).clamp(
            0, len(self.times_s) - 2
        )
        # A zero-dimensional CUDA index passed to Python tensor indexing can
        # extract a host scalar. Gather explicitly so every event stays on device.
        lower_index, upper_index = index.reshape(1), (index + 1).reshape(1)
        lower_time = self.times_s.index_select(0, lower_index)[0]
        upper_time = self.times_s.index_select(0, upper_index)[0]
        weight = (query - lower_time) / (upper_time - lower_time)

        def interpolate(field):
            w = weight.to(field.dtype)
            lower = field.index_select(0, lower_index)[0]
            upper = field.index_select(0, upper_index)[0]
            return lower + w * (upper - lower)

        s = self.sources
        return SpinSource(
            *(
                interpolate(field)
                for field in (
                    s.pd,
                    s.t1_ms,
                    s.t2_ms,
                    s.frequency_hz,
                    s.velocity_m_s,
                    s.excitation_scale,
                )
            )
        )


@dataclass(frozen=True)
class CineHistoryAcquisition:
    acquisition: AcquisitionResult
    schedule: SegmentedCineSchedule
    final_state: torch.Tensor
    metadata: dict
    arrays: dict = dataclass_field(default_factory=dict)


def acquire_cine_history(
    bank,
    protocol,
    *,
    geometry,
    slab_coordinates,
    axes_world,
    encoding_fov_m=None,
    sensitivities=None,
    schedule=None,
    noise=None,
    sigma=0.0,
    keep_lines=None,
    noise_factor=None,
    flip_deg=None,
    block_pulses=16,
    checkpoint_history=True,
    lines_per_segment=10,
    startup_cycles=2,
    readout_duration_s=0.001,
    gradient_transport="envelope",
    pulse_controls=None,
    global_excitation=None,
    pd_readout=None,
    static_kspace=None,
):
    """Acquire full-source cine; numerical work stays on the source tensor device.

    ``slab_coordinates`` uses existing ``grid_coordinates``/``sample_slab``
    conventions (S,ny,nx,3). Receive sensitivities are (C,ny,nx). A fixed noise
    draw, if requested, has shape (1,C,phases,ny,nx), as in AcquisitionPlan.
    ``keep_lines`` is the existing acquisition-order boolean mask. No static
    signal, inflow enhancement or velocity-dephasing shortcut is added.

    ``static_kspace`` (C,ny,nx), optional, is the time-independent k-space of static tissue
    outside the field of view that folds in (``phase_fold``); it is added to each acquired row.

    ``encoding_fov_m`` optionally supplies the live (phase, readout) field of
    view used to construct the sampling coordinates. Tensor values retain their
    derivatives through the physical gradient waveform. The default is the
    protocol field of view.
    """
    bank.validate()
    if pd_readout is not None and getattr(protocol, "pulse_sequence", None) is not None:
        raise NotImplementedError("PD cache currently requires continuous bSSFP cine")
    if getattr(protocol, "pulse_sequence", None) is not None:
        from .pulse_acquisition import acquire_pulse_sequence

        return acquire_pulse_sequence(
            bank,
            protocol,
            geometry=geometry,
            slab_coordinates=slab_coordinates,
            axes_world=axes_world,
            sensitivities=sensitivities,
            noise=noise,
            sigma=sigma,
            noise_factor=noise_factor,
            keep_lines=keep_lines,
            pulse_controls=pulse_controls,
            global_excitation=global_excitation,
            checkpoint_history=checkpoint_history,
        )
    if pulse_controls is not None:
        raise ValueError("pulse controls require an explicit pulse program")
    if protocol.sequence == "pc":
        raise ValueError("history cine currently supports bSSFP, not paired PC encoding")
    device, dtype = bank.sources.pd.device, bank.sources.pd.dtype
    ny, nx = protocol.matrix
    encoding_fov = torch.as_tensor(
        protocol.fov_m if encoding_fov_m is None else encoding_fov_m,
        device=device,
        dtype=dtype,
    )
    if (
        encoding_fov.shape != (2,)
        or not bool(torch.isfinite(encoding_fov).all())
        or not bool((encoding_fov > 0).all())
    ):
        raise ValueError("encoding_fov_m must be finite positive (phase, readout)")
    schedule_options = dict(
        matrix_phase=ny,
        phases=protocol.phases,
        lines_per_segment=lines_per_segment,
        tr_s=protocol.tr_ms * 1e-3,
        te_s=protocol.te_ms * 1e-3,
        cycle_duration_s=bank.period_s,
        startup_cycles=startup_cycles,
        source_start_s=bank.source_start_s,
    )
    rhythm = getattr(protocol, "rhythm", None)
    if schedule is None and rhythm is not None:
        from .cine_schedule import build_rhythm_schedule

        schedule = build_rhythm_schedule(rhythm, **schedule_options)
    schedule = schedule or build_segmented_cine_schedule(**schedule_options)
    if schedule.matrix_phase != ny or schedule.phases != protocol.phases:
        raise ValueError("schedule dimensions differ from protocol")
    if abs(schedule.cycle_duration_s - bank.period_s) > 1e-9:
        raise ValueError("schedule and source bank period differ")
    axes = torch.as_tensor(axes_world, device=device, dtype=dtype)
    tr, te = protocol.tr_ms * 1e-3, protocol.te_ms * 1e-3
    # Two basis waveforms avoid per-pulse Python construction/device validation.
    base, starts, ends = balanced_cartesian_gradient_events(
        torch.zeros((), device=device, dtype=dtype),
        nx / encoding_fov[1],
        tr_s=tr,
        te_s=te,
        readout_duration_s=readout_duration_s,
        axes_world=axes,
    )
    unit, _, _ = balanced_cartesian_gradient_events(
        torch.ones((), device=device, dtype=dtype),
        nx / encoding_fov[1],
        tr_s=tr,
        te_s=te,
        readout_duration_s=readout_duration_s,
        axes_world=axes,
    )
    # Construct exact host timing identities, avoiding duplicate FP32 edges.
    before = te - readout_duration_s / 2
    after = tr - te - readout_duration_s / 2
    edges = tuple(
        sorted({0.0, before / 2, before, te, before + readout_duration_s, tr - after / 2, tr})
    )
    mids = starts.new_tensor([(a + b) / 2 for a, b in pairwise(edges)])
    event_index = torch.searchsorted(ends.contiguous(), mids, right=False).clamp_max(len(ends) - 1)
    ky = torch.as_tensor(np.maximum(schedule.ky_index, 0) - ny // 2, device=device, dtype=dtype)
    ky = torch.where(torch.as_tensor(schedule.acquired, device=device), ky / encoding_fov[0], 0.0)
    gradients = base[event_index][None] + ky[:, None, None] * (unit - base)[event_index][None]
    # Bloch precession uses exp(+i gamma integral G.x dt), whereas the
    # scanner FFT uses exp(-i 2pi k.x). Physical gradients therefore have
    # the opposite sign to the nominal FFT k-space coordinates.
    gradients = -gradients
    rf_times = torch.as_tensor(schedule.rf_time_s, device=device, dtype=torch.float64)
    if sensitivities is None:
        sensitivities = torch.ones((1, ny, nx), device=device, dtype=torch.complex64)
    if sensitivities.shape[-2:] != (ny, nx):
        raise ValueError("receive sensitivities must be (C,ny,nx)")
    rows = (np.arange(ny) - ny // 2) % ny

    readout_dtype = torch.promote_types(
        sensitivities.dtype,
        torch.complex128 if dtype == torch.float64 else torch.complex64,
    )
    row_transform = FourierRowReadout((ny, nx), device=device, dtype=readout_dtype)
    readout_sensitivities = sensitivities.to(readout_dtype)

    def graph_readout(signal, row):
        image = sample_slab(signal, slab_coordinates).to(readout_dtype)
        return row_transform(image, readout_sensitivities, row)

    source_schedule = bank.prepare(
        rf_times, edges, te, time_map=getattr(schedule, "source_time_map", None)
    )
    if pd_readout is not None:
        pd_readout.bind(source_schedule, slab_coordinates, sensitivities)

    def bind_readout(slab_coordinates, sensitivities):
        def readout(signal, source, pulse, time, *, unit_signal=None):
            # The library FFT is faster than dispatching the fused row kernel from
            # eager Python. Graph replay uses graph_readout without that overhead.
            image = sample_slab(signal, slab_coordinates)
            spectra = torch.fft.fft2(image[None] * sensitivities, norm="ortho")
            row = rows[schedule.ky_index[pulse]]
            normal = spectra[:, row, :].clone()
            if pd_readout is None:
                return normal
            extra = pd_readout(unit_signal, pulse, row)
            return torch.cat((normal, extra), dim=0)

        return readout

    def row_readout(signal, coordinates, receive, row):
        image = sample_slab(signal, coordinates)
        spectra = torch.fft.fft2(image[None] * receive, norm="ortho")
        return spectra.index_select(1, row).squeeze(1)

    readout = bind_readout(slab_coordinates, sensitivities)
    readout.row_readout = row_readout
    if pd_readout is None:
        readout.bind_inputs = bind_readout

    # Fixed schedule metadata is prepared once. Graph replay can supply the
    # selected row as a live device scalar without a host synchronization.
    if pd_readout is not None:
        readout.requires_unit_pd = True
    else:
        readout.graph_readout = graph_readout
    readout.graph_inputs = (slab_coordinates, readout_sensitivities, row_transform.weights)
    readout.graph_rows = torch.as_tensor(
        rows[np.maximum(schedule.ky_index, 0)], device=device, dtype=torch.int64
    )

    history = run_history(
        equilibrium(bank.sources.pd.shape[1:], device=device, dtype=dtype),
        rf_times_s=rf_times,
        event_edges_s=edges,
        gradient_t_m=gradients,
        te_s=te,
        source_at=bank.at,
        geometry=geometry,
        flip_deg=protocol.flip_deg if flip_deg is None else flip_deg,
        acquired_pulses=np.flatnonzero(schedule.acquired),
        readout=readout,
        block_pulses=block_pulses,
        checkpoint_history=checkpoint_history,
        gradient_transport=gradient_transport,
        source_schedule=source_schedule,
    )
    data = torch.stack(history.readouts, 1)  # C (+ optional PD channels),acquired,nx
    if static_kspace is not None:
        # Static aliased tissue (phase_fold): its transform is the same for every readout of a
        # given phase-encode row, so it is added to the acquired rows once, before noise.
        channels = static_kspace.shape[0]
        row_index = torch.as_tensor(
            rows[schedule.ky_index[np.asarray(history.pulse_indices)]], device=device
        )
        data = torch.cat(
            (data[:channels] + static_kspace[:, row_index, :].to(data.dtype), data[channels:]), 0
        )
    pd_rows = None
    if pd_readout is not None:
        channels = len(sensitivities)
        pd_rows, data = data[channels:], data[:channels]
    acquired = np.asarray(history.pulse_indices)
    interference = getattr(protocol, "rf_interference", None)
    if interference is not None:
        from .rf_interference import interference_rows

        channels = len(sensitivities)
        added = interference_rows(
            interference,
            schedule.echo_time_s[acquired],
            nx=nx,
            readout_duration_s=readout_duration_s,
            channels=channels,
            sigma=float(sigma),
            device=device,
            dtype=data.dtype,
        )
        data = torch.cat((data[:channels] + added, data[channels:]), 0)
    destination = schedule.cine_phase_index[acquired] * ny + rows[schedule.ky_index[acquired]]
    flat = data.new_zeros((data.shape[0], protocol.phases * ny, nx))
    flat = flat.index_copy(1, torch.as_tensor(destination, device=device), data)
    spectra = flat.reshape(1, data.shape[0], protocol.phases, ny, nx)
    arrays = {}
    if pd_rows is not None:
        pd_flat = pd_rows.new_zeros((len(pd_rows), protocol.phases * ny, nx))
        pd_flat = pd_flat.index_copy(1, torch.as_tensor(destination, device=device), pd_rows)
        basis = pd_flat.reshape(pd_readout.role_count, len(sensitivities), protocol.phases, ny, nx)
        if keep_lines is not None:
            inverse = torch.as_tensor(np.argsort(rows), device=device)
            basis = basis * keep_lines[inverse][None, None, None, :, None]
        arrays["unit_pd_kspace"] = basis
    if noise is not None:
        if noise.shape != spectra.shape or noise.requires_grad:
            raise ValueError("fixed noise must match (1,C,phases,ny,nx)")
        spectra = spectra + sigma * (
            noise if noise_factor is None else mix_receiver_noise(noise, noise_factor)
        )
    elif noise_factor is not None:
        raise ValueError("noise factor requires fixed noise draw")
    if keep_lines is not None:
        if keep_lines.dtype != torch.bool or keep_lines.shape != (ny,):
            raise ValueError("keep_lines must be acquisition-order boolean (ny,)")
        inverse = torch.as_tensor(np.argsort(rows), device=device)
        spectra = spectra * keep_lines[inverse][:, None]
    zero_fill = getattr(getattr(protocol, "cine_history", None), "zero_fill_factor", 1)
    images = reconstruct_zero_filled(spectra, zero_fill)
    combined = images[:, 0] if data.shape[0] == 1 else combine_rss(images)
    acquisition = AcquisitionResult(spectra, combined, combined[0].abs(), None, None)
    from .cine_transport_cuda import math_policy

    metadata = schedule.metadata()
    if interference is not None:
        metadata["rf_interference"] = {
            **interference.to_dict(),
            "readout_duration_s": readout_duration_s,
            "pixel": (nx - 1) / 2 + interference.frequency_hz * readout_duration_s,
            "level": "added to every acquired readout row before noise and reconstruction",
        }
    if zero_fill != 1:
        metadata["reconstruction"] = {
            "zero_fill_factor": zero_fill,
            "acquired_matrix": [ny, nx],
            "image_matrix": [ny * zero_fill, nx * zero_fill],
            "method": "acquired k-space zero-padded symmetrically about its centre before the "
            "inverse FFT (sinc interpolation, intensity-preserving); same readout, noise and "
            "k-space; no new information",
        }
    metadata.update(
        eligible_cuda_math_policy=math_policy(),
        spin_history="continuous_RF_RK2_semi_Lagrangian_Bloch",
        gradient_transport=gradient_transport,
        gradient_sign_convention="exp(+i gamma integral G.x dt); G=-nominal FFT k/gamma",
        source_interpolation="linear fields with explicit identical periodic beat replay",
        source_boundary="fresh equilibrium; velocity/material clamped to boundary cells",
        gradient_waveform=(
            "ideal rectangular balanced Cartesian; no slew ramps or slice-selection gradient"
        ),
        readout_evaluation="echo-centre source and spatial FFT; finite ADC motion unresolved",
        checkpoint_block_pulses=block_pulses,
    )
    return CineHistoryAcquisition(acquisition, schedule, history.final_state, metadata, arrays)
