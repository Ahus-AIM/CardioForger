"""Conditional PD/noise cache of the canonical continuous bSSFP history."""

import torch
from torch.nn import functional as F

from .cine_history_source import acquire_from_rasters
from .cine_source_schedule import _can_cache_differences
from .tensor_acquisition import fixed_noise, mix_receiver_noise, sample_slab


def _slow_values(materials, controls, pulmonary, connected):
    result = {"material_except_pd": materials[:, 1:]}
    for prefix, block in (
        ("acquisition", controls),
        ("pulmonary", pulmonary),
        ("connected", connected),
    ):
        result.update(
            {prefix + ":" + k: v for k, v in (block or {}).items() if k != "noise_relative"}
        )
    return result


class _PDReadout:
    """Fixed sparse ownership/mixing coefficients at the original source knots."""

    def __init__(self, source, materials, controls, pulmonary, connected):
        self.source = source
        active = set()
        for lookup in source.lookups:
            active.update(lookup._ids.unique().tolist())
        if source.protocol.pulmonary is not None:
            active.update(source.role_indices[name] for name in ("blood", "lung"))
            active.add(source.role_indices.get("vessel_wall", source.role_indices["soft_tissue"]))
        self.roles = tuple(sorted(active))
        self.role_count = len(self.roles)
        units = F.one_hot(
            torch.tensor(self.roles, device=source.device), source.role_count
        ).T.float()
        knots = []
        # Every material column uses the same affine mixture. Evaluate all
        # unit-PD directions together instead of repeating vascular preparation
        # in groups of five; no coefficient is a relaxation/material property.
        for index in range(len(source.rasters)):
            fields, _, _ = source.source_fields(
                index, units, pulmonary_controls=pulmonary, connected_vessel_controls=connected
            )
            coefficient = fields.reshape(-1, self.role_count)
            texture = source.texture[index]
            if texture is not None:
                rows, factors = texture
                factor = source.texture_factor(factors, controls)[:, :1].to(coefficient.dtype)
                coefficient = coefficient.index_copy(0, rows, coefficient[rows] * factor)
            knots.append(coefficient.T.reshape(self.role_count, *source.job.grid.shape))
        self.coefficients = torch.stack(knots)
        # Private fixed coefficients belong only to this preparation call.
        # Preserve the subtraction/multiply/add order of every unit-PD readout.
        self.coefficient_differences = (
            self.coefficients[1:] - self.coefficients[:-1]
            if _can_cache_differences((self.coefficients,))
            else None
        )

    def bind(self, schedule, coords, sensitivities):
        from .cine_fourier_row import FourierRowReadout

        self.schedule, self.coords, self.sensitivities = schedule, coords, sensitivities
        self.weights = FourierRowReadout(
            sensitivities.shape[-2:], device=coords.device, dtype=sensitivities.dtype
        ).weights

    def __call__(self, unit_signal, pulse, row):
        lo = self.schedule._host_indices[pulse][-1]
        weight = self.schedule.weights[self.coefficients.dtype][pulse, -1]
        difference = (
            self.coefficients[lo + 1] - self.coefficients[lo]
            if self.coefficient_differences is None
            else self.coefficient_differences[lo]
        )
        from .cine_pd_slab_cuda import sample

        image = sample(self.coefficients[lo], difference, weight, unit_signal, self.coords)
        if image is None:
            coef = self.coefficients[lo] + weight * difference
            image = sample_slab(coef * unit_signal[None], self.coords)
        # Receive weighting precedes the FFT for every role, coil and acquired
        # line. Multiplying a reconstructed magnitude by a mask is not equivalent.
        projection = (
            (image[:, None] * self.sensitivities[None]) * self.weights[row][None, None, :, None]
        ).sum(-2)
        return torch.fft.fft(projection, dim=-1, norm="ortho").reshape(-1, image.shape[-1])


class ConditionalPDCache:
    """Owned immutable acquisition basis; only PD/noise may change between calls."""

    def __init__(self, adapter, reference, basis, roles, materials, controls, pulmonary, connected):
        self.adapter, self.roles = adapter, roles
        self.reference = reference.kspace[0].detach()
        self.basis = basis.detach()
        self.reference_pd = materials[list(roles), 0].detach().clone()
        self.reference_noise = controls["noise_relative"].detach().clone()
        source = adapter.source
        self.slow = {
            k: v.detach().clone()
            for k, v in _slow_values(materials, controls, pulmonary, connected).items()
        }
        noise = fixed_noise(
            (1, *self.reference.shape), seed=source.job.renderer.seed, device=source.device
        )
        if "receiver_noise_factor" in controls:
            noise = mix_receiver_noise(noise, controls["receiver_noise_factor"])
        self.noise_unit = noise[0] * source.job.reference
        if source.protocol.coils is not None:
            ny = source.protocol.matrix[0]
            inverse = torch.as_tensor(
                (torch.arange(ny).cpu().numpy() + ny // 2) % ny, device=source.device
            )
            self.noise_unit = self.noise_unit * source._keep_lines()[inverse][None, None, :, None]
        self._buffers = (
            self.reference,
            self.basis,
            self.reference_pd,
            self.reference_noise,
            self.noise_unit,
            *self.slow.values(),
        )
        self._versions = tuple(v._version for v in self._buffers)
        self._buffer_ids = tuple(id(v) for v in self._buffers)
        self._ready = None
        if self.reference.is_cuda:
            self._ready = torch.cuda.Event()
            self._ready.record(torch.cuda.current_stream(self.reference.device))

    def __call__(
        self, materials, *, controls, pulmonary_controls=None, connected_vessel_controls=None
    ):
        self.adapter.source._validate()
        current = (
            self.reference,
            self.basis,
            self.reference_pd,
            self.reference_noise,
            self.noise_unit,
            *self.slow.values(),
        )
        if self._buffer_ids != tuple(id(v) for v in current) or self._versions != tuple(
            v._version for v in current
        ):
            raise RuntimeError("PD cache buffers were mutated")
        values = _slow_values(materials, controls, pulmonary_controls, connected_vessel_controls)
        if values.keys() != self.slow.keys() or any(
            not torch.equal(v, self.slow[k]) for k, v in values.items()
        ):
            raise ValueError("Slow physical controls changed: regenerate the full PD history cache")
        if not bool(torch.isfinite(materials).all()) or bool((materials[:, 0] < 0).any()):
            raise ValueError("PD must be finite and nonnegative")
        noise = controls["noise_relative"]
        if not bool(torch.isfinite(noise)) or bool(noise < 0):
            raise ValueError("Noise must be finite and nonnegative")
        if self._ready is not None:
            stream = torch.cuda.current_stream(self.reference.device)
            stream.wait_event(self._ready)
            for value in self._buffers:
                value.record_stream(stream)
        delta = materials[list(self.roles), 0] - self.reference_pd
        change = torch.einsum("r,rcphw->cphw", delta.to(self.basis.dtype), self.basis)
        kspace = self.reference + change + (noise - self.reference_noise) * self.noise_unit
        images = torch.fft.ifft2(kspace, norm="ortho")
        cine = images.abs().square().sum(0).sqrt() if len(images) > 1 else images[0].abs()
        from .tensor_pd_basis import ProtonDensityResult

        return ProtonDensityResult(kspace, cine)


@torch.no_grad()
def prepare_pd_cache(
    adapter, materials, *, controls, pulmonary_controls=None, connected_vessel_controls=None
):
    """One canonical history with independent normal and unit-PD readout channels.

    All slow values are explicit snapshots. The subsequent expensive gradient
    step calls the ordinary adapter on the CURRENT physical/CNN parameters.
    """
    if not hasattr(adapter, "FIXED_TIMING"):
        raise TypeError("PD cache requires a continuous-history adapter")
    if adapter.FIXED_TIMING.intersection(controls):
        raise ValueError("History timing is fixed")
    source = adapter.source
    materials = materials.detach()
    controls = {k: v.detach() for k, v in controls.items()}
    pulmonary_controls = (
        None
        if pulmonary_controls is None
        else {k: v.detach() for k, v in pulmonary_controls.items()}
    )
    connected_vessel_controls = (
        None
        if connected_vessel_controls is None
        else {k: v.detach() for k, v in connected_vessel_controls.items()}
    )
    source._validate()
    if source.protocol.pulse_sequence is not None:
        raise NotImplementedError("Conditional PD cache requires continuous bSSFP cine")
    controls = source._controls(controls)
    controls = {k: v for k, v in controls.items() if k not in adapter.FIXED_TIMING}
    if pulmonary_controls is not None:
        source.prepare_pulmonary().validate_controls(pulmonary_controls)
    if connected_vessel_controls is not None:
        source.prepare_connected_vessels().validate_controls(connected_vessel_controls)
    readout = _PDReadout(source, materials, controls, pulmonary_controls, connected_vessel_controls)
    history = acquire_from_rasters(
        source,
        materials=materials,
        controls=controls,
        pulmonary_controls=pulmonary_controls,
        connected_vessel_controls=connected_vessel_controls,
        pd_readout=readout,
    )
    cache = ConditionalPDCache(
        adapter,
        history.acquisition,
        history.arrays["unit_pd_kspace"],
        readout.roles,
        materials,
        controls,
        pulmonary_controls,
        connected_vessel_controls,
    )
    return cache, history.acquisition
