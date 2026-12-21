"""Differentiable Cartesian acquisition with explicit, immutable discrete identities.

Coordinates, fields, coil profiles and images are fresh tensor inputs to every call.
Only line-to-frame topology and standard-normal noise may be prepared. A changed
nearest-frame assignment, coil count or acquired-line mask requires a new plan;
there is no gradient through those discrete choices. No autograd graph is cached.
The file-based MR renderer and its original execution remain available unchanged.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from cardioforger.imaging.mr import kspace as reference_kspace


def _like(value, reference):
    return torch.as_tensor(value, dtype=reference.dtype, device=reference.device)


def grid_coordinates(points_m, origin_m, spacing_m, shape, rotation=None):
    """World metres -> reversed normalized coordinates for a cell-centered xyz grid.

    ``origin_m`` is the grid's lower corner; columns of ``rotation`` are world
    grid axes. All continuous arguments may be tensors with gradients. Coordinate
    precision is preserved here; ``sample_slab`` converts to the volume precision.
    """
    relative = points_m - _like(origin_m, points_m)
    if rotation is not None:
        relative = relative @ _like(rotation, points_m)
    size = _like(shape, points_m) * _like(spacing_m, points_m)
    return (relative * (2 / size) - 1).flip(-1)


def sample_slab(volume, coordinates):
    """Mean of trilinearly sampled subplanes, with zeros outside the grid.

    ``volume`` is real or complex ``(..., X,Y,Z)`` and coordinates are normalized
    reversed grid coordinates ``(S,H,W,3)``. The result is ``(...,H,W)``. The slab
    box-profile normalization and align_corners=False match ``mr.slice``. Trainable
    coordinates must be recomputed for each optimizer iteration.
    """
    if volume.ndim < 3 or coordinates.ndim != 4 or coordinates.shape[-1] != 3:
        raise ValueError("volume (...,X,Y,Z) and coordinates (S,H,W,3) required")
    shape = volume.shape[:-3]
    flat = volume.reshape(-1, *volume.shape[-3:])
    values = torch.cat((flat.real, flat.imag), 0) if flat.is_complex() else flat
    sampled = F.grid_sample(
        values[None],
        coordinates.to(dtype=values.dtype, device=values.device)[None],
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[0].mean(1)
    if volume.is_complex():
        real, imag = sampled.chunk(2, 0)
        sampled = torch.complex(real, imag)
    return sampled.reshape(*shape, *coordinates.shape[1:3])


def sample_points(volume, coordinates):
    """Trilinear sample at arbitrary normalized ``(...,3)`` points; no slab mean."""
    shape = coordinates.shape[:-1]
    sampled = sample_slab(volume, coordinates.reshape(1, 1, -1, 3))
    return sampled.reshape(*volume.shape[:-3], *shape)


def assemble(frame_images, frame_index, rows=None):
    """Assemble ``(...,P,H,W)`` k-space from ``(...,F,H,W)`` images.

    ``frame_index[P,H]`` is in acquisition order; ``rows[H]`` specifies unshifted FFT rows acquired
    in that order. Both identities are fixed integer tensors. Complex64 promotion matches the
    original renderer; complex128 is retained for double precision derivative checks.
    """
    if frame_images.ndim < 3 or frame_index.ndim != 2:
        raise ValueError("images (...,F,H,W) and frame_index (P,H) required")
    ny = frame_images.shape[-2]
    if frame_index.shape[1] != ny:
        raise ValueError("frame mapping must contain every phase-encode line")
    if frame_index.dtype != torch.long or frame_index.device != frame_images.device:
        raise ValueError("frame_index must be int64 on the image device")
    if rows is None:
        rows = (torch.arange(ny, device=frame_images.device) - ny // 2) % ny
    inverse = torch.argsort(rows)
    by_row = frame_index[:, inverse]
    dtype = (
        torch.complex128
        if frame_images.dtype in (torch.float64, torch.complex128)
        else torch.complex64
    )
    spectra = torch.fft.fft2(frame_images.to(dtype), norm="ortho")
    return spectra[..., by_row, torch.arange(ny, device=spectra.device)[None], :]


def fixed_noise(shape, *, seed, device="cpu", dtype=torch.float32):
    """One immutable standard-normal complex draw; sigma remains a tensor input.

    FP32 draws with the same shape/device/seed exactly match ``kspace.add_noise``.
    Preparation is separate from the forward graph and never reseeds global RNG.
    """
    generator = torch.Generator(device=device).manual_seed(int(seed))
    real = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    imag = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    return torch.complex(real, imag)


def combine_rss(images):
    """Channel-axis (-4) root-sum-of-squares with a zero subgradient at zero power."""
    power = images.abs().square().sum(-4)
    if not power.requires_grad:
        return power.sqrt()
    zero = power == 0
    # Evaluating sqrt at zero gives an infinite derivative even when masked
    # downstream. Use a finite input there before restoring the exact zero.
    return power.masked_fill(zero, 1).sqrt().masked_fill(zero, 0)


def combine_roemer(images, sensitivities):
    """Phase-preserving channel combination for images (E,C,P,H,W)."""
    sens = sensitivities[None, :, None]
    denominator = sens.abs().square().sum(1).sqrt().clamp_min(torch.finfo(torch.float32).tiny)
    return (sens.conj() * images).sum(1) / denominator


@dataclass(frozen=True)
class AcquisitionResult:
    """Always-explicit encoding/channel dimensions, plus reconstructed quantities."""

    kspace: torch.Tensor  # E,C,P,H,W
    combined: torch.Tensor  # E,P,H,W; complex for PC, magnitude for multicoil cine
    cine: torch.Tensor  # P,H,W
    phase_difference_rad: torch.Tensor | None
    velocity_m_s: torch.Tensor | None


def mix_receiver_noise(noise, factor):
    """Mix fixed independent channel draws with a fresh dimensionless factor.

    For per-component standard-normal complex draws, ``sigma * L @ noise``
    has covariance ``2 * sigma**2 * L @ L.H``. A general factor is valid;
    calibration adapters may select Cholesky factors to remove unitary ambiguity.
    The noise precision is retained, with a differentiable cast of the factor.
    """
    from cardioforger.imaging.mr.tensor_geometry import _GeometryInputGuard

    if noise.ndim != 5 or not noise.is_complex() or noise.requires_grad:
        raise ValueError("fixed complex noise must have encoding/channel/phase/row/column axes")
    channels = noise.shape[1]
    if (
        not isinstance(factor, torch.Tensor)
        or factor.shape != (channels, channels)
        or factor.device != noise.device
        or not (factor.is_floating_point() or factor.is_complex())
        or not bool(torch.isfinite(factor).all())
    ):
        raise ValueError(
            "receiver noise_factor must be a finite floating C x C tensor on the noise device"
        )
    live = _GeometryInputGuard.apply(factor).to(noise.dtype)
    return torch.einsum("cd,edphw->ecphw", live, noise)


def acquire(
    frame_images,
    frame_index,
    *,
    sensitivities=None,
    noise=None,
    sigma=0.0,
    noise_factor=None,
    keep_lines=None,
    rows=None,
    venc_m_s=None,
    particle_images=None,
    particle_frame_index=None,
):
    """Full Cartesian FFT/line/noise/mask/reconstruction graph from tensor images.

    ``frame_images[E,F,H,W]`` contains one encoding, or reference/PC encodings.
    Optional particle images use their own complete line-to-readout mapping.
    ``noise[E,C,P,H,W]`` is a fixed draw. Noise is added before undersampling, as
    in ``Extensions.finish``. ``keep_lines[H]`` is in acquisition order. No noise,
    sensitivities or parameter-dependent intermediate is retained across calls.
    Optional ``noise_factor[C,C]`` mixes the fixed draws before noise scaling and masking.
    """
    if frame_images.ndim != 4:
        raise ValueError("frame_images must be (E,F,H,W)")
    if venc_m_s is not None and frame_images.shape[0] != 2:
        raise ValueError("phase contrast requires reference and encoded images")
    ny, nx = frame_images.shape[-2:]
    if sensitivities is None:
        sensitivities = torch.ones(
            (1, ny, nx), dtype=frame_images.dtype, device=frame_images.device
        )
    if sensitivities.ndim != 3 or sensitivities.shape[1:] != (ny, nx):
        raise ValueError("sensitivities must be (C,H,W)")
    weighted = frame_images[:, None] * sensitivities[None, :, None]
    spectra = assemble(weighted, frame_index, rows)
    if particle_images is not None:
        if particle_frame_index is None:
            raise ValueError("particle images require a line-to-readout mapping")
        spectra = spectra + assemble(
            particle_images[:, None] * sensitivities[None, :, None], particle_frame_index, rows
        )
    if noise is not None:
        if noise.shape != spectra.shape or noise.requires_grad:
            raise ValueError("noise must be a fixed draw with the complete k-space shape")
        if noise_factor is not None:
            noise = mix_receiver_noise(noise, noise_factor)
        spectra = spectra + sigma * noise
    elif noise_factor is not None:
        raise ValueError("receiver noise_factor requires a fixed independent noise draw")
    if keep_lines is not None:
        if keep_lines.dtype != torch.bool or keep_lines.shape != (ny,):
            raise ValueError("keep_lines must be a fixed boolean acquisition-order mask")
        if rows is None:
            rows = (torch.arange(ny, device=spectra.device) - ny // 2) % ny
        spectra = spectra * keep_lines[torch.argsort(rows)][:, None]
    images = torch.fft.ifft2(spectra, norm="ortho")
    if images.shape[1] == 1:
        combined = images[:, 0]
    elif venc_m_s is not None:
        combined = combine_roemer(images, sensitivities)
    else:
        combined = combine_rss(images)
    phase = velocity = None
    if venc_m_s is not None:
        phase = torch.angle(combined[1] * combined[0].conj())
        velocity = phase / torch.pi * venc_m_s
    return AcquisitionResult(spectra, combined, combined[0].abs(), phase, velocity)


class AcquisitionPlan:
    """Reusable *discrete* topology/noise only, with modification detection.

    Create with already validated mappings (or ``from_protocol``). Training does
    not mutate the plan and does not retain the previous forward graph. Inputs
    remain fresh, so changed geometry/coil fields/flow always rebuild their graph.
    Exposed static tensors are version-checked to reject accidental in-place edits.
    Plans are device-specific and use the caller's current CUDA stream.
    """

    def __init__(
        self, frame_index, *, frames, matrix, encodings=1, channels=1, keep_lines=None, seed=0
    ):
        raw_index = torch.as_tensor(frame_index)
        if raw_index.is_floating_point() or raw_index.is_complex() or raw_index.dtype == torch.bool:
            raise ValueError("frame mapping requires integer identities")
        if (
            len(matrix) != 2
            or any(n < 1 for n in matrix)
            or frames < 1
            or encodings < 1
            or channels < 1
        ):
            raise ValueError("positive frame, encoding, coil and matrix counts required")
        index = raw_index.to(dtype=torch.long).detach().clone()
        if index.ndim != 2 or index.shape[1] != matrix[0]:
            raise ValueError("frame mapping shape must be (P,H)")
        if index.numel() == 0 or bool((index < 0).any()) or bool((index >= frames).any()):
            raise ValueError("frame mapping references missing frames")
        self.frame_index = index
        self.frames, self.matrix = frames, tuple(matrix)
        self.encodings, self.channels = encodings, channels
        self.rows = (torch.arange(matrix[0], device=index.device) - matrix[0] // 2) % matrix[0]
        self.keep_lines = None
        if keep_lines is not None:
            keep = (
                torch.as_tensor(keep_lines, dtype=torch.bool, device=index.device).detach().clone()
            )
            if keep.shape != (matrix[0],):
                raise ValueError("acquired-line mask must have shape (H,)")
            self.keep_lines = keep
        self.noise = fixed_noise(
            (encodings, channels, index.shape[0], *matrix), seed=seed, device=index.device
        )
        self._static = tuple(
            v for v in (self.frame_index, self.rows, self.keep_lines, self.noise) if v is not None
        )
        self._versions = tuple(v._version for v in self._static)
        self._ready = None
        if index.is_cuda:
            self._ready = torch.cuda.Event()
            self._ready.record(torch.cuda.current_stream(index.device))

    @classmethod
    def from_protocol(cls, protocol, frame_times_s, *, device="cpu", max_gap_s=None, seed=0):
        """Prepare exact older nearest-frame/line identities with coverage checks.

        Explicit one-line-per-TR mode additionally requires full geometry history
        through the readout. Flow/RF preparation coverage must be checked by the
        flow provider against its own native clocks before constructing its plan.
        """
        if protocol.acquisition is not None:
            preparation = 0 if protocol.lagrangian is None else protocol.lagrangian.catalysation
            validate_clock_coverage(
                frame_times_s,
                reference_kspace.line_times(protocol),
                readout_duration_s=protocol.acquisition.readout_duration_ms * 1e-3,
                preparation_start_s=protocol.start_time_s - preparation * protocol.tr_ms * 1e-3,
            )
        index, _ = reference_kspace.map_lines_to_frames(protocol, frame_times_s, max_gap_s)
        return cls(
            torch.as_tensor(index, device=device),
            frames=len(frame_times_s),
            matrix=protocol.matrix,
            encodings=2 if protocol.pc is not None else 1,
            channels=1 if protocol.coils is None else protocol.coils.count,
            keep_lines=None
            if protocol.coils is None
            else _protocol_line_mask(protocol.coils, protocol.matrix[0]),
            seed=seed,
        )

    def __call__(self, frame_images, **kwargs):
        current = tuple(
            v for v in (self.frame_index, self.rows, self.keep_lines, self.noise) if v is not None
        )
        if len(current) != len(self._static) or any(
            value is not prepared for value, prepared in zip(current, self._static, strict=True)
        ):
            raise RuntimeError("acquisition topology/noise replaced; construct a new plan")
        if any(
            value._version != version
            for value, version in zip(self._static, self._versions, strict=True)
        ):
            raise RuntimeError("acquisition topology/noise modified; construct a new plan")
        if frame_images.shape != (self.encodings, self.frames, *self.matrix):
            raise ValueError(
                "changed frame/encoding/image topology requires a new acquisition plan"
            )
        sens = kwargs.get("sensitivities")
        channels = 1 if sens is None else sens.shape[0]
        if channels != self.channels:
            raise ValueError("changed coil count requires a new acquisition plan")
        if frame_images.device != self.frame_index.device:
            raise ValueError("changed device requires a new acquisition plan")
        if self._ready is not None:
            stream = torch.cuda.current_stream(frame_images.device)
            stream.wait_event(self._ready)
            for value in self._static:
                value.record_stream(stream)
        return acquire(
            frame_images,
            self.frame_index,
            rows=self.rows,
            keep_lines=self.keep_lines,
            noise=self.noise,
            **kwargs,
        )


def _protocol_line_mask(spec, ny):
    lines = np.arange(ny)
    keep = lines % spec.acceleration == 0
    first = ny // 2 - spec.acs_lines // 2
    return keep | ((lines >= first) & (lines < first + spec.acs_lines))


def validate_clock_coverage(
    source_times_s, line_times_s, *, readout_duration_s=0.0, preparation_start_s=None
):
    """Preparation-time rejection of missing, unordered or uncovered source clocks."""
    source = np.asarray(source_times_s, dtype=float)
    lines = np.asarray(line_times_s, dtype=float)
    if (
        source.ndim != 1
        or source.size == 0
        or not np.isfinite(source).all()
        or np.any(np.diff(source) <= 0)
    ):
        raise ValueError("source times must be finite and strictly increasing")
    if (
        lines.size == 0
        or not np.isfinite(lines).all()
        or not np.isfinite(readout_duration_s)
        or readout_duration_s < 0
        or (preparation_start_s is not None and not np.isfinite(preparation_start_s))
    ):
        raise ValueError("finite acquisition times and nonnegative readout duration required")
    low = lines.min() if preparation_start_s is None else preparation_start_s
    high = lines.max() + readout_duration_s / 2
    if low < source[0] - 1e-9 or high > source[-1] + 1e-9:
        raise ValueError(f"source history does not cover preparation/readout [{low}, {high}] s")
    return float(low), float(high)
