"""Differentiable CT spectral/count-domain physics with explicit noise policy.

Deterministic expectation means expected counts followed by PSF and log; it is
not the mean of noisy log measurements. Exact sampled observations are exposed
separately and refuse trainable upstream rates because Poisson samples have no
ordinary pathwise derivative. Conditional sampled blur/read-noise derivatives
hold those rates fixed. Electronic noise has zero mean; its deterministic scale
fit requires a noise likelihood or moments, rather than an image-mean objective.
"""

import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from cardioforger.imaging.ct import projector, spectrum
from cardioforger.imaging.ct.acquisition import mu_water_per_m
from cardioforger.imaging.ct.tensor_controls import (
    gaussian_radius,
    has_trainable,
    scanner_value,
)

_GAUSSIAN_EXECUTION = ContextVar("ct_gaussian_execution", default="auto")
_GAUSSIAN_PRECISION = ContextVar("ct_gaussian_precision", default="float64")
_GAUSSIAN_TABLES = ContextVar("ct_gaussian_tables", default=None)


@contextmanager
def gaussian_precision(precision):
    """Select native arithmetic, retaining incoming/output dtype and radius policy."""
    if precision not in ("float32", "float64"):
        raise ValueError("Gaussian precision must be float32 or float64")
    token = _GAUSSIAN_PRECISION.set(precision)
    tables_token = _GAUSSIAN_TABLES.set({} if precision == "float32" else None)
    try:
        yield
    finally:
        _GAUSSIAN_TABLES.reset(tables_token)
        _GAUSSIAN_PRECISION.reset(token)


@contextmanager
def gaussian_execution(backend):
    """Select ``auto``/``cuda`` or the original ``torch`` Gaussian for a call scope.

    Auto uses the FP32/FP64 CUDA tile domain and retains Torch otherwise.
    Torch is also the reference for higher derivatives; native VJPs are first-order.
    This execution choice never changes geometry caches, support or physical inputs.
    """
    if backend not in ("auto", "torch", "cuda"):
        raise ValueError("Gaussian execution must be auto, torch or cuda")
    token = _GAUSSIAN_EXECUTION.set(backend)
    try:
        yield
    finally:
        _GAUSSIAN_EXECUTION.reset(token)


@dataclass
class TensorSpectrum:
    """One forward evaluation's live spectrum, never retained across backwards.

    Energy quadrature (including the iodine K-edge boundary) and discrete kVp are
    fixed. Water/bone ratios follow the original spectrum-effective calibration,
    including its dependence on filtration. Pixel fluence uses the same air filter.
    """

    energies_kev: torch.Tensor
    weights: torch.Tensor
    log_weights: torch.Tensor
    water_ratio: torch.Tensor
    bone_ratio: torch.Tensor
    iodine_ratio: torch.Tensor | None
    profile_weights: torch.Tensor
    profile_log_weights: torch.Tensor
    air_transmission: torch.Tensor
    spatial: bool
    reference: object


def build_spectrum(acquisition, controls=None, *, iodine=False, device, energy_edges_kev=()):
    """Build the frozen-quadrature spectrum with live filtration/Bowtie/heel."""
    if acquisition.spectrum != "poly":
        if iodine:
            raise ValueError("Explicit iodine requires a polychromatic spectrum")
        if controls is not None and any(
            getattr(controls, name) is not None
            for name in ("filtration_mm_al", "bowtie_mm_al", "heel_mm_al")
        ):
            raise ValueError("Spectral filtration controls require a polychromatic spectrum")
        return None
    reference = spectrum.build_spectrum(
        acquisition.kvp,
        acquisition.spectrum_bins,
        acquisition.filtration_mm_al,
        iodine=iodine,
        extra_edges_kev=energy_edges_kev,
    )
    energy = torch.as_tensor(reference.energies_kev, dtype=torch.float64, device=device)

    def coefficient(material):
        return torch.as_tensor(
            spectrum.mass_attenuation_cm2_g(material, reference.energies_kev),
            dtype=torch.float64,
            device=device,
        )

    mu_al = coefficient("aluminium") * spectrum.AL_DENSITY_G_CM3
    filtration = scanner_value(acquisition, controls, "filtration_mm_al", device=device)
    baseline = torch.as_tensor(reference.weights, dtype=torch.float64, device=device)
    log_weights = torch.log(baseline) - mu_al * (filtration - acquisition.filtration_mm_al) / 10
    log_weights = log_weights - torch.logsumexp(log_weights, dim=0)
    weights = log_weights.exp()
    water, bone = coefficient("water"), coefficient("bone")
    rw, rb = water / (weights * water).sum(), bone / (weights * bone).sum()
    ri = 0.1 * coefficient("iodine") if iodine else None
    u, v = projector.detector_coordinates(acquisition, device)
    un = u / (acquisition.detector_cols * acquisition.detector_pitch_m[0] / 2)
    vn = v / (acquisition.detector_rows * acquisition.detector_pitch_m[1] / 2)
    bowtie = scanner_value(acquisition, controls, "bowtie_mm_al", device=device)
    heel = scanner_value(acquisition, controls, "heel_mm_al", device=device)
    mm = bowtie * un[None] ** 2 + heel * (1 + vn[:, None]) / 2
    filtered_log_weights = log_weights[:, None, None] - mu_al[:, None, None] * mm[None] / 10
    log_transmission = torch.logsumexp(filtered_log_weights, dim=0)
    profile_log_weights = filtered_log_weights - log_transmission[None]
    spatial = acquisition.fluence_profile.active or (
        controls is not None
        and (controls.bowtie_mm_al is not None or controls.heel_mm_al is not None)
    )
    return TensorSpectrum(
        energy,
        weights,
        log_weights,
        rw,
        rb,
        ri,
        profile_log_weights.exp(),
        profile_log_weights,
        log_transmission.exp(),
        spatial,
        reference,
    )


def spectral_projection(basis_integrals, model, acquisition, controls=None):
    """Return ``(pre-scatter log attenuation, upstream-filtered air counts)``.

    Basis channels are water/bone[/iodine], or one mono attenuation channel.
        Shape is ``(channels, ..., rows, cols)``; sample/view axes are batched.
    """
    photons = scanner_value(acquisition, controls, "photons_per_ray", device=basis_integrals.device)
    if model is None:
        if len(basis_integrals) != 1:
            raise ValueError("Monochromatic CT requires one basis channel")
        return basis_integrals[0], photons
    if len(basis_integrals) != (3 if model.iodine_ratio is not None else 2):
        raise ValueError("CT spectral basis channel count differs from its material model")
    coefficient_shape = (-1,) + (1,) * (basis_integrals.ndim - 1)
    per_bin = (
        model.water_ratio.reshape(coefficient_shape) * basis_integrals[0]
        + model.bone_ratio.reshape(coefficient_shape) * basis_integrals[1]
    )
    if model.iodine_ratio is not None:
        per_bin = per_bin + model.iodine_ratio.reshape(coefficient_shape) * basis_integrals[2]
    weight_shape = (
        (len(model.weights),)
        + (1,) * (basis_integrals.ndim - 3)
        + tuple(model.profile_log_weights.shape[-2:])
    )
    p = -torch.logsumexp(model.profile_log_weights.reshape(weight_shape) - per_bin, dim=0)
    return p, photons * model.air_transmission


def _gaussian_blur_torch(counts, sigma, *, pitch=(1.0, 1.0), padding="replicate", multiplier=1):
    """Piecewise fixed Gaussian stencil; live sigma never enters an integer cast.

    Only support selection inspects a detached scalar. Away from ceil(3*sigma/pitch)
    boundaries this is the derivative of the original truncated normalized kernel.
    At zero the identity limit is smooth and has zero sigma derivative.
    """
    shape = counts.shape
    image = counts.reshape(-1, 1, *shape[-2:])
    for axis, spacing in ((-1, pitch[0]), (-2, pitch[1])):
        pixels = sigma * multiplier / spacing
        radius = gaussian_radius(sigma, spacing, multiplier)
        x = torch.arange(-radius, radius + 1, dtype=counts.dtype, device=counts.device)
        # Avoid 0/0 and exp(-inf) derivative NaNs in the zero-width limit.
        safe = pixels.clamp(min=math.sqrt(torch.finfo(counts.dtype).tiny))
        kernel = torch.exp(-0.5 * (x / safe) ** 2)
        kernel = kernel / kernel.sum()
        pads = (radius, radius, 0, 0) if axis == -1 else (0, 0, radius, radius)
        image = F.pad(image, pads, mode=padding)
        kernel = kernel.reshape(1, 1, 1, -1) if axis == -1 else kernel.reshape(1, 1, -1, 1)
        image = F.conv2d(image, kernel)
    return image.reshape(shape)


def _gaussian_blur(counts, sigma, *, pitch=(1.0, 1.0), padding="replicate", multiplier=1):
    backend = _GAUSSIAN_EXECUTION.get()
    if backend != "torch" and counts.is_cuda and counts.dtype in (torch.float32, torch.float64):
        from cardioforger.imaging.ct.gaussian_cuda import MAX_RADIUS, gaussian_axis

        radii = [gaussian_radius(sigma, spacing, multiplier) for spacing in pitch]
        if (
            max(radii) <= MAX_RADIUS
            and counts.numel() // max(counts.shape[-1], 1) <= 65535
            and all(counts.shape[-2:])
        ):
            result = counts.float() if _GAUSSIAN_PRECISION.get() == "float32" else counts
            for axis, spacing, radius in zip((-1, -2), pitch, radii, strict=True):
                cache = _GAUSSIAN_TABLES.get()
                if torch.is_inference(sigma):
                    cache = None  # Inference tensors do not expose mutation versions.
                key = (
                    (
                        id(sigma),
                        sigma._version,
                        spacing,
                        multiplier,
                        radius,
                        result.dtype,
                        result.device,
                    )
                    if cache is not None
                    else None
                )
                result = gaussian_axis(
                    result,
                    sigma * multiplier / spacing,
                    radius,
                    axis,
                    padding,
                    table_cache=cache,
                    table_key=key,
                    table_source=sigma,
                )
            return result.to(counts.dtype)
    if backend == "cuda":
        raise ValueError("Requested Gaussian CUDA backend is outside its FP32/FP64 tile domain")
    return _gaussian_blur_torch(counts, sigma, pitch=pitch, padding=padding, multiplier=multiplier)


def scatter_counts(primary, air, line_integrals, acquisition, controls=None):
    """Original two-width, zero-padded count scatter, including strength=0 slope."""
    device, dtype = primary.device, primary.dtype
    strength = scanner_value(acquisition, controls, "scatter_strength", device=device, dtype=dtype)
    sigma = scanner_value(acquisition, controls, "scatter_sigma_m", device=device, dtype=dtype)
    scale = scanner_value(
        acquisition, controls, "scatter_thickness_scale_m", device=device, dtype=dtype
    )
    # A declared zero-valued strength retains its nonzero derivative. Only an
    # absent zero-effect configuration may take the original identity shortcut.
    if acquisition.scatter.strength == 0 and (
        controls is None or controls.scatter_strength is None
    ):
        # The output really is independent of these length scales at strength
        # zero; expose the exact zero derivatives without doing convolutions.
        return primary + (sigma + scale) * 0
    p = line_integrals.clamp(min=0)
    thickness = p / mu_water_per_m(acquisition.kvp)
    broad = thickness / (thickness + scale)
    source = air * (-torch.expm1(-p)) * torch.exp(-0.5 * p)
    narrow = _gaussian_blur(
        source * (1 - broad), sigma, pitch=acquisition.detector_pitch_m, padding="constant"
    )
    wide = _gaussian_blur(
        source * broad, sigma, pitch=acquisition.detector_pitch_m, padding="constant", multiplier=2
    )
    return primary + strength * (narrow + wide)


# Private, view-chunked streams: no global RNG consumption, including recompute.
_GAUSSIAN_NOISE_CHUNK_VIEWS = 16
_GAUSSIAN_RATE_FLOOR = 1e-6


def _count_normal(reference, seed, stream, chunk):
    mixed = (int(seed) + stream * 1000000007 + chunk * 1000000009) % ((1 << 63) - 1)
    generator = torch.Generator(device=reference.device).manual_seed(mixed)
    return torch.randn(
        reference.shape, device=reference.device, dtype=torch.float32, generator=generator
    ).to(reference.dtype)


def _fraction_below(values, threshold, *, inclusive=False):
    total = torch.zeros((), device=values.device, dtype=torch.int64)
    for part in values.detach().split(_GAUSSIAN_NOISE_CHUNK_VIEWS):
        total = total + ((part <= threshold) if inclusive else (part < threshold)).sum()
    return float(total) / values.numel()


class _GaussianPhoton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rate, seed):
        ctx.save_for_backward(rate)
        ctx.seed = seed
        output = torch.empty_like(rate)
        for index, start in enumerate(range(0, rate.shape[0], _GAUSSIAN_NOISE_CHUNK_VIEWS)):
            part = rate[start : start + _GAUSSIAN_NOISE_CHUNK_VIEWS]
            epsilon = _count_normal(part, seed, 0, index)
            output[start : start + len(part)] = (
                part + part.clamp_min(_GAUSSIAN_RATE_FLOOR).sqrt() * epsilon
            )
        return output

    @staticmethod
    def backward(ctx, gradient):
        (rate,) = ctx.saved_tensors
        result = torch.empty_like(gradient)
        for index, start in enumerate(range(0, rate.shape[0], _GAUSSIAN_NOISE_CHUNK_VIEWS)):
            part = rate[start : start + _GAUSSIAN_NOISE_CHUNK_VIEWS]
            epsilon = _count_normal(part, ctx.seed, 0, index)
            derivative = 1 + (0.5 * epsilon / part.clamp_min(_GAUSSIAN_RATE_FLOOR).sqrt()) * (
                part >= _GAUSSIAN_RATE_FLOOR
            )
            result[start : start + len(part)] = gradient[start : start + len(part)] * derivative
        return result, None


class _GaussianElectronic(torch.autograd.Function):
    @staticmethod
    def forward(ctx, counts, sigma, seed):
        if sigma.numel() != 1:
            raise ValueError("Gaussian electronic noise requires a scalar detector scale")
        ctx.save_for_backward(sigma)
        ctx.seed = seed
        output = torch.empty_like(counts)
        for index, start in enumerate(range(0, counts.shape[0], _GAUSSIAN_NOISE_CHUNK_VIEWS)):
            part = counts[start : start + _GAUSSIAN_NOISE_CHUNK_VIEWS]
            output[start : start + len(part)] = part + sigma * _count_normal(part, seed, 1, index)
        return output

    @staticmethod
    def backward(ctx, gradient):
        (sigma,) = ctx.saved_tensors
        scale_gradient = torch.zeros_like(sigma)
        for index, start in enumerate(range(0, gradient.shape[0], _GAUSSIAN_NOISE_CHUNK_VIEWS)):
            part = gradient[start : start + _GAUSSIAN_NOISE_CHUNK_VIEWS]
            scale_gradient = scale_gradient + (part * _count_normal(part, ctx.seed, 1, index)).sum()
        return gradient, scale_gradient.reshape_as(sigma), None


class _ChunkedCountLog(torch.autograd.Function):
    """Same detector log equation without full-size clamp/divide/log temporaries.

    Broadcast air is a view. Air cotangents are accumulated in FP64; count
    arithmetic retains its incoming dtype. Neither saved input is mutated.
    """

    @staticmethod
    def forward(ctx, counts, air, floor):
        ctx.save_for_backward(counts, air)
        ctx.floor = floor
        output = torch.empty_like(counts)
        broadcast_air = air.expand_as(counts)
        for start in range(0, counts.shape[0], _GAUSSIAN_NOISE_CHUNK_VIEWS):
            stop = start + _GAUSSIAN_NOISE_CHUNK_VIEWS
            output[start:stop] = -torch.log(
                counts[start:stop].clamp(min=floor) / broadcast_air[start:stop]
            )
        return output

    @staticmethod
    def backward(ctx, gradient):
        counts, air = ctx.saved_tensors
        count_gradient = torch.empty_like(counts) if ctx.needs_input_grad[0] else None
        air_shape = (1,) * (counts.ndim - air.ndim) + tuple(air.shape)
        air_gradient = (
            torch.zeros(air_shape, device=air.device, dtype=torch.float64)
            if ctx.needs_input_grad[1]
            else None
        )
        broadcast_air = air.expand_as(counts)
        for start in range(0, counts.shape[0], _GAUSSIAN_NOISE_CHUNK_VIEWS):
            stop = start + _GAUSSIAN_NOISE_CHUNK_VIEWS
            part = counts[start:stop]
            incoming = gradient[start:stop]
            if count_gradient is not None:
                count_gradient[start:stop] = (-incoming / part.clamp(min=ctx.floor)) * (
                    part >= ctx.floor
                )
            if air_gradient is not None:
                contribution = incoming / broadcast_air[start:stop]
                reduce_axes = tuple(axis for axis, size in enumerate(air_shape) if size == 1)
                if reduce_axes:
                    contribution = contribution.sum(
                        dim=reduce_axes, keepdim=True, dtype=torch.float64
                    )
                else:
                    contribution = contribution.to(torch.float64)
                if air_shape[0] == 1:
                    air_gradient.add_(contribution)
                else:
                    air_gradient[start:stop].add_(contribution)
        if air_gradient is not None:
            air_gradient = air_gradient.reshape_as(air).to(air.dtype)
        return count_gradient, air_gradient, None


def apply_detector(
    expected_counts,
    air,
    acquisition,
    controls=None,
    *,
    seed=0,
    observation=False,
    floor_counts=None,
    conditional=False,
    diagnostics=None,
):
    """Expected-count or exact sampled detector log data, with matching air PSF.

    ``observation="gaussian_reparameterized"`` is an explicit Gaussian
    approximation: lambda + sqrt(max(lambda, 1e-6)) * epsilon, detector blur,
    then electronic sigma * eta and a one-count pre-log floor. It is not exact
    Poisson sampling. Independent private FP32 normals are regenerated by chunk
    in backward, preserving rate/variance gradients without storing noise arrays.
    Clipped bins have zero derivative through the hard count floor.

    Expectation never invents a pathwise Poisson derivative. ``observation=True``
    reproduces the original photon/electronic draws and one-photon observation
    floor, and rejects differentiable inputs. ``conditional=True`` permits live
    blur and electronic scales with fixed upstream counts/air. For a fixed seed,
    electronic noise is reparameterized as sigma times a fixed standard-normal
    draw. The blur derivative conditions on the sampled Poisson counts. Neither
    derivative estimates a gradient through the Poisson rate. Fractional
    deterministic counts keep the original explicit-count machine-tiny floor.
    Older ideal/mono identity is
    handled by the tensor renderer before count-domain conversion when applicable.
    ``floor_counts=1`` explicitly retains the original non-count-domain detector
    floor even without sampling. This selects a numerical observation policy,
    not a trainable physical parameter.
    """
    gaussian = observation == "gaussian_reparameterized"
    if gaussian and not acquisition.noise:
        raise ValueError("Gaussian count observation requires the pinned acquisition noise flag")
    if gaussian and (not torch.isfinite(expected_counts).all() or (expected_counts < 0).any()):
        raise ValueError("Gaussian count rates must be finite and nonnegative")
    if conditional and not observation:
        raise ValueError("Conditional detector gradients require sampled observations")
    upstream = controls
    if conditional and controls is not None:
        upstream = replace(controls, blur_sigma_px=None, electronic_noise_counts=None)
    if (
        observation
        and not gaussian
        and (
            expected_counts.requires_grad
            or (isinstance(air, torch.Tensor) and air.requires_grad)
            or has_trainable(upstream)
        )
    ):
        raise ValueError("Sampled Poisson observation has no pathwise gradient; use expectation")
    dtype = expected_counts.dtype
    counts = (
        expected_counts.to(torch.float32)
        if observation and acquisition.noise and not gaussian
        else expected_counts
    )
    air = torch.as_tensor(air, device=counts.device, dtype=counts.dtype)
    sigma = scanner_value(
        acquisition, controls, "blur_sigma_px", device=counts.device, dtype=counts.dtype
    )
    electronic = scanner_value(
        acquisition, controls, "electronic_noise_counts", device=counts.device, dtype=counts.dtype
    )
    if gaussian:
        counts = _GaussianPhoton.apply(counts, int(seed))
    elif observation and acquisition.noise:
        generator = torch.Generator(device=counts.device).manual_seed(int(seed))
        counts = torch.poisson(counts, generator=generator)
    if acquisition.detector.blur_sigma_px > 0 or (
        controls is not None and controls.blur_sigma_px is not None
    ):
        counts = _gaussian_blur(counts, sigma)
        if air.ndim >= 2:
            air = _gaussian_blur(air, sigma)
    if gaussian:
        counts = _GaussianElectronic.apply(counts, electronic, int(seed))
    elif observation and acquisition.noise:
        generator = torch.Generator(device=counts.device).manual_seed(int(seed) + 1)
        counts = counts + electronic * torch.randn(
            counts.shape, device=counts.device, dtype=counts.dtype, generator=generator
        )
    if floor_counts is None:
        floor = 1.0 if observation and acquisition.noise else torch.finfo(counts.dtype).tiny
    elif (
        not isinstance(floor_counts, int | float)
        or isinstance(floor_counts, bool)
        or not math.isfinite(floor_counts)
        or floor_counts <= 0
    ):
        raise ValueError("Detector count floor must be a finite positive number")
    else:
        floor = floor_counts
    if gaussian and diagnostics is not None:
        # Sparse deterministic quantile sample avoids a second full-bank allocation.
        flat = expected_counts.detach().reshape(-1)
        sample = flat[:: max(1, flat.numel() // 65536)].to(torch.float32)
        diagnostics.update(
            approximation="Gaussian reparameterization, not exact Poisson",
            rate_sample_quantiles=torch.quantile(
                sample, sample.new_tensor([0, 0.01, 0.05, 0.5, 0.95, 0.99, 1])
            )
            .cpu()
            .tolist(),
            rate_fraction_below_10=_fraction_below(expected_counts, 10),
            post_electronic_fraction_clipped_at_1=_fraction_below(counts, 1, inclusive=True),
            count_floor=1.0,
            variance_rate_floor=_GAUSSIAN_RATE_FLOOR,
            normal_dtype="float32 promoted to count dtype",
            chunk_views=_GAUSSIAN_NOISE_CHUNK_VIEWS,
            chunk_seed_policy="(seed + stream*1000000007 + chunk*1000000009) % (2**63-1)",
            stream_order="photon stream0, detector blur, electronic stream1, floor1, log",
        )
    # Electronic scale's zero expectation derivative stays explicit rather than
    # becoming an unused parameter in autograd.grad.
    if gaussian:
        # Electronic reparameterization already owns a live sigma derivative.
        # Avoid the older mean-placeholder copy and three full log temporaries.
        return _ChunkedCountLog.apply(counts, air, floor).to(dtype)
    counts = counts + electronic * 0
    return (-torch.log(counts.clamp(min=floor) / air)).to(dtype)


def electronic_variance(acquisition, controls=None, *, device):
    """Additive electronic count-noise variance (counts squared), fully live.

    This is a statistic of the original post-PSF independent Gaussian noise;
    it makes no independence claim for the blurred photon noise.
    """
    sigma = scanner_value(acquisition, controls, "electronic_noise_counts", device=device)
    return sigma.square()


class _SpatialInverse(torch.autograd.Function):
    """Newton inverse of the spatial water response, implicit derivative backward."""

    @staticmethod
    def forward(ctx, values, log_weights, water_ratio):
        target = values.clamp(min=0)
        # The response is increasing and concave, so Newton from this lower bound stays
        # below the root. FP32 steps approach it and one FP64 step restores full precision.
        # The result is then the midpoint of the root's cell on the reference's 28-bisection
        # grid, which is the value those bisections return.
        result = target.float() / water_ratio.max().float()
        for precision in (torch.float32, torch.float32, torch.float32, torch.float64):
            goal = target.to(precision)
            rw = water_ratio.to(precision)[:, None, None]
            logw = log_weights.to(precision)[None]
            exponent = logw - result.to(precision)[:, None] * rw[None]
            total = torch.logsumexp(exponent, dim=1)
            slope = (torch.exp(exponent - total[:, None]) * rw[None]).sum(1)
            result = result.to(precision) + (goal + total) / slope
        cell = (target / water_ratio.min() + 1) / (1 << 28)
        result = torch.where(target == 0, 0, (torch.floor(result / cell) + 0.5) * cell)
        ctx.active = values > 0
        ctx.save_for_backward(result, log_weights, water_ratio)
        return result

    @staticmethod
    def backward(ctx, gradient):
        result, log_weights, rw = ctx.saved_tensors
        probability = torch.softmax(
            log_weights[None] - result[:, None] * rw[None, :, None, None], dim=1
        )
        slope = (probability * rw[None, :, None, None]).sum(1)
        scaled = gradient * ctx.active / slope
        grad_values = scaled
        grad_log_weights = (scaled[:, None] * probability).sum(0)
        grad_ratio = -(scaled[:, None] * result[:, None] * probability).sum((0, 2, 3))
        return grad_values, grad_log_weights, grad_ratio


class _PairedSpatialInverse(torch.autograd.Function):
    """Same inverse, without retaining a list of all chunk outputs before cat."""

    @staticmethod
    def forward(ctx, values, log_weights, water_ratio, chunk):
        result = torch.empty(values.shape, device=values.device, dtype=torch.float64)
        active = torch.empty(values.shape, device=values.device, dtype=torch.bool)
        for first in range(0, len(values), chunk):
            last = min(first + chunk, len(values))
            scratch = SimpleNamespace(save_for_backward=lambda *args: None)
            piece = _SpatialInverse.forward(
                scratch, values[first:last].double(), log_weights, water_ratio
            )
            result[first:last].copy_(piece)
            active[first:last].copy_(scratch.active)
        ctx.chunk, ctx.input_dtype = chunk, values.dtype
        ctx.save_for_backward(result, log_weights, water_ratio, active)
        # Return the saved FP64 output itself, preserving implicit gradgrad paths.
        return result

    @staticmethod
    def backward(ctx, gradient):
        # Nonreentrant checkpoint consumes a saved-tensor unpack: read only once.
        result, log_weights, water_ratio, active = ctx.saved_tensors
        values_gradient = torch.empty_like(result)
        log_weights_gradient = torch.zeros_like(log_weights)
        ratio_gradient = torch.zeros_like(water_ratio)
        for first in reversed(range(0, len(result), ctx.chunk)):
            last = min(first + ctx.chunk, len(result))
            scratch = SimpleNamespace(
                saved_tensors=(result[first:last], log_weights, water_ratio),
                active=active[first:last],
            )
            values, weights, ratio = _SpatialInverse.backward(scratch, gradient[first:last])
            values_gradient[first:last] = values
            log_weights_gradient += weights
            ratio_gradient += ratio
        return values_gradient.to(ctx.input_dtype), log_weights_gradient, ratio_gradient, None


def _paired_water_linearise(line_integrals, model, acquisition, controls=None):
    """Memory-bounded spatial calibration for the optional live paired path only."""
    if model is None or not acquisition.water_correction or not model.spatial:
        return water_linearise(line_integrals, model, acquisition, controls)
    shape = line_integrals.shape
    values = line_integrals.reshape(-1, *shape[-2:])
    chunk = max(1, (1 << 20) // model.profile_weights.numel())
    return (
        _PairedSpatialInverse.apply(values, model.profile_log_weights, model.water_ratio, chunk)
        .reshape(shape)
        .to(line_integrals.dtype)
    )


def water_linearise(line_integrals, model, acquisition, controls=None):
    """Original water calibration, with live spectral calibration derivatives.

    Non-spatial calibration retains its 4096-sample piecewise-linear table. Spatial
    calibration solves the same monotone inverse by Newton iteration and uses its true
    implicit derivative. Workspace stays bounded.
    """
    if model is None or not acquisition.water_correction:
        return line_integrals
    original_shape = line_integrals.shape
    values = line_integrals.double()
    if model.spatial:
        # A single view is accepted alongside a projection stack.
        values = values.reshape(-1, *values.shape[-2:])
        chunk = max(1, (1 << 24) // model.profile_weights.numel())
        result = torch.cat(
            [
                _SpatialInverse.apply(
                    values[start : start + chunk], model.profile_log_weights, model.water_ratio
                )
                for start in range(0, len(values), chunk)
            ]
        )
        return result.reshape(original_shape).to(line_integrals.dtype)
    path = torch.linspace(0, 1, 4096, dtype=torch.float64, device=values.device)
    reference = mu_water_per_m(acquisition.kvp) * path
    signal = -torch.logsumexp(
        model.log_weights[:, None] - model.water_ratio[:, None] * reference[None], dim=0
    )
    value = values.clamp(min=0)
    index = torch.searchsorted(signal, value.contiguous()).clamp(1, len(signal) - 1)
    low, high = signal[index - 1], signal[index]
    fraction = ((value - low) / (high - low)).clamp(0, 1)
    result = reference[index - 1] + fraction * (reference[index] - reference[index - 1])
    slope = (reference[-1] - reference[-2]) / (signal[-1] - signal[-2])
    result = torch.where(value > signal[-1], reference[-1] + (value - signal[-1]) * slope, result)
    return result.to(line_integrals.dtype)
