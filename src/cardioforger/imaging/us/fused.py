"""Launch wrappers for the fused ultrasound CUDA kernels (``kernels.cu``).

Each forward kernel evaluates the float32 model of its Torch reference
(``USEngine._deposit_torch`` and ``_ApertureScheme._field_gain``) without per-(scatterer,
element) temporaries. Requested first derivatives use bounded Torch CUDA recomputation
(see ``adjoint``); inference retains the original forward kernels and current Torch stream.
"""

from pathlib import Path

import numpy as np
import torch

BACKENDS = ("auto", "fused", "torch")
_THREADS = 256
_MAX_BLOCKS = 1 << 20
_MODULES = {}  # device index -> RawModule (a CUDA module is loaded per device)


def resolve(backend, device):
    """``"fused"`` or ``"torch"`` for a requested backend on ``device``."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    cuda = torch.device(device).type == "cuda"
    if backend == "auto":
        return "fused" if cuda else "torch"
    if backend == "fused" and not cuda:
        raise ValueError("The fused ultrasound kernels need a CUDA device")
    return backend


def _kernel(name, index):
    import cupy

    if index not in _MODULES:
        source = (Path(__file__).parent / "receive_model.cuh").read_text()
        source += (Path(__file__).parent / "kernels.cu").read_text()
        _MODULES[index] = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
    return _MODULES[index].get_function(name)


def _launch(name, work, device, *args):
    import cupy

    if work == 0:
        return
    blocks = min((work + _THREADS - 1) // _THREADS, _MAX_BLOCKS)
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    # the tensors' device must be current for the DLPack export, the module load and the launch
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        converted = [
            cupy.from_dlpack(a.detach() if a.requires_grad else a)
            if isinstance(a, torch.Tensor)
            else a
            for a in args
        ]
        _kernel(name, index)((blocks,), (_THREADS,), tuple(converted))


def _deposit_impulses(
    impulses,
    points,
    path,
    gain,
    element_x,
    *,
    samples,
    classes,
    constants,
    screen=None,
    transmit_delay=None,
):
    """Add one chunk's receive impulses into ``impulses`` (classes * elements * samples).

    ``points`` (n, 3), ``path`` and ``gain`` (n,) float32; ``constants`` holds the engine's
    speed, sampling rate, directivity scale, reference distance, alpha, slope*sigma,
    maximum path and the power-law flag in that order.
    """
    speed, rate, directivity, reference, alpha, slope_sigma, max_path, power_law = constants
    elements = len(element_x)
    _launch(
        "deposit_impulses",
        len(points) * elements,
        points.device,
        points.contiguous(),
        path.float().contiguous(),
        gain.float().contiguous(),
        element_x.float().contiguous(),
        impulses,
        np.int64(len(points)),
        np.int32(elements),
        np.int32(samples),
        np.int32(classes),
        np.float32(speed),
        np.float32(rate),
        np.float32(directivity),
        np.float32(reference),
        np.float32(alpha),
        np.float32(slope_sigma),
        np.float32(max_path),
        np.int32(power_law),
        # Valid dummy pointers when off; the kernel does not dereference them.
        screen.frequency if screen is not None else path,
        screen.phase if screen is not None else path,
        transmit_delay.contiguous() if screen is not None else path,
        np.int32(screen.modes if screen is not None else 0),
        np.float32(screen.scale if screen is not None else 0.0),
        np.float32(screen.config.delay_rms_s if screen is not None else 0.0),
        np.float32(screen.config.screen_depth_m if screen is not None else 0.0),
        np.float64(speed),
        np.float64(rate),
    )


def _aperture_field(
    points, element_x, delay, apod, *, wavenumber, speed, directivity, reference, scale
):
    """``|sum_e apod_e sinc(.) (ref / r_e) exp(-i k (c delay_e + r_e))| / scale`` per point,
    zero where z <= 0; float32 (n,)."""
    out = torch.empty(len(points), device=points.device)
    _launch(
        "aperture_field",
        len(points),
        points.device,
        points.contiguous(),
        element_x.float().contiguous(),
        delay.float().contiguous(),
        apod.float().contiguous(),
        out,
        np.int64(len(points)),
        np.int32(len(element_x)),
        np.float32(wavenumber),
        np.float32(speed),
        np.float32(directivity),
        np.float32(reference),
        np.float32(scale),
    )
    return out


def deposit_impulses(
    impulses,
    points,
    path,
    gain,
    element_x,
    *,
    samples,
    classes,
    constants,
    screen=None,
    transmit_delay=None,
):
    """Deposit with the original CUDA forward and optional bounded CUDA adjoint.

    Returns the same accumulator. First derivatives support points, path, gain,
    element positions and transmit delay. Constants and screen identity are fixed.
    """
    from .adjoint import Receive, fixed_parameters, requested

    fixed_parameters(constants, screen)
    options = dict(
        samples=samples,
        classes=classes,
        constants=constants,
        screen=screen,
        transmit_delay=transmit_delay,
    )
    if not requested(points, path, gain, element_x, transmit_delay):
        _deposit_impulses(impulses, points, path, gain, element_x, **options)
        return impulses

    def launch(out, q, r, g, ex, vectors, incident, delay):
        _deposit_impulses(out, q, r, g, ex, **options)

    return Receive.apply(
        impulses,
        points,
        path,
        gain,
        element_x,
        None,
        None,
        transmit_delay,
        (samples, classes, constants, None, screen, launch),
    )


def aperture_field(
    points, element_x, delay, apod, *, wavenumber, speed, directivity, reference, scale
):
    """Original CUDA aperture magnitude with optional first-derivative adjoint.

    Tensor derivatives cover points, elements, delays and apodization; the supplied
    normalization scale remains fixed, as in the production forward model.
    """
    from .adjoint import Aperture, fixed_parameters, requested

    constants = (wavenumber, speed, directivity, reference, scale)
    fixed_parameters(constants)
    options = dict(
        wavenumber=wavenumber,
        speed=speed,
        directivity=directivity,
        reference=reference,
        scale=scale,
    )
    if not requested(points, element_x, delay, apod):
        return _aperture_field(points, element_x, delay, apod, **options)

    def launch(q, ex, d, a):
        return _aperture_field(q, ex, d, a, **options)

    return Aperture.apply(points, element_x, delay, apod, constants, launch)
