"""CUDA deposition for the two pressure-boundary source channels.

Each forward kernel evaluates the float32 model of its Torch reference
(``USEngine._deposit_torch`` and ``_ApertureScheme._field_gain``) without per-(scatterer,
element) temporaries. Requested first derivatives use bounded Torch CUDA recomputation
(see ``adjoint``); inference retains the original forward kernels and current Torch stream.
"""

from pathlib import Path

import numpy as np
import torch

_THREADS = 256
_MAX_BLOCKS = 1 << 20
_MODULES = {}  # device index -> RawModule (a CUDA module is loaded per device)


def _kernel(name, index):
    import cupy

    if index not in _MODULES:
        source = (Path(__file__).parent / "receive_model.cuh").read_text()
        source += (Path(__file__).parent / "pressure_kernels.cu").read_text()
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


def _deposit_pressure_impulses(
    impulses,
    points,
    path,
    gain,
    pressure_vectors,
    incident_direction,
    element_x,
    *,
    samples,
    classes,
    constants,
    reference_wavenumber,
    screen=None,
    transmit_delay=None,
):
    """Accumulate flat ``(2, classes, elements, samples)`` near/derivative channels.

    Float32 CUDA inputs: ``gain`` holds source amplitude, TX gain, lens and depth
    mask; signed ``pressure_vectors`` and incoming ``incident_direction`` are
    ``(n, 3)``. Constants follow ``fused.deposit_impulses``; reference wavenumber
    is ``2*pi*f_ref/c``. The explicit Torch reference remains available in engine.
    """
    speed, rate, directivity, reference, alpha, slope_sigma, max_path, power_law = constants
    elements = len(element_x)
    _launch(
        "deposit_pressure_impulses",
        len(points) * elements,
        points.device,
        points.contiguous(),
        path.float().contiguous(),
        gain.float().contiguous(),
        pressure_vectors.float().contiguous(),
        incident_direction.float().contiguous(),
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
        np.float32(reference_wavenumber),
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


def deposit_pressure_impulses(
    impulses,
    points,
    path,
    gain,
    pressure_vectors,
    incident_direction,
    element_x,
    *,
    samples,
    classes,
    constants,
    reference_wavenumber,
    screen=None,
    transmit_delay=None,
):
    """Two-channel pressure deposition with optional discretized CUDA adjoint.

    Gradients include source vectors and receive geometry. Incident direction only
    selects the hard visibility branch, whose derivative is zero away from tangency.
    """
    from .adjoint import Receive, fixed_parameters, requested

    fixed_parameters((*constants, reference_wavenumber), screen)
    options = dict(
        samples=samples,
        classes=classes,
        constants=constants,
        reference_wavenumber=reference_wavenumber,
        screen=screen,
        transmit_delay=transmit_delay,
    )
    inputs = (points, path, gain, element_x, pressure_vectors, incident_direction, transmit_delay)
    if not requested(*inputs):
        _deposit_pressure_impulses(
            impulses, points, path, gain, pressure_vectors, incident_direction, element_x, **options
        )
        return impulses

    def launch(out, q, r, g, ex, vectors, incident, delay):
        _deposit_pressure_impulses(out, q, r, g, vectors, incident, ex, **options)

    return Receive.apply(
        impulses, *inputs, (samples, classes, constants, reference_wavenumber, screen, launch)
    )
