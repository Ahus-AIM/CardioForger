"""CUDA particle arithmetic with owned outputs and no full-cloud scatter temporaries.

The scene and Bloch histories stay in their callers. Raw pointers refer to the
caller-owned tensors and launch on their device's current Torch stream.
"""

from pathlib import Path

import numpy as np
import torch

_MODULES = {}


def deposit(flat, signal, stencil, weight, count):
    """Accumulate one reusable bilinear stencil, preserving float32 products."""
    n = len(signal)
    if not n:
        return
    ny, nx = stencil.geometry_signature[:2]
    signal = torch.view_as_real(signal.to(torch.complex64).contiguous())
    weighted = 0 if weight is None else (1 if weight.dtype == torch.bool else 2)
    if weighted == 0:
        weight = stencil.fc
    elif weighted == 1:
        weight = weight.contiguous()
    else:
        weight = weight.to(torch.float32).contiguous()
    # Valid dummy pointers when an optional array is absent.
    count_arg = flat if count is None else count
    _launch(
        "deposit_bilinear",
        n,
        flat.device,
        (
            stencil.keep,
            stencil.c0,
            stencil.r0,
            stencil.fc,
            stencil.fr,
            signal,
            weight,
            flat,
            count_arg,
        ),
        (np.int64(n), np.int32(ny), np.int32(nx), np.int32(weighted), np.int32(count is not None)),
    )


def _launch(name, n, device, tensors, scalars):
    import cupy

    if not n:
        return
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        if index not in _MODULES:
            source = Path(__file__).with_name("particle_kernels.cu").read_text()
            module = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
            _MODULES[index] = {
                k: module.get_function(k)
                for k in ("deposit_bilinear", "bloch_rf_relax", "bloch_relax", "particle_grid")
            }
        _MODULES[index][name](
            (min((n + 255) // 256, 65535),),
            (256,),
            (*tuple(np.uint64(x.data_ptr()) for x in tensors), *scalars),
        )


def eligible_bloch(m, *parameters):
    """Scalar or contiguous/expanded per-particle float32, without autograd."""
    return (
        m.is_cuda
        and m.ndim == 2
        and m.shape[1] == 3
        and m.dtype == torch.float32
        and m.is_contiguous()
        and not m.requires_grad
        and all(
            t.device == m.device
            and t.dtype == torch.float32
            and not t.requires_grad
            and (t.ndim == 0 or (t.shape == (len(m),) and t.stride(0) in (0, 1)))
            for t in parameters
        )
    )


def relax(m, e1, e2, m0, *, excited=None, ca=0.0, sa=0.0):
    """One RF/relax or free-relax update; only the returned state is allocated."""
    out = torch.empty_like(m)
    strides = tuple(np.int32(0 if t.ndim == 0 else t.stride(0)) for t in (e1, e2, m0))
    tensors = (m, e1, e2, m0, out)
    scalars = (np.int64(len(m)), *strides)
    name = "bloch_relax"
    if excited is not None:
        name = "bloch_rf_relax"
        tensors = (m, excited, e1, e2, m0, out)
        scalars += (np.float32(ca), np.float32(sa))
    _launch(name, len(m), m.device, tensors, scalars)
    return out


def sample_grid(positions, low, size):
    """Original normalized reversed coordinates, with only the returned grid allocated."""
    factor = 2.0 / size
    grid = torch.empty((1, 1, 1, len(positions), 3), dtype=torch.float32, device=positions.device)
    _launch(
        "particle_grid",
        3 * len(positions),
        positions.device,
        (positions, low, factor, grid),
        (np.int64(len(positions)),),
    )
    return grid
