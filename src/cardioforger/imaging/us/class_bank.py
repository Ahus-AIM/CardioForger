"""Exact active-class bank storage; the original global class grid is retained.

Only physical pair ranges are bounded. Delays affect arrival samples, not the
canonical total-path class. The inclusive upper split is retained even when its
weight is zero. Every supported forward still deposits its original two classes.
"""

import copy
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class ClassBankWindow:
    first: int
    stop: int
    global_classes: int

    @property
    def count(self):
        return self.stop - self.first


def class_bank_window(points, element_x, classes, maxpath):
    """GPU reductions plus one small readback; None means retain the full bank.

    For positive-z physical sources, each leg is at least z and no greater than
    norm(q)+max(abs(element_x)). Outward FP32 neighbors cover the final range
    cast and the canonical float32 class arithmetic, including class boundaries.
    This pure bounds helper also runs on CPU for the independent tiny oracle.
    """
    if (
        classes < 2
        or points.ndim != 2
        or points.shape[1] != 3
        or not len(points)
        or not element_x.numel()
        or not math.isfinite(maxpath)
        or maxpath <= 0
    ):
        return None
    lower = 2 * points[:, 2].double().amin().clamp_min(0)
    upper = 2 * (
        torch.linalg.vector_norm(points, dim=1, dtype=torch.float64).amax()
        + element_x.double().abs().amax()
    )
    bound = torch.stack((lower, upper)).float()
    direction = torch.tensor([-math.inf, math.inf], device=points.device, dtype=torch.float32)
    bound = torch.nextafter(bound, direction)
    position = (bound / float(np.float32(maxpath))).clamp(0, 1) * (classes - 1)
    lower_classes = position.floor().long().clamp(0, classes - 2)
    # Combine invalidity and indices in the same readback, including NaN inputs.
    invalid = (~torch.isfinite(bound).all()).long()
    values = torch.cat((invalid[None], lower_classes)).cpu().tolist()
    if values[0]:
        return None
    first, stop = values[1], values[2] + 2
    if first == 0 and stop == classes:
        return None
    return ClassBankWindow(first, stop, classes)


def select_class_bank(engine, points, *controls, physical_mode=0, maxpath=None, cache=None):
    """Enable only unfitted CUDA evaluation of physical rows under auto policy."""
    values = [points, engine.element_x, engine.class_pulse, *controls]
    values.extend(
        value
        for name in ("myocardial_transfer", "tensor_fmc_constants")
        if isinstance((value := getattr(engine, name, None)), torch.Tensor)
    )
    reverb = getattr(
        engine, "tensor_reverberation", getattr(engine.protocol, "reverberation", None)
    )
    if reverb is not None:
        values.extend(
            getattr(reverb, name, None) for name in ("strength", "decay", "harmonic_ratio")
        )
    if (
        physical_mode not in (0, 2)
        or torch.is_grad_enabled()
        or not points.is_cuda
        or torch.cuda.is_current_stream_capturing()
        or points.dtype != torch.float32
        or engine.class_pulse.ndim != 2
        or engine.class_pulse.shape[0] != engine.classes
        or getattr(engine, "fmc_geometry_execution", "reference") != "auto"
        or any(
            value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None
            for value in values
            if isinstance(value, torch.Tensor)
        )
    ):
        return None
    maxpath = engine.max_path_m if maxpath is None else maxpath
    # Inference tensors have no version counter. They still get exact compact
    # storage, but bounds are rebuilt instead of memoizing untrackable mutation.
    if points.is_inference() or engine.element_x.is_inference():
        return class_bank_window(points, engine.element_x, engine.classes, maxpath)
    key = (
        points.data_ptr(),
        points._version,
        tuple(points.shape),
        engine.element_x.data_ptr(),
        engine.element_x._version,
        engine.classes,
        maxpath,
    )
    if cache is not None and key in cache:
        return cache[key]
    result = class_bank_window(points, engine.element_x, engine.classes, maxpath)
    if cache is not None:
        if len(cache) >= 2:
            cache.clear()
        cache[key] = result
    return result


def spectral_engine(engine, window):
    """A read-only spectral view; no global interpolation geometry is modified."""
    if window is None:
        return engine
    if window.global_classes != engine.classes:
        raise ValueError("Class bank window belongs to a different global class grid")
    result = copy.copy(engine)
    result.classes = window.count
    result.class_pulse = engine.class_pulse[window.first : window.stop]
    # No-grad eligibility excludes fitted responses. The sliced immutable pulse
    # is the spectral forward input; the original material metadata stays intact.
    result._spectral_material_metadata = None
    return result


def compact_row_source(*, precomputed=False):
    """Specialize bank addresses only; canonical equations remain source-owned."""
    if precomputed:
        from .one_way_geometry import cached_row_source

        source = cached_row_source()
        signature = "double kref,const double* ranges,const float* ports){"
        replacement = (
            "double kref,const double* ranges,const float* ports,"
            "int class_first,int local_classes){"
        )
        before_name, after_name = "form_row_precomputed(", "form_row_compact_precomputed("
    else:
        source = Path(__file__).with_name("realism_propagation.cu").read_text()
        source = source[: source.index('extern "C" __global__ void path_grid')]
        signature = "double kref){"
        replacement = "double kref,int class_first,int local_classes){"
        before_name, after_name = "form_row(", "form_row_compact("
    replacements = {
        before_name: after_name,
        signature: replacement,
        "int material=myo[s]?1:0;": (
            "if(lower<class_first||lower+1>=class_first+local_classes){"
            "atomicAdd(errors+1,1);continue;}int material=myo[s]?1:0;"
        ),
        "material*classes+cls": "material*local_classes+(cls-class_first)",
        "(pressure==2?0:2)*classes+cls": "(pressure==2?0:2)*local_classes+(cls-class_first)",
        "(pressure==2?1:3)*classes+cls": "(pressure==2?1:3)*local_classes+(cls-class_first)",
    }
    for before, after in replacements.items():
        if source.count(before) != 1:
            raise RuntimeError("Canonical RF row changed; requalify active class storage")
        source = source.replace(before, after)
    return source


@lru_cache(None)
def cuda_module(index, precomputed=False):
    import cupy

    return cupy.RawModule(
        code=compact_row_source(precomputed=precomputed), options=("--std=c++17", "--fmad=false")
    )
