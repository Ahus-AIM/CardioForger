"""Batched shared-traversal CUDA cache builder for fixed categorical CT anatomy.

No material values are baked in: every independent component/texture is retained.
This detached preparation operator leaves live material/scanner VJPs unchanged.
The volume projector and its reference/adjoint paths remain separate.
"""

import math
from pathlib import Path

import numpy as np
import torch

from cardioforger.imaging.ct.projector import STEP_FRACTION

MAX_COMPONENTS = 32
_MODULES = {}


def project_basis(
    labels,
    textures,
    lookup,
    grid,
    sample_grid,
    acquisition,
    angles,
    destinations,
    output,
    *,
    coordinate_precision="float64",
    z_range_m=None,
):
    """Add complete component projections directly into selected cache slots.

    Caller validates categorical ownership and retains all storage through launch. Coordinate FP32
    is a numerical policy, not a dtype cast of a cached FP64 path. Slabs retain the original FP64
    accumulation policy.
    """
    import cupy

    if coordinate_precision not in ("float32", "float64"):
        raise ValueError("Cache coordinate precision must be float32 or float64")
    grid.require_axis_aligned("CT shared basis projector")
    sample_grid.require_axis_aligned("CT shared basis projector")
    if labels.device.type != "cuda" or labels.dtype != torch.int32:
        raise ValueError("CT shared basis labels require CUDA int32")
    if labels.requires_grad or textures.requires_grad or output.requires_grad:
        raise ValueError("CT shared basis projector is detached cache preparation only")
    if output.ndim != 4 or textures.ndim != 4 or labels.ndim != 3:
        raise ValueError(
            "CT shared basis requires volume labels, texture stack and four-axis output"
        )
    if lookup.ndim != 1 or destinations.ndim != 1:
        raise ValueError("CT shared basis lookup and destinations must be vectors")
    components = output.shape[1]
    if not 1 <= components <= MAX_COMPONENTS or output.dtype not in (torch.float32, torch.float64):
        raise ValueError("CT shared basis output needs at most 32 FP32/FP64 components")
    if tuple(labels.shape) != tuple(grid.shape) or textures.shape[1:] != labels.shape:
        raise ValueError("CT shared basis grid/texture shapes differ")
    if output.shape[2:] != (acquisition.detector_rows, acquisition.detector_cols):
        raise ValueError("CT shared basis detector shape differs")
    if lookup.dtype != torch.int32 or destinations.dtype != torch.int64:
        raise ValueError("CT shared basis lookup/slots require int32/int64")
    if any(t.device != labels.device for t in (textures, lookup, destinations, output)):
        raise ValueError("CT shared basis tensors must share a CUDA device")
    if any(not t.is_contiguous() for t in (labels, textures, lookup, destinations, output)):
        raise ValueError("CT shared basis tensors must be contiguous")
    if textures.dtype != torch.float32 or len(angles) != destinations.numel():
        raise ValueError("CT shared basis needs FP32 textures and one angle per slot")
    if not 1 <= components - len(textures) <= components:
        raise ValueError("CT shared basis needs at least one categorical material component")
    if len(angles) > 65535:
        raise ValueError("CT shared basis supports at most 65535 views per launch")
    if not len(angles):
        return
    with torch.cuda.device(labels.device):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("CT shared basis preparation does not support CUDA graph capture")
        extent = [n * sample_grid.spacing_m for n in sample_grid.shape]
        reach = math.sqrt(sum((v / 2) ** 2 for v in extent)) + sample_grid.spacing_m
        step = STEP_FRACTION * sample_grid.spacing_m
        plans = []
        for angle in angles:
            c, s = math.cos(float(angle)), math.sin(float(angle))
            iso, sid = acquisition.isocenter_m, acquisition.source_to_isocenter_m
            source = (iso[0] + sid * c, iso[1] + sid * s, iso[2])
            distance = math.sqrt(
                sum((sample_grid.origin_m[i] + extent[i] / 2 - source[i]) ** 2 for i in range(3))
            )
            start = max(distance - reach, 0.0)
            steps = math.ceil((distance + reach - start) / step)
            plans.append((c, s, *source, start, steps))
        plan_tensor = torch.tensor(plans, device=labels.device, dtype=torch.float64)
        split = z_range_m is not None
        lower, upper = z_range_m or (None, None)
        lower = -math.inf if lower is None else lower
        upper = math.inf if upper is None else upper
        key = (
            labels.device.index,
            components,
            output.dtype,
            split,
            coordinate_precision,
            len(textures),
        )
        stream = torch.cuda.current_stream(labels.device)
        labels.record_stream(stream)
        owners = torch.nn.functional.embedding(labels, lookup[:, None]).squeeze(-1).contiguous()
        tensors = (owners, lookup, textures, plan_tensor, destinations, output)
        for tensor in tensors:
            tensor.record_stream(stream)
        with cupy.cuda.Device(labels.device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
            if key not in _MODULES:
                defines = (
                    f"#define CHANNELS {components}\n"
                    f"#define MATERIALS {components - len(textures)}\n"
                    + "#define MATERIAL_CASES "
                    + " ".join(
                        f"case {c}: values[{c}]+=az*ay*ax; break;"
                        for c in range(components - len(textures))
                    )
                    + "\n"
                    + f"#define OUTPUT {'float' if output.dtype == torch.float32 else 'double'}\n"
                    f"#define ACCUM {'double' if split else 'float'}\n"
                    f"#define COORD32 {int(coordinate_precision == 'float32')}\n"
                )
                _MODULES[key] = cupy.RawModule(
                    code=defines
                    + Path(__file__).with_name("basis_projector_kernels.cu").read_text(),
                    options=("--std=c++17", "--fmad=false"),
                )
            _MODULES[key].get_function("basis_forward")(
                (acquisition.detector_rows * acquisition.detector_cols, len(angles)),
                (128,),
                (
                    *[cupy.from_dlpack(tensor) for tensor in tensors],
                    *[
                        np.int32(v)
                        for v in (
                            *grid.shape,
                            acquisition.detector_rows,
                            acquisition.detector_cols,
                            components - len(textures),
                        )
                    ],
                    *[
                        np.float64(v)
                        for v in (
                            *grid.origin_m,
                            grid.spacing_m,
                            acquisition.source_to_detector_m,
                            *acquisition.detector_pitch_m,
                            step,
                            lower,
                            upper,
                        )
                    ],
                ),
            )
