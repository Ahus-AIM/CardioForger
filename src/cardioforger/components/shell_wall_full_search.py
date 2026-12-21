"""Stateless opt-in FP64 FULL candidate generation on actual moving geometry.

This is not a force backend or a geometry/cache reuse policy. Every call gathers
all current physical triangles and evaluates every query/face pair. The caller
retains the original torch.topk, margin, inside, path and coverage logic.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch

POLICY = "native-wall-full-current-geometry-fp64-torch-reduction-cuda-v2"
_KERNELS = {}
_SOURCE = None
_HELPER_SOURCE_ID = None


def _source():
    global _SOURCE, _HELPER_SOURCE_ID
    if _SOURCE is None:
        original = Path(__file__).with_name("shell_wall_execution.cu").read_text()
        old = "return (a.x*b.x+a.y*b.y)+a.z*b.z;"
        if original.count(old) != 1:
            raise ValueError("Expected FULL distance reduction primitive changed")
        # The reference PyTorch last-dimension-three FP64 reduction is (x+z)+y.
        # Match its order in closest-point dot products AND final distance norm.
        # This compilation is independent: original force/static kernels stay
        # byte-unchanged and are never selected by the FULL discovery helper.
        _SOURCE = original.replace(old, "return (a.x*b.x+a.z*b.z)+a.y*b.y;").replace(
            "SCALAR_TYPE", "double"
        )
        _HELPER_SOURCE_ID = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return _SOURCE


def prepare(device):
    """Compile code once outside capture; no geometry or query cache."""
    import cupy

    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    with cupy.cuda.Device(index):
        if index not in _KERNELS:
            kernel = cupy.RawKernel(
                _source(), "wall_distances", options=("--std=c++17", "--fmad=false")
            )
            kernel.compile()
            _KERNELS[index] = kernel
    return _KERNELS[index]


def execution_identity():
    # Once-only code identity, never a per-step geometry hash or file read.
    source = _source()
    return dict(
        policy=POLICY,
        kernel="wall_distances",
        compiled_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        helper_source_sha256=_HELPER_SOURCE_ID,
        torch_version=str(torch.__version__),
        precision="FP64 query/current wall/global distances",
        reduction="Reference last-dimension-three order (x+z)+y",
        compiler="stdc++17; fmad=false",
        discovery="All query rows and all physical facets; fresh geometry every call",
        selection="Unchanged torch.topk(k+1); no tie resort or selective reuse",
        force="Unchanged reference signed-feature/AD/damping/motion backend",
    )


@torch.no_grad()
def candidate_distances(wall, x):
    """Full matrix in precisely the original B,N,F layout, no AD or wall cache."""
    if x.device.type != "cuda" or wall.positions.device != x.device:
        raise ValueError("CUDA query and actual same-device wall geometry required")
    if torch.cuda.is_current_stream_capturing():
        raise ValueError("FULL discovery belongs outside captured microsteps")
    import cupy

    kernel = prepare(x.device)
    triangle = wall.positions[wall.triangles].contiguous()
    query = x.detach().to(torch.float64).contiguous()
    b, n, _ = query.shape
    faces = len(triangle)
    result = torch.empty((b, n, faces), device=x.device, dtype=torch.float64)
    stream = torch.cuda.current_stream(x.device)
    with cupy.cuda.Device(x.device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
        kernel(
            ((b * n * faces + 255) // 256,),
            (256,),
            (
                cupy.asarray(query),
                cupy.asarray(triangle),
                cupy.asarray(result),
                np.int32(b * n),
                np.int32(faces),
            ),
        )
    return result
